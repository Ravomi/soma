#!/usr/bin/env python3
"""Collect, clean, deterministically label, and repo-split real GitHub Issues.

Outputs:
  - ``<output-dir>/train.jsonl``
  - ``<output-dir>/val.jsonl``
  - ``<output-dir>/test.jsonl``
  - ``<output-dir>/manifest.json`` (repo counts, class distributions, filter stats, SHA-256)

Pure Python standard library (zero third-party HTTP dependencies). Supports:
  - Authenticated GitHub REST API via ``GH_TOKEN`` / ``GITHUB_TOKEN`` (5,000 req/h)
  - Per-repo raw page caching and resume (``--raw-cache-dir``)
  - Automatic rate-limit & transient HTTP error backoff
  - Strict Repo-Level split isolation (zero leakage across train/val/test)
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlunsplit
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from soma.dataset import (
    DATASET_FORMAT_VERSION,
    DEFAULT_SPLIT_REPOS,
    IssueRecord,
    file_sha256,
    process_raw_repo_issues,
    validate_repo_split_isolation,
)

GITHUB_API_HOST = 'api.github.com'


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return 'unknown'


def _github_get_json(
    url: str,
    *,
    token: str | None = None,
    max_retries: int = 5,
    timeout: float = 30.0,
) -> tuple[Any, dict[str, str]]:
    headers = {
        'Accept': 'application/vnd.github+json',
        'User-Agent': 'soma-dataset-collector/1.0',
        'X-GitHub-Api-Version': '2022-11-28',
    }
    if token:
        headers['Authorization'] = f'Bearer {token}'

    for attempt in range(max_retries):
        req = Request(url, headers=headers)
        try:
            with urlopen(req, timeout=timeout) as resp:
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                body = resp.read().decode('utf-8')
                return json.loads(body), resp_headers
        except HTTPError as exc:
            resp_headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
            status = exc.code
            if status in {403, 429}:
                retry_after = resp_headers.get('retry-after')
                reset_ts = resp_headers.get('x-ratelimit-reset')
                remaining = resp_headers.get('x-ratelimit-remaining')
                if retry_after and retry_after.isdigit():
                    sleep_s = min(int(retry_after) + 1, 120)
                elif remaining == '0' and reset_ts and reset_ts.isdigit():
                    sleep_s = max(1, min(int(reset_ts) - int(time.time()) + 2, 120))
                else:
                    sleep_s = min(2 ** (attempt + 1), 60)
                print(
                    f'[rate-limit] HTTP {status}; sleeping {sleep_s}s (attempt {attempt + 1}/{max_retries})',
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(sleep_s)
                continue
            if status >= 500 and attempt + 1 < max_retries:
                time.sleep(min(2 ** (attempt + 1), 30))
                continue
            raise
        except (URLError, HTTPException, TimeoutError, OSError):
            if attempt + 1 < max_retries:
                time.sleep(min(2 ** (attempt + 1), 30))
                continue
            raise
    raise RuntimeError(f'Exhausted retries fetching {url}')



_GRAPHQL_ISSUES_QUERY = """
query($owner: String!, $name: String!, $first: Int!, $after: String) {
  repository(owner: $owner, name: $name) {
    issues(first: $first, after: $after, orderBy: {field: CREATED_AT, direction: DESC}) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number
        title
        body
        createdAt
        state
        labels(first: 20) { nodes { name } }
      }
    }
  }
}
"""


def _github_graphql_post(
    query: str,
    variables: dict[str, Any],
    *,
    token: str,
    api_host: str = GITHUB_API_HOST,
    max_retries: int = 5,
    timeout: float = 30.0,
) -> dict[str, Any]:
    url = urlunsplit(('https', api_host, '/graphql', '', ''))
    payload = json.dumps({'query': query, 'variables': variables}).encode('utf-8')
    headers = {
        'Accept': 'application/vnd.github+json',
        'Authorization': f'Bearer {token}',
        'Content-Type': 'application/json',
        'User-Agent': 'soma-dataset-collector/1.0',
    }
    for attempt in range(max_retries):
        req = Request(url, data=payload, headers=headers, method='POST')
        try:
            with urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode('utf-8'))
                if data.get('errors') and not data.get('data'):
                    raise RuntimeError(f"GraphQL error: {data['errors']}")
                return data
        except (HTTPError, URLError, HTTPException, TimeoutError, OSError):
            if attempt + 1 < max_retries:
                time.sleep(min(2 ** (attempt + 1), 30))
                continue
            raise
    raise RuntimeError('Exhausted GraphQL retries')


def fetch_repo_issues_graphql(
    repo: str,
    *,
    max_pages: int = 15,
    per_page: int = 100,
    token: str,
    cache_dir: Path | None = None,
    target_kept: int | None = None,
    api_host: str = GITHUB_API_HOST,
) -> list[dict[str, Any]]:
    """Fetch pure GitHub Issues (0% PRs) via GraphQL with per-page disk cache."""
    owner, name = repo.split('/', 1)
    repo_slug = f"{repo.replace('/', '__')}__gql"
    repo_cache = (cache_dir / repo_slug) if cache_dir is not None else None
    if repo_cache is not None:
        repo_cache.mkdir(parents=True, exist_ok=True)

    all_raw: list[dict[str, Any]] = []
    cursor: str | None = None
    for page in range(1, max_pages + 1):
        cache_file = (repo_cache / f'page_{page:04d}.json') if repo_cache is not None else None
        if cache_file is not None and cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding='utf-8'))
            page_items = cached['items']
            has_next = bool(cached.get('has_next', False))
            cursor = cached.get('end_cursor')
        else:
            resp = _github_graphql_post(
                _GRAPHQL_ISSUES_QUERY,
                {'owner': owner, 'name': name, 'first': per_page, 'after': cursor},
                token=token,
                api_host=api_host,
            )
            repo_node = (resp.get('data') or {}).get('repository')
            if not repo_node or not repo_node.get('issues'):
                break
            issues_conn = repo_node['issues']
            page_info = issues_conn.get('pageInfo') or {}
            has_next = bool(page_info.get('hasNextPage', False))
            cursor = page_info.get('endCursor')
            page_items = []
            for node in issues_conn.get('nodes') or []:
                if not node:
                    continue
                lbls = [
                    {'name': ln['name']}
                    for ln in ((node.get('labels') or {}).get('nodes') or [])
                    if ln and ln.get('name')
                ]
                page_items.append({
                    'number': node['number'],
                    'title': node.get('title') or '',
                    'body': node.get('body') or '',
                    'created_at': node.get('createdAt') or '',
                    'state': str(node.get('state') or 'OPEN').lower(),
                    'labels': lbls,
                })
            if cache_file is not None:
                cache_file.write_text(
                    json.dumps(
                        {'items': page_items, 'has_next': has_next, 'end_cursor': cursor},
                        ensure_ascii=False,
                    ),
                    encoding='utf-8',
                )

        if not page_items:
            break
        all_raw.extend(page_items)
        if not has_next or not cursor:
            break
        if target_kept is not None and page % 2 == 0:
            kept_now, _ = process_raw_repo_issues(repo, all_raw)
            if len(kept_now) >= target_kept:
                break

    return all_raw


def fetch_repo_issues(
    repo: str,
    *,
    max_pages: int = 15,
    per_page: int = 100,
    state: str = 'all',
    token: str | None = None,
    cache_dir: Path | None = None,
    target_kept: int | None = None,
    api_host: str = GITHUB_API_HOST,
) -> list[dict[str, Any]]:
    """Fetch raw GitHub issues for one repo with per-page disk caching for resume."""
    repo_slug = repo.replace('/', '__')
    repo_cache = (cache_dir / repo_slug) if cache_dir is not None else None
    if repo_cache is not None:
        repo_cache.mkdir(parents=True, exist_ok=True)

    all_raw: list[dict[str, Any]] = []
    for page in range(1, max_pages + 1):
        cache_file = (repo_cache / f'page_{page:04d}.json') if repo_cache is not None else None
        if cache_file is not None and cache_file.exists():
            page_items = json.loads(cache_file.read_text(encoding='utf-8'))
        else:
            qs = urlencode({
                'state': state,
                'per_page': per_page,
                'page': page,
                'sort': 'created',
                'direction': 'desc',
            })
            url = urlunsplit(('https', api_host, f'/repos/{repo}/issues', qs, ''))
            page_items, headers = _github_get_json(url, token=token)
            if cache_file is not None:
                cache_file.write_text(json.dumps(page_items, ensure_ascii=False), encoding='utf-8')
            rem = headers.get('x-ratelimit-remaining')
            if rem is not None and rem.isdigit() and int(rem) < 5:
                reset_ts = headers.get('x-ratelimit-reset')
                if reset_ts and reset_ts.isdigit():
                    sleep_s = max(1, min(int(reset_ts) - int(time.time()) + 2, 120))
                    time.sleep(sleep_s)

        if not isinstance(page_items, list) or not page_items:
            break
        all_raw.extend(page_items)
        if len(page_items) < per_page:
            break

        if target_kept is not None and page % 3 == 0:
            kept_now, _ = process_raw_repo_issues(repo, all_raw)
            if len(kept_now) >= target_kept:
                break

    return all_raw


def build_dataset_from_raw(
    raw_by_split: dict[str, dict[str, list[dict[str, Any]]]],
    output_dir: str | Path,
    *,
    command: str = '',
) -> dict[str, Any]:
    """Clean, deduplicate, label-map, write JSONL splits, and generate ``manifest.json``."""
    split_repos = {split: list(repo_map.keys()) for split, repo_map in raw_by_split.items()}
    validate_repo_split_isolation(split_repos)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    global_filter_stats: Counter[str] = Counter()
    splits_manifest: dict[str, Any] = {}
    total_samples = 0

    for split in ('train', 'val', 'test'):
        repo_map = raw_by_split.get(split, {})
        split_records: list[IssueRecord] = []
        repo_counts: dict[str, int] = {}
        repo_filter_stats: dict[str, dict[str, int]] = {}
        type_counts: Counter[str] = Counter()
        prio_counts: Counter[str] = Counter()

        for repo, raw_items in repo_map.items():
            recs, stats = process_raw_repo_issues(repo, raw_items)
            split_records.extend(recs)
            repo_counts[repo] = len(recs)
            repo_filter_stats[repo] = stats
            global_filter_stats.update(stats)
            for r in recs:
                type_counts[r.task_type.value] += 1
                prio_counts[r.priority.name if r.priority is not None else 'null'] += 1

        jsonl_path = out_dir / f'{split}.jsonl'
        with jsonl_path.open('w', encoding='utf-8') as fh:
            for rec in split_records:
                fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + '\n')

        total_samples += len(split_records)
        splits_manifest[split] = {
            'path': str(jsonl_path.name),
            'sha256': file_sha256(jsonl_path),
            'num_samples': len(split_records),
            'repos': sorted(repo_map.keys()),
            'repo_counts': repo_counts,
            'task_type_counts': dict(sorted(type_counts.items())),
            'priority_counts': dict(sorted(prio_counts.items())),
            'filter_stats_by_repo': repo_filter_stats,
        }

    manifest = {
        'format_version': DATASET_FORMAT_VERSION,
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'git_sha': _git_sha(),
        'command': command,
        'total_samples': total_samples,
        'repo_overlap_check': {'passed': True},
        'filter_stats': dict(global_filter_stats),
        'splits': splits_manifest,
    }
    manifest_path = out_dir / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Collect and repo-split real GitHub Issues for Soma.')
    p.add_argument('--output-dir', type=Path, default=Path('out/datasets/se_issues'))
    p.add_argument('--raw-cache-dir', type=Path, default=Path('out/datasets/se_issues/_raw_cache'))
    p.add_argument('--train-repos', nargs='+', default=list(DEFAULT_SPLIT_REPOS['train']))
    p.add_argument('--val-repos', nargs='+', default=list(DEFAULT_SPLIT_REPOS['val']))
    p.add_argument('--test-repos', nargs='+', default=list(DEFAULT_SPLIT_REPOS['test']))
    p.add_argument('--max-pages-train', type=int, default=20)
    p.add_argument('--max-pages-val', type=int, default=12)
    p.add_argument('--max-pages-test', type=int, default=15)
    p.add_argument('--target-per-train-repo', type=int, default=900)
    p.add_argument('--target-per-val-repo', type=int, default=350)
    p.add_argument('--target-per-test-repo', type=int, default=450)
    p.add_argument('--state', choices=('open', 'closed', 'all'), default='all')
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    split_repos = {
        'train': list(args.train_repos),
        'val': list(args.val_repos),
        'test': list(args.test_repos),
    }
    validate_repo_split_isolation(split_repos)

    token = os.environ.get('GH_TOKEN') or os.environ.get('GITHUB_TOKEN') or None
    max_pages_map = {
        'train': args.max_pages_train,
        'val': args.max_pages_val,
        'test': args.max_pages_test,
    }
    target_map = {
        'train': args.target_per_train_repo,
        'val': args.target_per_val_repo,
        'test': args.target_per_test_repo,
    }

    raw_by_split: dict[str, dict[str, list[dict[str, Any]]]] = {'train': {}, 'val': {}, 'test': {}}
    for split in ('train', 'val', 'test'):
        for repo in split_repos[split]:
            print(f'[collect] split={split} repo={repo} ...', flush=True)
            if token:
                items = fetch_repo_issues_graphql(
                    repo,
                    max_pages=max_pages_map[split],
                    token=token,
                    cache_dir=args.raw_cache_dir,
                    target_kept=target_map[split],
                )
            else:
                items = fetch_repo_issues(
                    repo,
                    max_pages=max_pages_map[split],
                    state=args.state,
                    token=token,
                    cache_dir=args.raw_cache_dir,
                    target_kept=target_map[split],
                )
            raw_by_split[split][repo] = items
            print(f'[collect] split={split} repo={repo} raw={len(items)}', flush=True)

    cmd_str = ' '.join(sys.argv)
    manifest = build_dataset_from_raw(raw_by_split, args.output_dir, command=cmd_str)
    print(
        f"[done] total_samples={manifest['total_samples']} "
        f"train={manifest['splits']['train']['num_samples']} "
        f"val={manifest['splits']['val']['num_samples']} "
        f"test={manifest['splits']['test']['num_samples']} "
        f"manifest={args.output_dir / 'manifest.json'}",
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
