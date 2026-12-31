"""Real-world GitHub Issues dataset loader and deterministic label mapping for Soma.

Provides:
  - Strict deterministic label mapping from real GitHub Issue labels to ``TaskType``
    and ``Priority`` (with ``None`` when no explicit priority label exists; never
    fabricating labels with an LLM).
  - Chronological per-repository stream construction with real ``dt_hours``.
  - Repo-level split isolation verification (zero repo overlap across train/val/test).
  - Typed JSONL loading into ``IssueRecord`` and ``TaskItem`` instances for #90.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable

from soma.schema import Priority, TaskItem, TaskType, task_item_from_dict, task_item_to_dict

DATASET_FORMAT_VERSION = 1

DEFAULT_SPLIT_REPOS: dict[str, tuple[str, ...]] = {
    'train': (
        'fastapi/fastapi',
        'pydantic/pydantic',
        'pallets/flask',
        'pytest-dev/pytest',
        'scikit-learn/scikit-learn',
        'pandas-dev/pandas',
    ),
    'val': (
        'encode/uvicorn',
        'psf/requests',
        'pallets/click',
        'aio-libs/aiohttp',
    ),
    'test': (
        'astral-sh/ruff',
        'Textualize/rich',
        'tiangolo/typer',
    ),
}

# Deterministic exact/substring keyword tables (lowercase normalized labels).
_TASK_TYPE_EXACT: dict[str, TaskType] = {
    'bug': TaskType.BUGFIX,
    'bugfix': TaskType.BUGFIX,
    'bug-report': TaskType.BUGFIX,
    'bug report': TaskType.BUGFIX,
    'defect': TaskType.BUGFIX,
    'regression': TaskType.BUGFIX,
    'crash': TaskType.BUGFIX,
    'error': TaskType.BUGFIX,
    'fix': TaskType.BUGFIX,
    'confirmed-bug': TaskType.BUGFIX,
    'type: bug': TaskType.BUGFIX,
    'kind/bug': TaskType.BUGFIX,
    't: bug': TaskType.BUGFIX,
    'feature': TaskType.FEATURE,
    'feature-request': TaskType.FEATURE,
    'feature request': TaskType.FEATURE,
    'new feature': TaskType.FEATURE,
    'enhancement': TaskType.FEATURE,
    'proposal': TaskType.FEATURE,
    'rfc': TaskType.FEATURE,
    'type: feature': TaskType.FEATURE,
    'type: enhancement': TaskType.FEATURE,
    'kind/feature': TaskType.FEATURE,
    'refactor': TaskType.REFACTOR,
    'refactoring': TaskType.REFACTOR,
    'cleanup': TaskType.REFACTOR,
    'clean-up': TaskType.REFACTOR,
    'clean up': TaskType.REFACTOR,
    'tech-debt': TaskType.REFACTOR,
    'technical debt': TaskType.REFACTOR,
    'code quality': TaskType.REFACTOR,
    'maintenance': TaskType.REFACTOR,
    'internal': TaskType.REFACTOR,
    'architecture': TaskType.REFACTOR,
    'type: refactor': TaskType.REFACTOR,
    'research': TaskType.RESEARCH,
    'investigation': TaskType.RESEARCH,
    'investigate': TaskType.RESEARCH,
    'needs investigation': TaskType.RESEARCH,
    'needs discussion': TaskType.RESEARCH,
    'question/not a bug': TaskType.RESEARCH,
    'question': TaskType.RESEARCH,
    'discussion': TaskType.RESEARCH,
    'design': TaskType.RESEARCH,
    'experiment': TaskType.RESEARCH,
    'benchmark': TaskType.RESEARCH,
    'performance': TaskType.RESEARCH,
    'perf': TaskType.RESEARCH,
    'exploration': TaskType.RESEARCH,
    'ops': TaskType.OPS,
    'ci': TaskType.OPS,
    'cd': TaskType.OPS,
    'ci/cd': TaskType.OPS,
    'build / ci': TaskType.OPS,
    'build': TaskType.OPS,
    'packaging': TaskType.OPS,
    'docker': TaskType.OPS,
    'infra': TaskType.OPS,
    'infrastructure': TaskType.OPS,
    'devops': TaskType.OPS,
    'release': TaskType.OPS,
    'deployment': TaskType.OPS,
    'dependencies': TaskType.OPS,
    'tooling': TaskType.OPS,
    'workflow': TaskType.OPS,
    'docs': TaskType.DOCS,
    'doc': TaskType.DOCS,
    'documentation': TaskType.DOCS,
    'type: docs': TaskType.DOCS,
    'area: docs': TaskType.DOCS,
    'readme': TaskType.DOCS,
    'examples': TaskType.DOCS,
    'tutorial': TaskType.DOCS,
    'typo': TaskType.DOCS,
}

_TASK_TYPE_PATTERNS: tuple[tuple[re.Pattern[str], TaskType], ...] = (
    (re.compile(r'(?:^|[:/\s_-])(bug|bugfix|defect|regression|crash)(?:$|[:/\s_-])'), TaskType.BUGFIX),
    (re.compile(r'(?:^|[:/\s_-])(feature|enhancement|proposal)(?:$|[:/\s_-])'), TaskType.FEATURE),
    (re.compile(r'(?:^|[:/\s_-])(refactor|refactoring|cleanup|clean-up|tech-debt|maintenance)(?:$|[:/\s_-])'), TaskType.REFACTOR),
    (re.compile(r'(?:^|[:/\s_-])(research|investigation|benchmark|performance|perf|question|discussion)(?:$|[:/\s_-])'), TaskType.RESEARCH),
    (re.compile(r'(?:^|[:/\s_-])(ci|cd|ci/cd|build|packaging|docker|infra|devops|release|dependencies|workflow)(?:$|[:/\s_-])'), TaskType.OPS),
    (re.compile(r'(?:^|[:/\s_-])(docs|doc|documentation|readme|tutorial|typo)(?:$|[:/\s_-])'), TaskType.DOCS),
)

_PRIORITY_PATTERNS: tuple[tuple[re.Pattern[str], Priority], ...] = (
    (
        re.compile(
            r'(?:^|[:/\s_-])(p0|sev0|s0|critical|blocker|security|vulnerability|cve|urgent|data-loss)(?:$|[:/\s_-])'
        ),
        Priority.P0,
    ),
    (
        re.compile(
            r'(?:^|[:/\s_-])(p1|sev1|s1|high|high-priority|regression|important|major)(?:$|[:/\s_-])'
        ),
        Priority.P1,
    ),
    (
        re.compile(
            r'(?:^|[:/\s_-])(p2|sev2|s2|medium|normal|moderate)(?:$|[:/\s_-])'
        ),
        Priority.P2,
    ),
    (
        re.compile(
            r'(?:^|[:/\s_-])(p3|sev3|s3|low|low-priority|minor|trivial|good first issue|good-first-issue|easy|nice to have|backlog)(?:$|[:/\s_-])'
        ),
        Priority.P3,
    ),
)

_SECURITY_OR_AUTH_RE = re.compile(r'(security|auth|oauth|jwt|token|password|secret|credential|cve|xss|csrf|sql|permission|acl|session|database|db|migration)', re.I)
_PROD_RE = re.compile(r'(prod|production|outage|crash|panic|deadlock|memory leak|oom|data loss|blocker|critical|regression)', re.I)
_TEST_RE = re.compile(r'(test|tests|pytest|unittest|ci|repro|reproduction|minimal reproducible)', re.I)


def normalize_label(label: Any) -> str:
    if isinstance(label, dict):
        raw = str(label.get('name', ''))
    else:
        raw = str(label)
    return ' '.join(raw.strip().lower().split())


def map_labels_to_task_type(labels: Iterable[Any]) -> tuple[TaskType | None, str]:
    """Deterministically map real GitHub labels to a single ``TaskType``.

    Returns ``(task_type, status)`` where ``status`` is one of:
      - ``'ok'``: exactly one TaskType matched
      - ``'unmapped'``: no label matched any TaskType
      - ``'ambiguous'``: labels matched multiple distinct TaskTypes (discarded)
    """
    matched: set[TaskType] = set()
    for raw in labels:
        norm = normalize_label(raw)
        if not norm:
            continue
        if norm in _TASK_TYPE_EXACT:
            matched.add(_TASK_TYPE_EXACT[norm])
            continue
        for pat, ttype in _TASK_TYPE_PATTERNS:
            if pat.search(norm):
                matched.add(ttype)
    if not matched:
        return None, 'unmapped'
    if len(matched) > 1:
        return None, 'ambiguous'
    return next(iter(matched)), 'ok'


def map_labels_to_priority(labels: Iterable[Any]) -> Priority | None:
    """Deterministically map explicit priority/severity labels to ``Priority`` or ``None``."""
    matched: list[Priority] = []
    for raw in labels:
        norm = normalize_label(raw)
        if not norm:
            continue
        for pat, prio in _PRIORITY_PATTERNS:
            if pat.search(norm):
                matched.append(prio)
    if not matched:
        return None
    return min(matched, key=int)


def parse_iso8601_ts(raw: str) -> float:
    text = raw.strip()
    if text.endswith('Z'):
        text = text[:-1] + '+00:00'
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return float(dt.timestamp())


@dataclass(frozen=True)
class IssueRecord:
    """One cleaned, deduplicated, chronologically ordered real GitHub Issue sample."""

    repo: str
    issue_number: int
    created_at: str
    created_at_ts: float
    dt_hours: float
    state: str
    labels: tuple[str, ...]
    task_type: TaskType
    priority: Priority | None
    task: TaskItem

    def to_dict(self) -> dict[str, Any]:
        return {
            'repo': self.repo,
            'issue_number': int(self.issue_number),
            'created_at': self.created_at,
            'created_at_ts': float(self.created_at_ts),
            'dt_hours': float(self.dt_hours),
            'state': self.state,
            'labels': list(self.labels),
            'task_type': self.task_type.value,
            'priority': self.priority.name if self.priority is not None else None,
            'task': task_item_to_dict(self.task),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> 'IssueRecord':
        raw_prio = data.get('priority')
        priority = Priority[raw_prio] if isinstance(raw_prio, str) else (
            Priority(int(raw_prio)) if raw_prio is not None else None
        )
        return cls(
            repo=str(data['repo']),
            issue_number=int(data['issue_number']),
            created_at=str(data['created_at']),
            created_at_ts=float(data['created_at_ts']),
            dt_hours=float(data['dt_hours']),
            state=str(data.get('state', 'open')),
            labels=tuple(str(x) for x in data.get('labels', ())),
            task_type=TaskType(str(data['task_type'])),
            priority=priority,
            task=task_item_from_dict(data['task']),
        )


def validate_repo_split_isolation(split_repos: dict[str, Iterable[str]]) -> None:
    """Raise ``ValueError`` if any repository appears in more than one split."""
    normalized: dict[str, set[str]] = {
        split: {r.strip().lower() for r in repos if r.strip()}
        for split, repos in split_repos.items()
    }
    split_names = sorted(normalized.keys())
    for i, s1 in enumerate(split_names):
        for s2 in split_names[i + 1:]:
            overlap = normalized[s1] & normalized[s2]
            if overlap:
                raise ValueError(
                    f'Repo-level split leakage between {s1!r} and {s2!r}: {sorted(overlap)}'
                )


def process_raw_repo_issues(
    repo: str,
    raw_issues: Iterable[dict[str, Any]],
    *,
    max_body_chars: int = 800,
) -> tuple[list[IssueRecord], dict[str, int]]:
    """Filter, deduplicate, label-map, and sort one repository's raw GitHub Issues."""
    stats = {
        'raw_fetched': 0,
        'filtered_pr': 0,
        'filtered_duplicate': 0,
        'filtered_missing_fields': 0,
        'filtered_unmapped_type': 0,
        'filtered_ambiguous_type': 0,
        'kept': 0,
    }
    seen_numbers: set[int] = set()
    staged: list[tuple[float, int, dict[str, Any], tuple[str, ...], TaskType, Priority | None]] = []

    for item in raw_issues:
        stats['raw_fetched'] += 1
        if 'pull_request' in item:
            stats['filtered_pr'] += 1
            continue
        number = item.get('number')
        title = (item.get('title') or '').strip()
        created_at = (item.get('created_at') or '').strip()
        if number is None or not title or not created_at:
            stats['filtered_missing_fields'] += 1
            continue
        issue_num = int(number)
        if issue_num in seen_numbers:
            stats['filtered_duplicate'] += 1
            continue
        seen_numbers.add(issue_num)

        raw_labels = item.get('labels') or []
        norm_labels = tuple(lbl for lbl in (normalize_label(x) for x in raw_labels) if lbl)
        task_type, map_status = map_labels_to_task_type(norm_labels)
        if map_status == 'unmapped':
            stats['filtered_unmapped_type'] += 1
            continue
        if map_status == 'ambiguous' or task_type is None:
            stats['filtered_ambiguous_type'] += 1
            continue

        priority = map_labels_to_priority(norm_labels)
        ts = parse_iso8601_ts(created_at)
        staged.append((ts, issue_num, item, norm_labels, task_type, priority))

    staged.sort(key=lambda row: (row[0], row[1]))

    records: list[IssueRecord] = []
    prev_ts: float | None = None
    for ts, issue_num, item, norm_labels, task_type, priority in staged:
        dt_hours = 1.0 if prev_ts is None else max(0.0, round((ts - prev_ts) / 3600.0, 6))
        prev_ts = ts

        title = (item.get('title') or '').strip()
        body = (item.get('body') or '').strip()
        if len(body) > max_body_chars:
            body = body[:max_body_chars]
        text_blob = ' '.join((title, body, ' '.join(norm_labels)))

        task = TaskItem(
            task_id=f'{repo}#{issue_num}',
            title=title,
            description=body,
            tags=norm_labels,
            estimated_files=1,
            touches_prod=bool(_PROD_RE.search(text_blob)),
            touches_auth_or_data=bool(_SECURITY_OR_AUTH_RE.search(text_blob)),
            has_tests=bool(_TEST_RE.search(text_blob)),
            dt_hours=dt_hours,
            metadata={
                'repo': repo,
                'issue_number': issue_num,
                'created_at': str(item.get('created_at', '')),
                'state': str(item.get('state', 'open')),
            },
        )
        records.append(
            IssueRecord(
                repo=repo,
                issue_number=issue_num,
                created_at=str(item['created_at']),
                created_at_ts=ts,
                dt_hours=dt_hours,
                state=str(item.get('state', 'open')),
                labels=norm_labels,
                task_type=task_type,
                priority=priority,
                task=task,
            )
        )

    stats['kept'] = len(records)
    return records, stats


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        for chunk in iter(lambda: fh.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def load_issue_jsonl(path: str | Path) -> list[IssueRecord]:
    records: list[IssueRecord] = []
    with Path(path).open('r', encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(IssueRecord.from_dict(json.loads(line)))
    return records


def load_dataset_splits(
    dataset_dir: str | Path,
    *,
    verify_isolation: bool = True,
) -> dict[str, list[IssueRecord]]:
    """Load ``{train,val,test}.jsonl`` and verify zero repo-level leakage."""
    base = Path(dataset_dir)
    splits: dict[str, list[IssueRecord]] = {}
    split_repos: dict[str, set[str]] = {}
    for split in ('train', 'val', 'test'):
        p = base / f'{split}.jsonl'
        if not p.exists():
            raise FileNotFoundError(f'Missing dataset split file: {p}')
        recs = load_issue_jsonl(p)
        splits[split] = recs
        split_repos[split] = {r.repo for r in recs}
    if verify_isolation:
        validate_repo_split_isolation(split_repos)
    return splits
