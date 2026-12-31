"""Offline unit tests for real GitHub Issues dataset pipeline (#95)."""
import json
from pathlib import Path
import tempfile
import unittest

from scripts.collect_github_issues import build_dataset_from_raw
from soma.dataset import (
    DATASET_FORMAT_VERSION,
    file_sha256,
    load_dataset_splits,
    map_labels_to_priority,
    map_labels_to_task_type,
    process_raw_repo_issues,
    validate_repo_split_isolation,
)
from soma.schema import Priority, TaskType


def _mock_issue(number: int, title: str, created_at: str, labels: list[str], *, is_pr: bool = False):
    item = {
        'number': number,
        'title': title,
        'body': f'Details for issue #{number}',
        'created_at': created_at,
        'state': 'closed',
        'labels': [{'name': lbl} for lbl in labels],
    }
    if is_pr:
        item['pull_request'] = {'ref': f'pr-{number}'}
    return item


class TestIssueDatasetPipeline(unittest.TestCase):
    def test_deterministic_task_type_and_priority_mapping(self):
        self.assertEqual(map_labels_to_task_type(['bug']), (TaskType.BUGFIX, 'ok'))
        self.assertEqual(map_labels_to_task_type(['enhancement']), (TaskType.FEATURE, 'ok'))
        self.assertEqual(map_labels_to_task_type(['tech-debt']), (TaskType.REFACTOR, 'ok'))
        self.assertEqual(map_labels_to_task_type(['performance']), (TaskType.RESEARCH, 'ok'))
        self.assertEqual(map_labels_to_task_type(['ci/cd']), (TaskType.OPS, 'ok'))
        self.assertEqual(map_labels_to_task_type(['documentation']), (TaskType.DOCS, 'ok'))

        # Unmapped and multi-type ambiguous labels must be rejected deterministically.
        self.assertEqual(map_labels_to_task_type(['triage', 'waiting-for-author']), (None, 'unmapped'))
        self.assertEqual(map_labels_to_task_type(['bug', 'documentation']), (None, 'ambiguous'))

        # Explicit priority mapping and null when absent (never fabricated).
        self.assertEqual(map_labels_to_priority(['security', 'bug']), Priority.P0)
        self.assertEqual(map_labels_to_priority(['priority: high', 'bug']), Priority.P1)
        self.assertEqual(map_labels_to_priority(['medium']), Priority.P2)
        self.assertEqual(map_labels_to_priority(['good first issue']), Priority.P3)
        self.assertEqual(map_labels_to_priority(['security', 'low']), Priority.P0)
        self.assertIsNone(map_labels_to_priority(['bug', 'triage']))

    def test_chronological_dt_hours_dedup_and_filter_stats(self):
        raw = [
            _mock_issue(12, 'Third chronologically', '2026-01-02T12:00:00Z', ['docs']),
            _mock_issue(10, 'First chronologically', '2026-01-01T00:00:00Z', ['bug', 'critical']),
            _mock_issue(10, 'Duplicate #10', '2026-01-01T00:00:00Z', ['bug']),
            _mock_issue(11, 'Second chronologically', '2026-01-01T06:30:00Z', ['feature', 'good first issue']),
            _mock_issue(13, 'PR should be skipped', '2026-01-01T07:00:00Z', ['bug'], is_pr=True),
            _mock_issue(14, 'Ambiguous labels', '2026-01-01T08:00:00Z', ['bug', 'enhancement']),
            _mock_issue(15, 'No matching label', '2026-01-01T09:00:00Z', ['needs-triage']),
        ]
        records, stats = process_raw_repo_issues('org/repo-a', raw)

        self.assertEqual(stats['raw_fetched'], 7)
        self.assertEqual(stats['filtered_pr'], 1)
        self.assertEqual(stats['filtered_duplicate'], 1)
        self.assertEqual(stats['filtered_ambiguous_type'], 1)
        self.assertEqual(stats['filtered_unmapped_type'], 1)
        self.assertEqual(stats['kept'], 3)

        self.assertEqual([r.issue_number for r in records], [10, 11, 12])
        self.assertEqual(records[0].dt_hours, 1.0)
        self.assertAlmostEqual(records[1].dt_hours, 6.5, places=6)
        self.assertAlmostEqual(records[2].dt_hours, 29.5, places=6)
        self.assertEqual(records[0].priority, Priority.P0)
        self.assertEqual(records[1].priority, Priority.P3)
        self.assertIsNone(records[2].priority)

    def test_repo_level_split_isolation_and_manifest_roundtrip(self):
        with self.assertRaises(ValueError):
            validate_repo_split_isolation({
                'train': ['org/a', 'org/b'],
                'val': ['org/b'],
                'test': ['org/c'],
            })

        raw_by_split = {
            'train': {
                'org/train-1': [
                    _mock_issue(1, 'Fix prod crash', '2026-02-01T00:00:00Z', ['bug', 'critical']),
                    _mock_issue(2, 'Add CLI flag', '2026-02-01T02:00:00Z', ['enhancement']),
                ],
            },
            'val': {
                'org/val-1': [
                    _mock_issue(3, 'Update README docs', '2026-02-02T00:00:00Z', ['documentation', 'low']),
                ],
            },
            'test': {
                'org/test-1': [
                    _mock_issue(4, 'Speed up parser benchmark', '2026-02-03T00:00:00Z', ['performance']),
                ],
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / 'se_issues'
            manifest = build_dataset_from_raw(raw_by_split, out_dir, command='unit-test')
            self.assertEqual(manifest['format_version'], DATASET_FORMAT_VERSION)
            self.assertEqual(manifest['total_samples'], 4)
            self.assertTrue(manifest['repo_overlap_check']['passed'])

            loaded_manifest = json.loads((out_dir / 'manifest.json').read_text(encoding='utf-8'))
            for split in ('train', 'val', 'test'):
                expected_sha = loaded_manifest['splits'][split]['sha256']
                self.assertEqual(file_sha256(out_dir / f'{split}.jsonl'), expected_sha)

            splits = load_dataset_splits(out_dir, verify_isolation=True)
            train_repos = {r.repo for r in splits['train']}
            val_repos = {r.repo for r in splits['val']}
            test_repos = {r.repo for r in splits['test']}
            self.assertEqual(train_repos & val_repos, set())
            self.assertEqual(train_repos & test_repos, set())
            self.assertEqual(val_repos & test_repos, set())
            self.assertEqual(splits['train'][0].task.task_id, 'org/train-1#1')
            self.assertEqual(splits['train'][0].priority, Priority.P0)
            self.assertIsNone(splits['train'][1].priority)


if __name__ == '__main__':
    unittest.main()
