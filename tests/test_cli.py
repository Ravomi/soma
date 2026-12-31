"""End-to-end tests for the ``python -m soma`` CLI."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout

from soma.cli import main as cli_main


class TestSomaCLI(unittest.TestCase):
    def _run(self, *args: str) -> str:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(list(args))
        self.assertEqual(rc, 0)
        return buf.getvalue()

    def test_full_cli_lifecycle_decide_prioritize_reflect_rollback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            state = str(Path(tmpdir) / 'brain.pt')
            tasks_file = Path(tmpdir) / 'tasks.json'
            tasks_file.write_text(
                json.dumps([
                    {'task_id': 'a', 'title': 'Minor typo in README docs', 'tags': ['docs']},
                    {'task_id': 'b', 'title': 'Urgent P0 prod auth crash', 'touches_prod': True},
                ]),
                encoding='utf-8',
            )

            # 1. Decide & prioritize
            dec_json = json.loads(
                self._run('--state', state, '--json', 'decide', '--title', 'Urgent P0 crash', '--touches-prod')
            )
            self.assertEqual(dec_json['priority'], 0)

            ranked = json.loads(self._run('--state', state, '--json', 'prioritize', str(tasks_file)))
            self.assertEqual(ranked[0]['task_id'], 'b')
            self.assertEqual(ranked[-1]['task_id'], 'a')

            # 2. Reflect & persist
            ref = json.loads(
                self._run(
                    '--state', state, '--json', 'reflect',
                    '--title', 'Fix CSS layout shift',
                    '--tags', 'ui',
                    '--actual-priority', 'P0',
                    '--rework-rounds', '2',
                    '--tests-failed',
                )
            )
            self.assertTrue(ref['accepted'])
            self.assertEqual(ref['version'], 'v1')
            self.assertTrue((Path(tmpdir) / 'brain.weights.pt').exists())
            self.assertTrue((Path(tmpdir) / 'brain.meta.json').exists())
            self.assertFalse((Path(tmpdir) / 'brain.pt').exists())

            # 3. History & status
            hist = json.loads(self._run('--state', state, '--json', 'history'))
            self.assertEqual(len(hist), 2)
            self.assertTrue(hist[-1]['active'])

            status = json.loads(self._run('--state', state, '--json', 'status'))
            self.assertEqual(status['active_version'], 'v1')

            # 4. Rollback
            rb = json.loads(self._run('--state', state, '--json', 'rollback', 'v0'))
            self.assertEqual(rb['active_version'], 'v0')

    def test_cli_session_commit_isolation_and_reset_state(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            state = str(Path(tmpdir) / 'brain.pt')

            # First evolve to v1 so we can verify reset-state preserves fast weights & version.
            ref = json.loads(
                self._run(
                    '--state', state, '--json', 'reflect',
                    '--title', 'Fix CSS layout shift',
                    '--tags', 'ui',
                    '--actual-priority', 'P0',
                    '--rework-rounds', '2',
                )
            )
            self.assertEqual(ref['version'], 'v1')
            sha_v1 = ref['checkpoint_sha256']

            # Commit two steps into projA and one into projB.
            self._run(
                '--state', state, '--json', 'decide',
                '--title', 'Prod auth crash', '--touches-prod',
                '--session', 'projA', '--commit-state', '--now-ts', '1700000000',
            )
            self._run(
                '--state', state, '--json', 'decide',
                '--title', 'Add unit test', '--tags', 'test',
                '--session', 'projA', '--commit-state', '--now-ts', '1700003600',
            )
            self._run(
                '--state', state, '--json', 'decide',
                '--title', 'Write docs', '--tags', 'docs',
                '--session', 'projB', '--commit-state', '--now-ts', '1700007200',
            )

            status = json.loads(self._run('--state', state, '--json', 'status'))
            self.assertEqual(status['sessions']['projA']['step_count'], 2)
            self.assertEqual(status['sessions']['projA']['last_event_ts'], 1700003600.0)
            self.assertEqual(status['sessions']['projB']['step_count'], 1)
            self.assertEqual(status['sessions']['projB']['last_event_ts'], 1700007200.0)

            # Reset projA only: projB stays intact, active_version and adapter SHA remain unchanged.
            rs = json.loads(
                self._run('--state', state, '--json', 'reset-state', '--session', 'projA')
            )
            self.assertEqual(rs['active_version'], 'v1')
            self.assertEqual(rs['sha'], sha_v1)
            self.assertEqual(rs['remaining_sessions'], ['projB'])

            status_after = json.loads(self._run('--state', state, '--json', 'status'))
            self.assertNotIn('projA', status_after['sessions'])
            self.assertEqual(status_after['sessions']['projB']['step_count'], 1)


if __name__ == '__main__':
    unittest.main()
