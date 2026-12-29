import math
import unittest

from model.duplex_runtime import (
    ActionPrimitive,
    FullDuplexRuntime,
    ProprioState,
    VisionDetection,
    VoiceCommand,
    parse_dsl_line,
)
from model.model_soma_core import SomaCore, SomaCoreConfig


class TestFullDuplexRuntime(unittest.TestCase):
    def test_fetch_find_and_approach(self):
        rt = FullDuplexRuntime(memory_tau_s=1.0)
        out1 = rt.tick(0.0, voice=VoiceCommand(0.0, intent='fetch', target='cup'))
        self.assertEqual(out1.action.name, 'SEARCH')
        self.assertTrue(any(f.code == 'ACK' for f in out1.feedback))

        out2 = rt.tick(0.02, detections=[VisionDetection(0.02, 'cup', 0.3, 0.4, 0.9)])
        self.assertEqual(out2.action.name, 'APPROACH')
        self.assertEqual(out2.action.target, 'cup')
        self.assertAlmostEqual(out2.action.x, 0.3)
        self.assertAlmostEqual(out2.action.y, 0.4)
        self.assertTrue(any(f.code == 'FOUND' for f in out2.feedback))

    def test_interrupt_and_retarget_in_single_tick(self):
        rt = FullDuplexRuntime()
        rt.tick(0.0, voice=VoiceCommand(0.0, intent='fetch', target='cup'))
        rt.tick(0.02, detections=[VisionDetection(0.02, 'cup', 0.2, 0.2, 0.95)])
        rt.enqueue_action(ActionPrimitive(name='APPROACH', target='cup'))
        rt.enqueue_action(ActionPrimitive(name='PICK', target='cup'))

        out = rt.tick(
            0.04,
            voice=VoiceCommand(0.04, intent='fetch', target='bottle', interrupt=True),
        )
        self.assertTrue(out.cancel_slow_stream)
        self.assertTrue(out.interrupt_tts)
        self.assertEqual(out.receipt, 'PREEMPTED')
        self.assertEqual(rt.memory.target, 'bottle')
        self.assertEqual(len(rt.action_queue), 0)
        self.assertEqual(out.action.name, 'SEARCH')

    def test_silent_jit_rebind_and_large_drift_replan(self):
        rt = FullDuplexRuntime(rebind_radius=0.15, drift_replan_radius=0.45)
        rt.tick(0.0, voice=VoiceCommand(0.0, intent='fetch', target='cup'))
        rt.tick(0.02, detections=[VisionDetection(0.02, 'cup', 0.20, 0.20, 0.9)])

        # Small drift: silently re-bind queued action without triggering replan.
        rt.enqueue_action(ActionPrimitive(name='APPROACH', target='cup', x=0.20, y=0.20))
        small = rt.tick(0.04, detections=[VisionDetection(0.04, 'cup', 0.26, 0.24, 0.9)])
        self.assertFalse(small.need_replan)
        self.assertFalse(small.cancel_slow_stream)
        self.assertAlmostEqual(small.action.x, 0.26)
        self.assertAlmostEqual(small.action.y, 0.24)
        self.assertEqual(small.receipt, 'DRIFTED_REBIND')

        # Large drift: clear stale queue and request replan.
        rt.enqueue_action(ActionPrimitive(name='PICK', target='cup'))
        large = rt.tick(0.06, detections=[VisionDetection(0.06, 'cup', 0.90, 0.80, 0.9)])
        self.assertTrue(large.need_replan)
        self.assertTrue(large.cancel_slow_stream)
        self.assertEqual(len(rt.action_queue), 0)

    def test_memory_decay_and_lost_degradation(self):
        rt = FullDuplexRuntime(memory_tau_s=1.0, lost_threshold=0.25)
        rt.tick(0.0, voice=VoiceCommand(0.0, intent='fetch', target='cup'))
        rt.tick(0.02, detections=[VisionDetection(0.02, 'cup', 0.5, 0.1, 0.9)])

        # Briefly out of view: still tracks last remembered pose.
        brief = rt.tick(0.52)
        self.assertEqual(brief.action.name, 'APPROACH')
        self.assertAlmostEqual(brief.action.x, 0.5)

        # Past decay threshold: degrades to SEARCH and reports LOST once.
        lost1 = rt.tick(2.02)
        self.assertEqual(lost1.action.name, 'SEARCH')
        self.assertTrue(lost1.need_replan)
        self.assertTrue(any(f.code == 'LOST' for f in lost1.feedback))

        lost2 = rt.tick(2.04)
        self.assertFalse(any(f.code == 'LOST' for f in lost2.feedback))

    def test_blocked_reports_without_deadlock_and_recovers(self):
        rt = FullDuplexRuntime()
        rt.tick(0.0, voice=VoiceCommand(0.0, intent='fetch', target='cup'))
        rt.tick(0.02, detections=[VisionDetection(0.02, 'cup', 0.4, 0.4, 0.9)])

        blocked = rt.tick(0.04, proprio=ProprioState(0.04, blocked=True))
        self.assertEqual(blocked.action.name, 'STOP')
        self.assertEqual(blocked.receipt, 'BLOCKED')
        self.assertTrue(any(f.code == 'BLOCKED' for f in blocked.feedback))

        recovered = rt.tick(0.06, proprio=ProprioState(0.06, blocked=False))
        self.assertEqual(recovered.action.name, 'APPROACH')

    def test_release_gating_blocks_unsupported_place(self):
        rt = FullDuplexRuntime()
        rt.enqueue_action(ActionPrimitive(name='PLACE', target='cup'))
        denied = rt.tick(0.0, proprio=ProprioState(0.0, holding='cup', supported=False))
        self.assertEqual(denied.action.name, 'STOP')
        self.assertEqual(denied.receipt, 'RELEASE_DENIED')
        self.assertTrue(any(f.code == 'RELEASE_DENIED' for f in denied.feedback))

        rt.enqueue_action(ActionPrimitive(name='PLACE', target='cup'))
        allowed = rt.tick(0.02, proprio=ProprioState(0.02, holding='cup', supported=True))
        self.assertEqual(allowed.action.name, 'PLACE')

    def test_parse_dsl_line(self):
        cmd = parse_dsl_line('APPROACH(cup)')
        self.assertEqual(cmd, ActionPrimitive(name='APPROACH', target='cup', reason='dsl'))
        self.assertIsNone(parse_dsl_line('INVALID(cup)'))

    def test_with_soma_core_variable_dt_is_finite(self):
        core = SomaCore(SomaCoreConfig(width=16, num_hidden_layers=2, dynamic_decay=False))
        rt = FullDuplexRuntime(soma_core=core)
        for ts in (0.0, 0.0, 0.02, 0.09, 0.50, 0.52):
            out = rt.tick(ts, detections=[VisionDetection(ts, 'cup', 0.1, 0.2, 0.8)])
            self.assertIsNotNone(out.soma_activity)
            self.assertTrue(math.isfinite(out.soma_activity))


if __name__ == '__main__':
    unittest.main()
