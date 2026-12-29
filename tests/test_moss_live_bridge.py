import json
import os
import unittest
from unittest import mock

from app.moss_live_bridge import (
    MossLiveBridge,
    MossLiveConfig,
    build_attach_session_frame,
    build_audio_append_frame,
    build_auth_headers,
    build_session_update_frame,
    build_ws_url,
    parse_server_event,
)
from model.duplex_runtime import ActionPrimitive


class TestMossLiveBridge(unittest.TestCase):
    def test_build_url_and_headers(self):
        cfg = MossLiveConfig(model='moss-live-1.1')
        self.assertEqual(
            build_ws_url(cfg),
            'wss://api.moss.cn/v1/realtime?model=moss-live-1.1',
        )
        self.assertEqual(
            build_auth_headers('test-token'),
            {'Authorization': 'Bearer test-token'},
        )

    def test_build_control_and_audio_frames(self):
        attach = json.loads(build_attach_session_frame(session_id='s1'))
        self.assertEqual(attach['action'], 'attach_session')
        self.assertEqual(attach['session_id'], 's1')

        update = json.loads(build_session_update_frame('hello'))
        self.assertEqual(update['type'], 'session.update')
        self.assertEqual(update['session']['instructions'], 'hello')

        audio = json.loads(build_audio_append_frame(b'\x00\x01\x02\x03'))
        self.assertEqual(audio['type'], 'input_audio_buffer.append')
        self.assertEqual(audio['audio'], 'AAECAw==')

    def test_parse_server_events(self):
        attached = parse_server_event(
            json.dumps({'type': 'session_attached', 'session_id': 'sess_123'})
        )
        self.assertEqual(attached.kind, 'session_attached')
        self.assertEqual(attached.session_id, 'sess_123')

        nested_attached = parse_server_event(
            json.dumps(
                {
                    'action': 'session_attached',
                    'data': {
                        'actual_model_id': 'moss-live-1.1-2026-12-03',
                        'session_id': 'sess_456',
                    },
                }
            )
        )
        self.assertEqual(nested_attached.kind, 'session_attached')
        self.assertEqual(nested_attached.session_id, 'sess_456')

        updated = parse_server_event(
            json.dumps({'action': 'session.updated', 'data': {'error': '', 'tools': []}})
        )
        self.assertEqual(updated.kind, 'session_updated')

        prim = parse_server_event(json.dumps({'delta': 'APPROACH(cup)'}))
        self.assertEqual(prim.kind, 'primitive')
        self.assertEqual(
            prim.primitive,
            ActionPrimitive(name='APPROACH', target='cup', reason='dsl'),
        )

        err = parse_server_event(
            json.dumps({'type': 'error', 'error': {'message': 'unauthorized'}})
        )
        self.assertEqual(err.kind, 'error')
        self.assertEqual(err.text, 'unauthorized')

    def test_missing_env_key_raises_clear_error(self):
        bridge = MossLiveBridge(MossLiveConfig(api_key_env='NONEXISTENT_MOSS_TEST_KEY'))
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop('NONEXISTENT_MOSS_TEST_KEY', None)
            with self.assertRaises(RuntimeError) as ctx:
                bridge._get_api_key()
            self.assertIn('NONEXISTENT_MOSS_TEST_KEY', str(ctx.exception))


if __name__ == '__main__':
    unittest.main()
