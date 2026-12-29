import json
import os
import threading
import unittest
from unittest import mock

from app.brain_bridge import (
    BrainConfig,
    SiliconFlowBrainBridge,
    build_payload,
    encode_image_data_url,
    iter_sse_primitives,
)
from model.duplex_runtime import ActionPrimitive


def _sse_chunk(text: str) -> bytes:
    payload = json.dumps({'choices': [{'delta': {'content': text}}]})
    return f'data: {payload}\n\n'.encode('utf-8')


class TestBrainBridge(unittest.TestCase):
    def test_build_payload_with_image_and_receipt(self):
        cfg = BrainConfig(model='Qwen/Qwen3-VL-32B-Instruct', image_detail='low')
        data_url = encode_image_data_url(b'jpeg-bytes')
        payload = build_payload(cfg, 'get the cup', image_data_url=data_url, receipt='LOST')

        self.assertEqual(payload['model'], 'Qwen/Qwen3-VL-32B-Instruct')
        self.assertTrue(payload['stream'])
        user_parts = payload['messages'][1]['content']
        self.assertEqual(user_parts[0]['type'], 'image_url')
        self.assertEqual(user_parts[0]['image_url']['detail'], 'low')
        self.assertIn('[robot_receipt=LOST]', user_parts[1]['text'])

    def test_iter_sse_primitives_streams_line_by_line(self):
        stream = [
            _sse_chunk('APPROACH('),
            _sse_chunk('cup)\n'),
            _sse_chunk('not a valid line\n'),
            _sse_chunk('PICK(cup)'),
            b'data: [DONE]\n\n',
        ]
        got = list(iter_sse_primitives(stream))
        self.assertEqual(
            got,
            [
                ActionPrimitive(name='APPROACH', target='cup', reason='dsl'),
                ActionPrimitive(name='PICK', target='cup', reason='dsl'),
            ],
        )

    def test_iter_sse_primitives_respects_cancel_event(self):
        cancel = threading.Event()
        cancel.set()
        stream = [_sse_chunk('APPROACH(cup)\n')]
        self.assertEqual(list(iter_sse_primitives(stream, cancel_event=cancel)), [])

    def test_missing_env_key_raises_clear_error(self):
        bridge = SiliconFlowBrainBridge(BrainConfig(api_key_env='NONEXISTENT_SOMA_TEST_KEY'))
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop('NONEXISTENT_SOMA_TEST_KEY', None)
            with self.assertRaises(RuntimeError) as ctx:
                bridge._get_api_key()
            self.assertIn('NONEXISTENT_SOMA_TEST_KEY', str(ctx.exception))


if __name__ == '__main__':
    unittest.main()
