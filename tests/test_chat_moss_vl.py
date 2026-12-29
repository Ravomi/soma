import io
import unittest
from contextlib import redirect_stdout
from unittest import mock

from app.chat_moss_vl import _format_reply, handle_line


class TestChatMossVl(unittest.TestCase):
    def test_format_reply(self):
        self.assertEqual(_format_reply({'silent': True, 'elapsed_s': 0.5}), '[silence] (0.5s)')
        self.assertEqual(
            _format_reply({'silent': False, 'text': 'A red square.', 'elapsed_s': 1.2}),
            'A red square. (1.2s)',
        )

    def test_handle_prompt_and_quit(self):
        buf = io.StringIO()
        with mock.patch('app.chat_moss_vl._post_json', return_value={'silent': False, 'text': 'ok', 'elapsed_s': 0.4}) as post:
            with redirect_stdout(buf):
                self.assertTrue(handle_line('http://localhost:18080', 'hello'))
        post.assert_called_once_with('http://localhost:18080', '/prompt', {'prompt': 'hello'})
        self.assertIn('ok (0.4s)', buf.getvalue())
        self.assertFalse(handle_line('http://localhost:18080', '/q'))


if __name__ == '__main__':
    unittest.main()
