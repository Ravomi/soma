"""Interactive terminal CLI to chat with the local MOSS-VL-Realtime server."""
import argparse
import base64
import json
import pathlib
import sys
import urllib.error
import urllib.request

DEFAULT_URL = 'http://wayacuda:18080'


def _post_json(base_url: str, path: str, payload: dict, timeout_s: float = 30.0) -> dict:
    url = base_url.rstrip('/') + path
    body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(
        url,
        data=body,
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode('utf-8'))


def _get_json(base_url: str, path: str, timeout_s: float = 10.0) -> dict:
    url = base_url.rstrip('/') + path
    with urllib.request.urlopen(url, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode('utf-8'))


def _encode_file(path_str: str) -> str:
    data = pathlib.Path(path_str).expanduser().read_bytes()
    return base64.b64encode(data).decode('ascii')


def _capture_camera_b64() -> str:
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError('需要安装 opencv-python 才能使用 /cam，或改用 /img 图片路径') from exc
    cap = cv2.VideoCapture(0)
    try:
        if not cap.isOpened():
            raise RuntimeError('无法打开本机摄像头 /dev/video0')
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError('读取摄像头画面失败')
        ok, buf = cv2.imencode('.jpg', frame)
        if not ok:
            raise RuntimeError('JPEG 编码失败')
        return base64.b64encode(buf.tobytes()).decode('ascii')
    finally:
        cap.release()


def _format_reply(res: dict) -> str:
    elapsed = res.get('elapsed_s', '?')
    text = str(res.get('text', ''))
    for tag in ('<|round_start|>', '<|round_end|>', '<|silence|>', '<|response|>'):
        text = text.replace(tag, '')
    text = text.strip()
    if res.get('silent') or not text:
        return f'[silence] ({elapsed}s)'
    return f'{text} ({elapsed}s)'


def handle_line(base_url: str, line: str) -> bool:
    """Handle one interactive CLI line. Returns False to exit."""
    text = line.strip()
    if not text:
        return True
    if text in {'/q', '/quit', '/exit'}:
        return False
    if text == '/health':
        print(json.dumps(_get_json(base_url, '/health'), ensure_ascii=False))
        return True
    if text.startswith('/reset'):
        prompt = text[6:].strip() or None
        payload = {'prompt': prompt} if prompt else {}
        print(json.dumps(_post_json(base_url, '/reset', payload), ensure_ascii=False))
        return True
    if text.startswith('/img '):
        rest = text[5:].strip()
        parts = rest.split(None, 1)
        img_path = parts[0]
        prompt = parts[1] if len(parts) > 1 else None
        payload: dict = {'image_b64': _encode_file(img_path)}
        if prompt:
            payload['prompt'] = prompt
        res = _post_json(base_url, '/frame', payload)
        print(f'MOSS> {_format_reply(res)}')
        return True
    if text.startswith('/cam'):
        prompt = text[4:].strip() or None
        payload = {'image_b64': _capture_camera_b64()}
        if prompt:
            payload['prompt'] = prompt
        res = _post_json(base_url, '/frame', payload)
        print(f'MOSS> {_format_reply(res)}')
        return True

    res = _post_json(base_url, '/prompt', {'prompt': text})
    print(f'MOSS> {_format_reply(res)}')
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description='Chat with local MOSS-VL-Realtime server')
    parser.add_argument('--url', default=DEFAULT_URL, help='Server base URL')
    args = parser.parse_args()

    print(f'Connecting to {args.url} ...')
    try:
        health = _get_json(args.url, '/health', timeout_s=5.0)
        print(f'Ready: {json.dumps(health, ensure_ascii=False)}')
    except Exception as exc:
        print(f'Warning: health check failed ({exc})', file=sys.stderr)

    print('命令：直接输入文字对话 | /img 路径 [问题] | /cam [问题] | /reset [提示词] | /health | /q')
    while True:
        try:
            line = input('\nYou> ')
        except (EOFError, KeyboardInterrupt):
            print()
            break
        try:
            if not handle_line(args.url, line):
                break
        except (urllib.error.URLError, RuntimeError, FileNotFoundError, json.JSONDecodeError) as exc:
            print(f'Error: {exc}', file=sys.stderr)


if __name__ == '__main__':
    main()
