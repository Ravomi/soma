"""Streaming OpenAI-compatible brain adapter for SiliconFlow (Refs #68).

Reads the API key exclusively from the ``SILICONFLOW_API_KEY`` environment
variable (never hardcoded). Uses only the Python standard library so it can
run in lightweight environments without extra SDK dependencies.
"""
from collections.abc import Callable, Iterable
from dataclasses import dataclass
import base64
import json
import os
import threading
import urllib.request

from model.duplex_runtime import ActionPrimitive, parse_dsl_line

DEFAULT_BASE_URL = 'https://api.siliconflow.cn/v1'
DEFAULT_MODEL = 'Qwen/Qwen3-VL-32B-Instruct'

SYSTEM_PROMPT = (
    'You are the high-level planner for a silent mobile robot. '
    'Do NOT speak conversationally or output explanations. '
    'Output one or more self-contained command lines only, chosen from:\n'
    'STOP()\n'
    'SEARCH(target)\n'
    'APPROACH(target)\n'
    'PICK(target)\n'
    'RETURN(target)\n'
    'PLACE(target)\n'
    'IDLE()\n'
    'Use short English nouns for target (e.g. cup, bottle).'
)


@dataclass
class BrainConfig:
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    api_key_env: str = 'SILICONFLOW_API_KEY'
    timeout_s: float = 15.0
    max_tokens: int = 64
    temperature: float = 0.0
    image_detail: str = 'low'


def encode_image_data_url(image_bytes: bytes, mime_type: str = 'image/jpeg') -> str:
    b64 = base64.b64encode(image_bytes).decode('ascii')
    return f'data:{mime_type};base64,{b64}'


def build_payload(
    config: BrainConfig,
    user_text: str,
    *,
    image_data_url: str | None = None,
    receipt: str | None = None,
) -> dict:
    parts: list[dict] = []
    if image_data_url:
        parts.append(
            {
                'type': 'image_url',
                'image_url': {'url': image_data_url, 'detail': config.image_detail},
            }
        )
    text = user_text.strip()
    if receipt:
        text = f'[robot_receipt={receipt}] {text}'.strip()
    parts.append({'type': 'text', 'text': text})

    return {
        'model': config.model,
        'stream': True,
        'temperature': config.temperature,
        'max_tokens': config.max_tokens,
        'messages': [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': parts},
        ],
    }


def iter_sse_primitives(
    lines: Iterable[bytes | str],
    cancel_event: threading.Event | None = None,
) -> Iterable[ActionPrimitive]:
    """Incrementally parse OpenAI-style SSE lines into ``ActionPrimitive`` commands."""
    buffer = ''
    for raw in lines:
        if cancel_event is not None and cancel_event.is_set():
            return
        line = raw.decode('utf-8', errors='replace') if isinstance(raw, bytes) else raw
        line = line.strip()
        if not line or not line.startswith('data:'):
            continue
        data = line[5:].strip()
        if data == '[DONE]':
            break
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            continue
        choices = chunk.get('choices') or []
        if not choices:
            continue
        delta = choices[0].get('delta') or {}
        content = delta.get('content')
        if not content:
            continue
        buffer += content
        while '\n' in buffer:
            cmd_line, buffer = buffer.split('\n', 1)
            primitive = parse_dsl_line(cmd_line)
            if primitive is not None:
                yield primitive

    if cancel_event is not None and cancel_event.is_set():
        return
    tail = buffer.strip()
    if tail:
        primitive = parse_dsl_line(tail)
        if primitive is not None:
            yield primitive


class SiliconFlowBrainBridge:
    """Streaming, cancellable SiliconFlow VLM/LLM client emitting robot primitives."""

    def __init__(self, config: BrainConfig | None = None):
        self.config = config or BrainConfig()

    def _get_api_key(self) -> str:
        key = os.environ.get(self.config.api_key_env, '').strip()
        if not key:
            raise RuntimeError(
                f'Missing API key: set environment variable {self.config.api_key_env}'
            )
        return key

    def stream_primitives(
        self,
        user_text: str,
        *,
        image_data_url: str | None = None,
        receipt: str | None = None,
        cancel_event: threading.Event | None = None,
        on_primitive: Callable[[ActionPrimitive], None] | None = None,
    ) -> list[ActionPrimitive]:
        url = self.config.base_url.rstrip('/') + '/chat/completions'
        payload = build_payload(
            self.config,
            user_text,
            image_data_url=image_data_url,
            receipt=receipt,
        )
        body = json.dumps(payload).encode('utf-8')
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                'Authorization': f'Bearer {self._get_api_key()}',
                'Content-Type': 'application/json',
                'Accept': 'text/event-stream',
            },
            method='POST',
        )

        results: list[ActionPrimitive] = []
        with urllib.request.urlopen(req, timeout=self.config.timeout_s) as resp:
            for primitive in iter_sse_primitives(resp, cancel_event=cancel_event):
                results.append(primitive)
                if on_primitive is not None:
                    on_primitive(primitive)
        return results
