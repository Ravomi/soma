"""MOSS-Live 1.1 WebSocket realtime brain bridge (Refs #68).

Connects to ``wss://api.moss.cn/v1/realtime?model=moss-live-1.1`` using
``Authorization: Bearer $MOSS_API_KEY`` (never hardcoded).

The protocol helpers are pure stdlib so they can be tested without network
access or optional third-party dependencies. Installing ``websockets`` enables
live async connections via :class:`MossLiveBridge`.
"""
from collections.abc import Callable
from dataclasses import dataclass
import base64
import json
import os
from typing import Any
from urllib.parse import urlencode

from model.duplex_runtime import ActionPrimitive, parse_dsl_line

DEFAULT_WS_BASE_URL = 'wss://api.moss.cn/v1/realtime'
DEFAULT_MODEL = 'moss-live-1.1'

ROBOT_INSTRUCTIONS = (
    'You are the high-level real-time brain for a silent mobile robot. '
    'Output concise robot command lines only: '
    'STOP(), SEARCH(target), APPROACH(target), PICK(target), RETURN(target), PLACE(target), IDLE().'
)


@dataclass
class MossLiveConfig:
    base_url: str = DEFAULT_WS_BASE_URL
    model: str = DEFAULT_MODEL
    api_key_env: str = 'MOSS_API_KEY'
    instructions: str = ROBOT_INSTRUCTIONS
    memory_scope: str = 'session'


@dataclass(frozen=True)
class MossServerEvent:
    kind: str  # 'session_attached' | 'text' | 'primitive' | 'error' | 'other'
    text: str = ''
    primitive: ActionPrimitive | None = None
    session_id: str | None = None
    raw: dict[str, Any] | None = None


def build_ws_url(config: MossLiveConfig) -> str:
    query = urlencode({'model': config.model})
    sep = '&' if '?' in config.base_url else '?'
    return f'{config.base_url}{sep}{query}'


def build_auth_headers(api_key: str) -> dict[str, str]:
    key = api_key.strip()
    if not key:
        raise ValueError('API key must not be empty')
    return {'Authorization': f'Bearer {key}'}


def build_attach_session_frame(
    session_id: str | None = None,
    memory_scope: str = 'session',
) -> str:
    return json.dumps(
        {
            'action': 'attach_session',
            'session_id': session_id,
            'memory_scope': memory_scope,
        }
    )


def build_session_update_frame(instructions: str) -> str:
    return json.dumps(
        {
            'type': 'session.update',
            'session': {'instructions': instructions},
        }
    )


def build_audio_append_frame(pcm16_bytes: bytes) -> str:
    return json.dumps(
        {
            'type': 'input_audio_buffer.append',
            'audio': base64.b64encode(pcm16_bytes).decode('ascii'),
        }
    )


def parse_server_event(raw_message: str | bytes) -> MossServerEvent:
    text = raw_message.decode('utf-8', errors='replace') if isinstance(raw_message, bytes) else raw_message
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        primitive = parse_dsl_line(text)
        return MossServerEvent(
            kind='primitive' if primitive is not None else 'text',
            text=text,
            primitive=primitive,
        )

    event_type = str(data.get('type') or data.get('event') or data.get('action') or '')
    nested = data.get('data') if isinstance(data.get('data'), dict) else {}
    if event_type == 'session_attached':
        sid = data.get('session_id') or nested.get('session_id')
        return MossServerEvent(
            kind='session_attached',
            session_id=str(sid) if sid is not None else None,
            raw=data,
        )

    if event_type == 'session.updated':
        err_msg = str(nested.get('error') or '')
        if err_msg:
            return MossServerEvent(kind='error', text=err_msg, raw=data)
        return MossServerEvent(kind='session_updated', raw=data)

    if event_type == 'error' or 'error' in data:
        err = data.get('error')
        msg = err.get('message', str(err)) if isinstance(err, dict) else str(err)
        return MossServerEvent(kind='error', text=msg, raw=data)

    delta_text = (
        data.get('delta')
        or data.get('text')
        or (data.get('transcript') if isinstance(data.get('transcript'), str) else None)
    )
    if isinstance(delta_text, str) and delta_text.strip():
        primitive = parse_dsl_line(delta_text)
        if primitive is not None:
            return MossServerEvent(kind='primitive', text=delta_text, primitive=primitive, raw=data)
        return MossServerEvent(kind='text', text=delta_text, raw=data)

    return MossServerEvent(kind='other', raw=data)


class MossLiveBridge:
    """Async WebSocket client wrapper for MOSS-Live 1.1."""

    def __init__(self, config: MossLiveConfig | None = None):
        self.config = config or MossLiveConfig()

    def _get_api_key(self) -> str:
        key = os.environ.get(self.config.api_key_env, '').strip()
        if not key:
            raise RuntimeError(
                f'Missing API key: set environment variable {self.config.api_key_env}'
            )
        return key

    async def listen(
        self,
        *,
        on_primitive: Callable[[ActionPrimitive], None] | None = None,
        on_event: Callable[[MossServerEvent], None] | None = None,
        session_id: str | None = None,
    ) -> None:
        try:
            import websockets  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                'Optional dependency missing: install `websockets` to connect to MOSS-Live.'
            ) from exc

        url = build_ws_url(self.config)
        headers = build_auth_headers(self._get_api_key())
        async with websockets.connect(url, additional_headers=headers) as ws:
            await ws.send(
                build_attach_session_frame(
                    session_id=session_id,
                    memory_scope=self.config.memory_scope,
                )
            )
            await ws.send(build_session_update_frame(self.config.instructions))
            async for message in ws:
                event = parse_server_event(message)
                if on_event is not None:
                    on_event(event)
                if event.primitive is not None and on_primitive is not None:
                    on_primitive(event.primitive)
