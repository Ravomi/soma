"""Minimal runnable CLI for the Phase 1 full-duplex robot runtime (Refs #68).

Modes:
  - ``demo``: offline simulation of a 50 Hz loop with find -> drift -> interrupt -> block.
  - ``moss``: connects to MOSS-Live 1.1 via WebSocket using ``MOSS_API_KEY`` from env.
"""
import argparse
import asyncio
import time

from app.moss_live_bridge import MossLiveBridge, MossLiveConfig, MossServerEvent
from model.duplex_runtime import (
    ActionPrimitive,
    FullDuplexRuntime,
    ProprioState,
    VisionDetection,
    VoiceCommand,
)
from model.model_soma_core import SomaCore, SomaCoreConfig


def _print_tick(out) -> None:
    fb = ', '.join(f'{f.code}:{f.message}' for f in out.feedback)
    extra = f' | fb=[{fb}]' if fb else ''
    flags = []
    if out.cancel_slow_stream:
        flags.append('CANCEL_SLOW')
    if out.need_replan:
        flags.append('REPLAN')
    flag_str = f' | flags={",".join(flags)}' if flags else ''
    pos = ''
    if out.action.x is not None and out.action.y is not None:
        pos = f' ({out.action.x:.2f},{out.action.y:.2f})'
    print(
        f't={out.timestamp_s:5.2f}s dt={out.dt_s*1000:4.0f}ms '
        f'action={out.action.name}({out.action.target or ""}{pos}) '
        f'receipt={out.receipt}{flag_str}{extra}'
    )


def run_demo() -> None:
    core = SomaCore(SomaCoreConfig(width=32, num_hidden_layers=2, dynamic_decay=False))
    rt = FullDuplexRuntime(memory_tau_s=1.0, lost_threshold=0.25, soma_core=core)
    script = [
        (0.00, dict(voice=VoiceCommand(0.00, intent='fetch', target='cup'))),
        (0.02, dict(detections=[VisionDetection(0.02, 'cup', 0.20, 0.20, 0.92)])),
        (0.04, dict(detections=[VisionDetection(0.04, 'cup', 0.25, 0.22, 0.90)])),
        (0.06, dict(proprio=ProprioState(0.06, blocked=True))),
        (0.08, dict(proprio=ProprioState(0.08, blocked=False))),
        (0.10, dict(voice=VoiceCommand(0.10, intent='fetch', target='bottle', interrupt=True))),
        (0.12, dict(detections=[VisionDetection(0.12, 'bottle', 0.60, 0.30, 0.95)])),
        (1.80, dict()),
    ]
    for ts, kwargs in script:
        _print_tick(rt.tick(ts, **kwargs))


async def run_moss(model: str) -> None:
    rt = FullDuplexRuntime(memory_tau_s=2.0)
    bridge = MossLiveBridge(MossLiveConfig(model=model))

    def on_event(ev: MossServerEvent) -> None:
        if ev.kind == 'session_attached':
            print(f'[moss] session_attached id={ev.session_id}')
        elif ev.kind == 'error':
            print(f'[moss] error: {ev.text}')
        elif ev.kind == 'text':
            print(f'[moss] text: {ev.text}')

    def on_primitive(prim: ActionPrimitive) -> None:
        ts = time.monotonic()
        if prim.name == 'STOP':
            out = rt.tick(ts, voice=VoiceCommand(ts, intent='stop', interrupt=True))
        else:
            rt.enqueue_action(prim)
            out = rt.tick(ts)
        _print_tick(out)

    print(f'[moss] connecting to model={model} ... (Ctrl+C to quit)')
    await bridge.listen(on_primitive=on_primitive, on_event=on_event)


def main() -> None:
    parser = argparse.ArgumentParser(description='Soma full-duplex robot Phase 1 CLI')
    parser.add_argument('--mode', choices=('demo', 'moss'), default='demo')
    parser.add_argument('--model', default='moss-live-1.1')
    args = parser.parse_args()

    if args.mode == 'demo':
        run_demo()
    else:
        asyncio.run(run_moss(args.model))


if __name__ == '__main__':
    main()
