"""Full-duplex robot runtime skeleton (Phase 1, Refs #68).

Bridges asynchronous perception/voice streams (vision detections, voice
commands/barge-in, proprioception) and an optional fixed-size ``SomaCore``
fast-brain tick loop using:

- A single causal timestamp axis with closed-form ``dt`` freshness decay.
- Slot-selective event injection (only updates active slots on arrival).
- Mid-stream preemption on interrupt / stop commands within a single tick.
- Commit-time silent JIT pose re-binding for small target drift.
- Release gating before irreversible ``PLACE`` primitives.
"""
from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any

import torch


@dataclass(frozen=True)
class VisionDetection:
    timestamp_s: float
    label: str
    x: float
    y: float
    confidence: float = 1.0
    area: float = 0.0


@dataclass(frozen=True)
class VoiceCommand:
    timestamp_s: float
    intent: str  # 'find' | 'fetch' | 'stop' | 'status'
    target: str | None = None
    text: str = ''
    interrupt: bool = False


@dataclass(frozen=True)
class ProprioState:
    timestamp_s: float
    blocked: bool = False
    holding: str | None = None
    near_goal: bool = False
    supported: bool = False
    battery: float = 1.0


@dataclass(frozen=True)
class ActionPrimitive:
    name: str  # 'IDLE' | 'STOP' | 'SEARCH' | 'APPROACH' | 'PICK' | 'RETURN' | 'PLACE'
    target: str | None = None
    x: float | None = None
    y: float | None = None
    reason: str = ''


@dataclass(frozen=True)
class FeedbackEvent:
    timestamp_s: float
    code: str  # 'ACK' | 'FOUND' | 'DRIFTED_REBIND' | 'LOST' | 'BLOCKED' | 'PREEMPTED' | 'RELEASE_DENIED' | 'HOLDING'
    message: str
    interrupt_tts: bool = False


@dataclass
class ObjectSlot:
    label: str
    x: float
    y: float
    confidence: float
    last_seen_s: float
    freshness: float = 1.0


@dataclass
class TaskMemory:
    intent: str = 'idle'
    target: str | None = None
    phase: str = 'idle'  # 'idle' | 'searching' | 'approaching' | 'carrying' | 'stopped'
    last_receipt: str = 'IDLE'
    objects: dict[str, ObjectSlot] = field(default_factory=dict)


@dataclass
class TickOutput:
    timestamp_s: float
    dt_s: float
    action: ActionPrimitive
    feedback: list[FeedbackEvent] = field(default_factory=list)
    cancel_slow_stream: bool = False
    interrupt_tts: bool = False
    need_replan: bool = False
    receipt: str = 'IDLE'
    soma_activity: float | None = None


def parse_dsl_line(line: str) -> ActionPrimitive | None:
    """Parse a single self-contained streaming Robot DSL line.

    Example formats: ``STOP()``, ``APPROACH(cup)``, ``PICK(cup)``, ``PLACE(cup)``.
    """
    text = line.strip()
    if not text or '(' not in text or not text.endswith(')'):
        return None
    op, rest = text.split('(', 1)
    name = op.strip().upper()
    if name not in {'IDLE', 'STOP', 'SEARCH', 'APPROACH', 'PICK', 'RETURN', 'PLACE'}:
        return None
    arg = rest[:-1].strip().strip('"\'')
    return ActionPrimitive(name=name, target=arg or None, reason='dsl')


class _SomaDtStepper:
    """Lightweight continuous-time ``dt`` stepper wrapping an existing ``SomaCore``."""

    def __init__(self, core: Any, device: torch.device):
        self.core = core
        self.device = device
        self.state = None
        self.width = int(core.config.width)
        self.core.eval()

    @torch.no_grad()
    def step(self, features: list[float], dt_s: float) -> float:
        x = torch.zeros(1, self.width, dtype=torch.float32, device=self.device)
        n = min(len(features), self.width)
        if n > 0:
            x[0, :n] = torch.tensor(features[:n], dtype=torch.float32, device=self.device)

        h = x
        next_states = []
        total_rate = 0.0
        dt_clamped = max(0.0, float(dt_s))
        for i, layer in enumerate(self.core.layers):
            h_norm = layer.norm(h)
            current = layer.current(h_norm)
            if self.state is None:
                voltage = spikes = torch.zeros_like(current)
            else:
                voltage, spikes = self.state[i]

            base_decay = (
                (0.2 * layer.decay_logit + 0.5).clamp(0.0, 1.0)
                if layer.hard_sigmoid
                else layer.decay_logit.sigmoid()
            )
            # Closed-form continuous-time decay: alpha(dt) = base_decay ** (dt / 0.02s).
            scale = dt_clamped / 0.02
            decay = base_decay.clamp(min=1e-4, max=1.0 - 1e-6).pow(scale)
            voltage = decay * voltage + current + layer.recurrent(spikes)
            if layer.voltage_clamp is not None:
                voltage = voltage.clamp(-layer.voltage_clamp, layer.voltage_clamp)
            fired = (voltage >= 1.0).to(current.dtype)
            voltage = voltage - fired
            if layer.voltage_clamp is not None:
                voltage = voltage.clamp(-layer.voltage_clamp, layer.voltage_clamp)
            h = h + layer.residual_scale * layer.readout(fired)
            next_states.append((voltage, fired))
            total_rate += float(fired.mean().item())

        self.state = next_states
        return total_rate / max(1, len(self.core.layers))


class FullDuplexRuntime:
    """50 Hz fast-brain runtime with memory slots, preemption, and JIT re-binding."""

    def __init__(
        self,
        *,
        memory_tau_s: float = 2.0,
        lost_threshold: float = 0.25,
        rebind_radius: float = 0.15,
        drift_replan_radius: float = 0.45,
        soma_core: Any = None,
        device: str = 'cpu',
    ):
        if memory_tau_s <= 0:
            raise ValueError('memory_tau_s must be positive')
        if not (0.0 < lost_threshold <= 1.0):
            raise ValueError('lost_threshold must be in (0, 1]')
        if rebind_radius < 0 or drift_replan_radius < rebind_radius:
            raise ValueError('Expected 0 <= rebind_radius <= drift_replan_radius')

        self.memory_tau_s = memory_tau_s
        self.lost_threshold = lost_threshold
        self.rebind_radius = rebind_radius
        self.drift_replan_radius = drift_replan_radius

        self.memory = TaskMemory()
        self.proprio = ProprioState(timestamp_s=0.0)
        self.action_queue: deque[ActionPrimitive] = deque()
        self.last_timestamp_s: float | None = None
        self._lost_reported_for: str | None = None
        self._last_holding: str | None = None

        self._soma = (
            _SomaDtStepper(soma_core, torch.device(device))
            if soma_core is not None
            else None
        )

    def enqueue_action(self, primitive: ActionPrimitive) -> None:
        self.action_queue.append(primitive)

    def _decay_slots(self, dt_s: float) -> None:
        if dt_s <= 0.0:
            return
        factor = math.exp(-dt_s / self.memory_tau_s)
        for slot in self.memory.objects.values():
            slot.freshness *= factor

    def _preempt(self, ts: float, feedback: list[FeedbackEvent], message: str) -> None:
        self.action_queue.clear()
        self._lost_reported_for = None
        feedback.append(
            FeedbackEvent(
                timestamp_s=ts,
                code='PREEMPTED',
                message=message,
                interrupt_tts=True,
            )
        )

    def tick(
        self,
        timestamp_s: float,
        *,
        detections: list[VisionDetection] | None = None,
        voice: VoiceCommand | None = None,
        proprio: ProprioState | None = None,
    ) -> TickOutput:
        if self.last_timestamp_s is None:
            dt_s = 0.0
        else:
            dt_s = max(0.0, timestamp_s - self.last_timestamp_s)
        self.last_timestamp_s = timestamp_s

        feedback: list[FeedbackEvent] = []
        cancel_slow_stream = False
        interrupt_tts = False
        need_replan = False
        receipt = 'IDLE'

        # 1. Closed-form continuous-time decay of object freshness slots.
        self._decay_slots(dt_s)

        # 2. Slot-selective proprioception update.
        if proprio is not None:
            self.proprio = proprio
            if proprio.holding and proprio.holding != self._last_holding:
                feedback.append(
                    FeedbackEvent(
                        timestamp_s=timestamp_s,
                        code='HOLDING',
                        message=f'holding {proprio.holding}',
                    )
                )
            self._last_holding = proprio.holding

        # 3. Slot-selective voice command handling (preempts in 1 tick).
        if voice is not None:
            if voice.intent == 'stop':
                self._preempt(timestamp_s, feedback, 'stopped by voice command')
                self.memory.intent = 'stop'
                self.memory.target = None
                self.memory.phase = 'stopped'
                cancel_slow_stream = True
                interrupt_tts = True
                receipt = 'PREEMPTED'
            elif voice.intent in {'find', 'fetch'}:
                target_changed = voice.target != self.memory.target
                if voice.interrupt or (self.memory.phase not in {'idle', 'stopped'} and target_changed):
                    self._preempt(
                        timestamp_s,
                        feedback,
                        f'switched target to {voice.target}',
                    )
                    cancel_slow_stream = True
                    interrupt_tts = True
                    receipt = 'PREEMPTED'
                else:
                    feedback.append(
                        FeedbackEvent(
                            timestamp_s=timestamp_s,
                            code='ACK',
                            message=f'ok, {voice.intent} {voice.target}',
                        )
                    )
                self.memory.intent = voice.intent
                self.memory.target = voice.target
                self.memory.phase = 'searching'
                self._lost_reported_for = None
            elif voice.intent == 'status':
                msg = (
                    f'{self.memory.phase}'
                    if not self.memory.target
                    else f'{self.memory.phase} {self.memory.target}'
                )
                feedback.append(FeedbackEvent(timestamp_s=timestamp_s, code='ACK', message=msg))

        # 4. Slot-selective vision updates with silent JIT pose re-binding.
        active_target = self.memory.target
        for det in detections or ():
            prev = self.memory.objects.get(det.label)
            is_target = active_target is not None and det.label == active_target
            if prev is None:
                self.memory.objects[det.label] = ObjectSlot(
                    label=det.label,
                    x=det.x,
                    y=det.y,
                    confidence=det.confidence,
                    last_seen_s=det.timestamp_s,
                    freshness=1.0,
                )
                if is_target:
                    self._lost_reported_for = None
                    feedback.append(
                        FeedbackEvent(
                            timestamp_s=timestamp_s,
                            code='FOUND',
                            message=f'found {det.label} at ({det.x:.2f}, {det.y:.2f})',
                        )
                    )
                    receipt = 'FOUND'
            else:
                drift = math.hypot(det.x - prev.x, det.y - prev.y)
                prev.x = det.x
                prev.y = det.y
                prev.confidence = det.confidence
                prev.last_seen_s = det.timestamp_s
                prev.freshness = 1.0
                if is_target:
                    self._lost_reported_for = None
                    if drift > self.drift_replan_radius:
                        self.action_queue.clear()
                        need_replan = True
                        cancel_slow_stream = True
                        receipt = 'LOST'
                        feedback.append(
                            FeedbackEvent(
                                timestamp_s=timestamp_s,
                                code='DRIFTED_REBIND',
                                message=f'{det.label} shifted {drift:.2f}, replanning',
                            )
                        )
                    elif drift > 0.0 and drift <= self.rebind_radius:
                        receipt = 'DRIFTED_REBIND'
                        feedback.append(
                            FeedbackEvent(
                                timestamp_s=timestamp_s,
                                code='DRIFTED_REBIND',
                                message=f'jit rebind {det.label} ({det.x:.2f}, {det.y:.2f})',
                            )
                        )

        # 5. Obstacle check (never deadlocks the control loop).
        if self.proprio.blocked:
            action = ActionPrimitive(name='STOP', target=active_target, reason='blocked')
            receipt = 'BLOCKED'
            feedback.append(
                FeedbackEvent(
                    timestamp_s=timestamp_s,
                    code='BLOCKED',
                    message='path blocked, waiting',
                )
            )
        elif self.memory.phase == 'stopped':
            action = ActionPrimitive(name='STOP', reason='voice_stop')
        elif self.action_queue:
            queued = self.action_queue.popleft()
            # Release gating: block irreversible PLACE without support confirmation.
            if queued.name == 'PLACE' and not self.proprio.supported:
                action = ActionPrimitive(name='STOP', target=queued.target, reason='release_gated')
                receipt = 'RELEASE_DENIED'
                need_replan = True
                feedback.append(
                    FeedbackEvent(
                        timestamp_s=timestamp_s,
                        code='RELEASE_DENIED',
                        message='cannot place without support surface',
                    )
                )
            else:
                # Commit-time re-bind to freshest known coordinates if available.
                slot = self.memory.objects.get(queued.target) if queued.target else None
                if slot is not None and slot.freshness >= self.lost_threshold:
                    action = ActionPrimitive(
                        name=queued.name,
                        target=queued.target,
                        x=slot.x,
                        y=slot.y,
                        reason='jit_commit',
                    )
                else:
                    action = queued
                if receipt == 'IDLE':
                    receipt = queued.name
        elif self.memory.intent in {'find', 'fetch'} and active_target is not None:
            slot = self.memory.objects.get(active_target)
            if self.proprio.holding == active_target:
                self.memory.phase = 'carrying'
                action = ActionPrimitive(name='RETURN', target=active_target, reason='carrying')
                if receipt == 'IDLE':
                    receipt = 'CARRYING'
            elif slot is not None and slot.freshness >= self.lost_threshold:
                self.memory.phase = 'approaching'
                action = ActionPrimitive(
                    name='APPROACH',
                    target=active_target,
                    x=slot.x,
                    y=slot.y,
                    reason='tracked',
                )
                if receipt == 'IDLE':
                    receipt = 'APPROACH'
            else:
                self.memory.phase = 'searching'
                action = ActionPrimitive(name='SEARCH', target=active_target, reason='target_lost')
                if slot is not None and self._lost_reported_for != active_target:
                    self._lost_reported_for = active_target
                    need_replan = True
                    receipt = 'LOST'
                    feedback.append(
                        FeedbackEvent(
                            timestamp_s=timestamp_s,
                            code='LOST',
                            message=f'lost sight of {active_target}',
                        )
                    )
        else:
            action = ActionPrimitive(name='IDLE')

        self.memory.last_receipt = receipt

        soma_activity = None
        if self._soma is not None:
            target_slot = self.memory.objects.get(active_target) if active_target else None
            features = [
                1.0 if detections else 0.0,
                1.0 if voice is not None else 0.0,
                1.0 if self.proprio.blocked else 0.0,
                target_slot.freshness if target_slot is not None else 0.0,
                target_slot.x if target_slot is not None else 0.0,
                target_slot.y if target_slot is not None else 0.0,
                1.0 if self.proprio.holding is not None else 0.0,
                1.0 if self.memory.intent == 'fetch' else 0.0,
            ]
            soma_activity = self._soma.step(features, dt_s)

        return TickOutput(
            timestamp_s=timestamp_s,
            dt_s=dt_s,
            action=action,
            feedback=feedback,
            cancel_slow_stream=cancel_slow_stream,
            interrupt_tts=interrupt_tts,
            need_replan=need_replan,
            receipt=receipt,
            soma_activity=soma_activity,
        )
