"""Streaming chunk-consistency benchmark for associative event memory (Issue #9).

Wraps ``SomaForCausalLM`` with a standalone ``StreamingEventMemory`` using the
exact single-bank recurrence of ``model/event_memory.py``, exposing explicit
``state = (backbone_state, memory, pending, prev_value)`` across chunks.
"""
import argparse
import json
import random
import sys

import torch
from torch import nn
from torch.nn import functional as F

from benchmark_credit import pairs
from benchmark_stream import stream
from model.model_soma import SomaConfig, SomaForCausalLM, Spike

MODES = ('full_state', 'backbone_only', 'reset_all')


class StreamingEventMemory(nn.Module):
    """Single-bank event memory with explicit streaming state carry-over."""

    def __init__(self, backbone: SomaForCausalLM, rank: int = 32):
        super().__init__()
        self.backbone = backbone
        self.rank = rank
        vocab, width = backbone.embedding.weight.shape
        self.width = width
        self.address = nn.Embedding(vocab, rank)
        self.control = nn.Linear(2 * width, 2)

    def init_state(self, batch: int, device=None, dtype=None):
        memory = torch.zeros(batch, self.rank, self.width, device=device, dtype=dtype)
        pending = torch.zeros(batch, 1, self.rank, device=device, dtype=dtype)
        prev_value = torch.zeros(batch, 1, self.width, device=device, dtype=dtype)
        return (None, memory, pending, prev_value)

    def forward(self, ids, state=None, *, skip: bool = False):
        if skip and (self.training or torch.is_grad_enabled() or ids.device.type != 'cpu'):
            raise ValueError('Skipping supports CPU inference only')

        batch, seq_len = ids.shape
        if state is None:
            backbone_state, memory, pending, prev_value = self.init_state(
                batch, device=ids.device, dtype=self.backbone.embedding.weight.dtype
            )
        else:
            backbone_state, memory, pending, prev_value = state
            dtype = self.backbone.embedding.weight.dtype
            if memory is None:
                memory = torch.zeros(batch, self.rank, self.width, device=ids.device, dtype=dtype)
            if pending is None:
                pending = torch.zeros(batch, 1, self.rank, device=ids.device, dtype=dtype)
            if prev_value is None:
                prev_value = torch.zeros(batch, 1, self.width, device=ids.device, dtype=dtype)

        logits, next_backbone_state, _, events = self.backbone(
            ids, backbone_state, return_events=True
        )
        x = self.backbone.embedding(ids)
        values = F.rms_norm(x, (x.size(-1),))
        keys = F.normalize(self.address(ids), dim=-1)
        previous = torch.cat((prev_value, values[:, :-1]), dim=1)
        select, drive = self.control(torch.cat((previous, events), dim=-1)).chunk(2, dim=-1)
        select, gates = select.sigmoid(), Spike.apply(drive)

        reads = []
        for t in range(seq_len):
            value = values[:, t:t + 1]
            gate = gates[:, t:t + 1]
            if skip:
                active = gate[:, 0, 0].bool()
                if active.any():
                    k, m = pending[active], memory[active]
                    memory = memory.clone()
                    memory[active] = m + k.transpose(1, 2).bmm(value[active] - k.bmm(m))
            else:
                error = value - pending.bmm(memory)
                memory = memory + pending.transpose(1, 2).bmm(gate * error)
            key = keys[:, t:t + 1]
            pending = torch.lerp(pending, key, select[:, t:t + 1])
            reads.append(key.bmm(memory))

        read = torch.cat(reads, dim=1)
        extra = F.linear(read, self.backbone.embedding.weight)
        next_prev_value = values[:, -1:] if seq_len > 0 else prev_value
        next_state = (next_backbone_state, memory, pending, next_prev_value)
        return logits + extra, gates, next_state

    def state_bytes(self, element_bytes: int = 4) -> dict[str, int]:
        n_layers = len(self.backbone.layers)
        backbone_b = 2 * n_layers * self.width * element_bytes
        memory_b = self.rank * self.width * element_bytes
        pending_b = self.rank * element_bytes
        prev_val_b = self.width * element_bytes
        return {
            'backbone': backbone_b,
            'memory': memory_b,
            'pending': pending_b,
            'prev_value': prev_val_b,
            'total': backbone_b + memory_b + pending_b + prev_val_b,
        }


def detach_state(state, mode: str = 'full_state'):
    if state is None or mode == 'reset_all':
        return None
    backbone_state, memory, pending, prev_value = state
    det_bb = (
        None
        if backbone_state is None
        else [(v.detach(), s.detach()) for v, s in backbone_state]
    )
    if mode == 'backbone_only':
        return (det_bb, None, None, None)
    if mode == 'full_state':
        return (det_bb, memory.detach(), pending.detach(), prev_value.detach())
    raise ValueError(f'Unknown carry mode: {mode}')


def run_chunked(model: StreamingEventMemory, ids, boundaries: list[int]):
    """Run ``model`` over ``ids`` split at sorted interior ``boundaries``."""
    seq_len = ids.size(1)
    cuts = [0] + sorted(c for c in boundaries if 0 < c < seq_len) + [seq_len]
    state = None
    logits_parts, gate_parts = [], []
    for start, end in zip(cuts[:-1], cuts[1:]):
        z, g, state = model(ids[:, start:end], state)
        logits_parts.append(z)
        gate_parts.append(g)
    return torch.cat(logits_parts, dim=1), torch.cat(gate_parts, dim=1), state


def _max_state_diff(s1, s2) -> dict[str, float]:
    bb1, mem1, pend1, pv1 = s1
    bb2, mem2, pend2, pv2 = s2
    bb_diff = 0.0
    for (v1, sp1), (v2, sp2) in zip(bb1, bb2):
        bb_diff = max(bb_diff, (v1 - v2).abs().max().item(), (sp1 - sp2).abs().max().item())
    return {
        'backbone': bb_diff,
        'memory': (mem1 - mem2).abs().max().item(),
        'pending': (pend1 - pend2).abs().max().item(),
        'prev_value': (pv1 - pv2).abs().max().item(),
    }


def check_parity(model: StreamingEventMemory, ids, boundaries: list[int]) -> dict[str, float]:
    model.eval()
    with torch.inference_mode():
        full_logits, full_gates, full_state = model(ids)
        chunk_logits, chunk_gates, chunk_state = run_chunked(model, ids, boundaries)
    state_diffs = _max_state_diff(full_state, chunk_state)
    return {
        'logits': (full_logits - chunk_logits).abs().max().item(),
        'gates': (full_gates - chunk_gates).abs().max().item(),
        **state_diffs,
    }


def build_model(seed: int, width: int = 48, layers: int = 2, rank: int = 32):
    torch.manual_seed(seed)
    backbone = SomaForCausalLM(SomaConfig(10, width, layers))
    return StreamingEventMemory(backbone, rank=rank)


def chunks_with_mode(model: StreamingEventMemory, rows, window: int, mode: str):
    state = None
    for start in range(0, rows.size(1) - 1, window):
        x = rows[:, start:start + window + 1]
        logits, _, state = model(x[:, :-1], state)
        state = detach_state(state, mode=mode)
        yield logits, x[:, 1:]


def train_model(model: StreamingEventMemory, rows, window: int = 32, steps: int = 200, lr: float = 0.003):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    done = 0
    while done < steps:
        for logits, labels in chunks_with_mode(model, rows, window, mode='full_state'):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(logits.transpose(1, 2), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            done += 1
            if done >= steps:
                break
    return done


@torch.inference_mode()
def evaluate_mode(model: StreamingEventMemory, test_data, probes: dict[int, torch.Tensor], window: int, mode: str):
    model.eval()
    rows, ages = test_data
    preds = []
    for batch in rows.split(128):
        preds.append(
            torch.cat([z.argmax(-1) for z, _ in chunks_with_mode(model, batch, window, mode)], dim=1)
        )
    ok = torch.cat(preds, dim=0) == rows[:, 1:]
    far = ages >= 13
    cross = ages > (torch.arange(ages.size(1)) % window)

    def pct(mask):
        n = int(mask.sum())
        return None if n == 0 else round(100.0 * ok[mask].float().mean().item(), 2)

    pair_scores = {}
    for age, p_rows in probes.items():
        p_preds = []
        for batch in p_rows.split(128):
            last_logits = list(chunks_with_mode(model, batch, window, mode))[-1][0]
            p_preds.append(last_logits[:, -1].argmax(-1))
        p_ok = (torch.cat(p_preds) == p_rows[:, -1]).view(-1, 2)
        pair_scores[str(age)] = {
            'single': round(100.0 * p_ok.float().mean().item(), 2),
            'both': round(100.0 * p_ok.all(1).float().mean().item(), 2),
        }

    return {
        'cross32_acc': pct(far & cross),
        'within32_acc': pct(far & ~cross),
        'all_query_acc': pct(ages >= 1),
        'pair_scores': pair_scores,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 44, 45])
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--width', type=int, default=48)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--rank', type=int, default=32)
    parser.add_argument('--window', type=int, default=32)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(argv)
    torch.set_num_threads(1)

    if args.smoke:
        steps = 8
        train_batch, train_len = 8, 128
        eval_batch, eval_len = 32, 128
        pair_count = 16
    else:
        steps = args.steps
        train_batch, train_len = 16, 512
        eval_batch, eval_len = 256, 256
        pair_count = 64

    # Parity report on fixed probe sequence (batch=3, length=32).
    probe_model = build_model(args.seeds[0], width=args.width, layers=args.layers, rank=args.rank)
    probe_ids = pairs(16, count=3, seed=99)[:3, :32]
    rng = random.Random(123)
    rand_bounds = sorted(rng.sample(range(1, 32), 6))
    parity = {
        'after_key': check_parity(probe_model, probe_ids, [16]),
        'before_value': check_parity(probe_model, probe_ids, [17]),
        'mid_query': check_parity(probe_model, probe_ids, [24]),
        'token_by_token': check_parity(probe_model, probe_ids, list(range(1, 32))),
        'random': check_parity(probe_model, probe_ids, rand_bounds),
    }
    print(json.dumps({'check': 'parity', 'batch': 3, 'diffs': parity}), flush=True)

    test_data = stream(1001, eval_batch, eval_len)
    probes = {a: pairs(a, count=pair_count, seed=1002) for a in (32, 64)}

    for seed in args.seeds:
        train_rows, _ = stream(-seed - 10000, train_batch, train_len)
        model = build_model(seed, width=args.width, layers=args.layers, rank=args.rank)
        done = train_model(model, train_rows, window=args.window, steps=steps)
        bytes_fp32 = model.state_bytes(element_bytes=4)
        bytes_fp16 = model.state_bytes(element_bytes=2)

        for mode in MODES:
            metrics = evaluate_mode(model, test_data, probes, window=args.window, mode=mode)
            mode_bytes_fp32 = (
                bytes_fp32['total']
                if mode == 'full_state'
                else bytes_fp32['backbone']
                if mode == 'backbone_only'
                else 0
            )
            mode_bytes_fp16 = (
                bytes_fp16['total']
                if mode == 'full_state'
                else bytes_fp16['backbone']
                if mode == 'backbone_only'
                else 0
            )
            print(
                json.dumps(
                    {
                        'mode': mode,
                        'seed': seed,
                        'train_steps': done,
                        'state_bytes_fp32': mode_bytes_fp32,
                        'state_bytes_fp16': mode_bytes_fp16,
                        **metrics,
                    }
                ),
                flush=True,
            )


if __name__ == '__main__':
    main(sys.argv[1:])
