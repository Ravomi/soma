"""Vocabulary-free dynamic user-interest stream benchmark (Issue #31).

Explicit phases per session:
  1. interest formation (random binary preference per topic)
  2. reinforcement + stable queries (pre-drift retention)
  3. drift / overwrite + post-drift queries (overwrite accuracy)
  4. silent session gap + cross-session revisit queries

Compares under matched parameter budgets:
  - ``static_profile``: running frequency/sentiment-sum baseline
  - ``recency_profile``: last-seen-per-topic heuristic baseline
  - ``soma_static``: ``SomaCore(dynamic_decay=False)``
  - ``gru_matched``: ``nn.GRU`` sized to closely match ``soma_static`` params
"""
import argparse
import json
import math
from pathlib import Path
import random
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F

from model.model_soma_core import SomaCore, SomaCoreConfig

NUM_TOPICS = 6
FEAT_DIM = NUM_TOPICS + 4  # topic one-hot + [is_write, sentiment, is_query, is_gap]
IDX_WRITE = NUM_TOPICS
IDX_SENTIMENT = NUM_TOPICS + 1
IDX_QUERY = NUM_TOPICS + 2
IDX_GAP = NUM_TOPICS + 3

PHASE_NONE = 0
PHASE_STABLE = 1
PHASE_DRIFT = 2
PHASE_REVISIT = 3

ALL_MODES = ('static_profile', 'recency_profile', 'soma_static', 'gru_matched')


def count_params(module) -> int:
    return sum(p.numel() for p in module.parameters())


def split_seed(base_seed: int, split: str, batch_idx: int = 0) -> int:
    offsets = {'train': 1_000_000, 'val': 2_000_000, 'test': 3_000_000}
    if split not in offsets:
        raise ValueError(f'Unknown split: {split}')
    return int(base_seed) * 100_003 + offsets[split] + int(batch_idx)


def generate_sessions(
    batch: int,
    seq_len: int,
    seed: int,
    num_topics: int = NUM_TOPICS,
    return_ids: bool = False,
):
    """Generate a batch of dynamic user-interest sessions.

    Returns:
        features: float32 tensor of shape ``(batch, seq_len, num_topics + 4)``
        labels: int64 tensor of shape ``(batch, seq_len)`` (0/1 on queries, -100 elsewhere)
        phases: int64 tensor of shape ``(batch, seq_len)`` (0=none, 1=stable, 2=drift, 3=revisit)
        session_ids (optional): list of deterministic session IDs for split-isolation checks
    """
    if seq_len < 24:
        raise ValueError('seq_len must be at least 24 to fit all four phases')
    if num_topics < 2:
        raise ValueError('num_topics must be at least 2')

    feat_dim = num_topics + 4
    w_idx, s_idx, q_idx, g_idx = num_topics, num_topics + 1, num_topics + 2, num_topics + 3

    features = torch.zeros(batch, seq_len, feat_dim, dtype=torch.float32)
    labels = torch.full((batch, seq_len), -100, dtype=torch.long)
    phases = torch.zeros(batch, seq_len, dtype=torch.long)
    session_ids = []

    p1 = max(num_topics, seq_len // 4)
    p2 = max(p1 + 4, seq_len // 2)
    p3 = max(p2 + 6, (3 * seq_len) // 4)
    gap_len = max(3, (seq_len - p3) // 2)
    revisit_start = min(seq_len - 2, p3 + gap_len)

    for b in range(batch):
        sid = f'{seed}:{b}'
        session_ids.append(sid)
        rng = random.Random(f'interest:{sid}')

        prefs = [rng.randrange(2) for _ in range(num_topics)]
        written = []
        drifted = set()
        last_written_topic = None

        # Phase 1: interest formation (write each topic at least once in shuffled order).
        order = list(range(num_topics))
        rng.shuffle(order)
        for t in range(p1):
            topic = order[t] if t < num_topics else rng.randrange(num_topics)
            val = prefs[topic]
            features[b, t, topic] = 1.0
            features[b, t, w_idx] = 1.0
            features[b, t, s_idx] = 1.0 if val == 1 else -1.0
            if topic not in written:
                written.append(topic)
            last_written_topic = topic

        # Phase 2: reinforcement + stable queries (retention before drift).
        for t in range(p1, p2):
            roll = rng.random()
            if roll < 0.45:
                # Reinforce an existing preference so static frequency builds up.
                topic = rng.choice(written)
                val = prefs[topic]
                features[b, t, topic] = 1.0
                features[b, t, w_idx] = 1.0
                features[b, t, s_idx] = 1.0 if val == 1 else -1.0
                last_written_topic = topic
            else:
                # Stable query, avoiding echoing the immediately preceding write when possible.
                candidates = [k for k in written if k != last_written_topic] or written
                topic = rng.choice(candidates)
                features[b, t, topic] = 1.0
                features[b, t, q_idx] = 1.0
                labels[b, t] = prefs[topic]
                phases[b, t] = PHASE_STABLE
                last_written_topic = None

        # Phase 3: drift / overwrite + post-drift queries.
        n_drift = max(1, num_topics // 2)
        drift_targets = rng.sample(written, min(n_drift, len(written)))
        for idx, t in enumerate(range(p2, p3)):
            if idx < len(drift_targets):
                topic = drift_targets[idx]
                prefs[topic] = 1 - prefs[topic]
                drifted.add(topic)
                features[b, t, topic] = 1.0
                features[b, t, w_idx] = 1.0
                features[b, t, s_idx] = 1.0 if prefs[topic] == 1 else -1.0
                last_written_topic = topic
            elif idx == len(drift_targets):
                # One distractor gap step before querying drifted topics.
                features[b, t, g_idx] = 1.0
                last_written_topic = None
            else:
                drifted_list = sorted(drifted)
                candidates = [k for k in drifted_list if k != last_written_topic] or drifted_list
                topic = rng.choice(candidates)
                features[b, t, topic] = 1.0
                features[b, t, q_idx] = 1.0
                labels[b, t] = prefs[topic]
                phases[b, t] = PHASE_DRIFT
                last_written_topic = None

        # Phase 4a: silent session gap.
        for t in range(p3, revisit_start):
            features[b, t, g_idx] = 1.0

        # Phase 4b: cross-session revisit queries (mix of drifted and stable topics).
        drifted_list = sorted(drifted)
        stable_only = [k for k in written if k not in drifted]
        for idx, t in enumerate(range(revisit_start, seq_len)):
            if drifted_list and (idx % 2 == 0 or not stable_only):
                topic = drifted_list[(idx // 2) % len(drifted_list)]
            else:
                topic = stable_only[(idx // 2) % len(stable_only)]
            features[b, t, topic] = 1.0
            features[b, t, q_idx] = 1.0
            labels[b, t] = prefs[topic]
            phases[b, t] = PHASE_REVISIT

    if return_ids:
        return features, labels, phases, session_ids
    return features, labels, phases


class SomaStaticInterestModel(nn.Module):
    """Lightweight vocabulary-free ``SomaCore(dynamic_decay=False)`` wrapper."""

    def __init__(self, width: int, layers: int, feat_dim: int = FEAT_DIM, voltage_clamp: float = 4.0):
        super().__init__()
        self.width = width
        self.layers = layers
        self.in_proj = nn.Linear(feat_dim, width, bias=False)
        self.core = SomaCore(
            SomaCoreConfig(
                width=width,
                num_hidden_layers=layers,
                dynamic_decay=False,
                voltage_clamp=voltage_clamp,
            )
        )
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x, state=None):
        h = self.in_proj(x)
        h, next_state, _ = self.core(h, state)
        return self.head(h), next_state

    def state_bytes_fp16(self) -> int:
        return self.core.state_bytes(element_bytes=2)


class GRUMatchedInterestModel(nn.Module):
    """Parameter-matched ``nn.GRU`` baseline with the same linear encoder/head."""

    def __init__(self, hidden_size: int, layers: int, feat_dim: int = FEAT_DIM):
        super().__init__()
        self.width = hidden_size
        self.layers = layers
        self.in_proj = nn.Linear(feat_dim, hidden_size, bias=False)
        self.gru = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=layers,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, 2, bias=False)

    def forward(self, x, state=None):
        h = self.in_proj(x)
        h, next_state = self.gru(h, state)
        return self.head(h), next_state

    def state_bytes_fp16(self) -> int:
        return self.layers * self.width * 2


def find_matched_gru_hidden(target_params: int, layers: int, feat_dim: int = FEAT_DIM) -> int:
    """Binary-search GRU hidden size closest in parameter count to ``target_params``."""
    def gru_params(h: int) -> int:
        # in_proj (feat_dim * h) + head (2 * h) + GRU gates with bias
        total = feat_dim * h + 2 * h
        for _ in range(layers):
            total += 2 * (3 * h * h + 3 * h)
        return total

    lo, hi = 1, 1
    while gru_params(hi) < target_params:
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        if gru_params(mid) < target_params:
            lo = mid + 1
        else:
            hi = mid

    candidates = [lo]
    if lo > 1:
        candidates.append(lo - 1)
    return min(candidates, key=lambda h: (abs(gru_params(h) - target_params), h))


def _phase_accuracies(preds, labels, phases):
    mask_all = labels != -100
    correct = preds == labels

    def acc(mask):
        n = int(mask.sum())
        if n == 0:
            return None
        return round(100.0 * correct[mask].float().mean().item(), 2)

    return {
        'stable_acc': acc(phases == PHASE_STABLE),
        'drift_acc': acc(phases == PHASE_DRIFT),
        'revisit_acc': acc(phases == PHASE_REVISIT),
        'overall_acc': acc(mask_all),
    }


def eval_heuristic(mode: str, features, labels, phases, num_topics: int = NUM_TOPICS):
    """Run ``static_profile`` or ``recency_profile`` step-by-step and time inference."""
    batch, seq_len, _ = features.shape
    w_idx, s_idx, q_idx = num_topics, num_topics + 1, num_topics + 2
    preds = torch.zeros_like(labels)
    state = torch.zeros(batch, num_topics, dtype=torch.float32)

    t0 = time.perf_counter()
    for t in range(seq_len):
        step = features[:, t]
        topics = step[:, :num_topics]
        is_write = step[:, w_idx] > 0.5
        sentiment = step[:, s_idx].unsqueeze(-1)
        if is_write.any():
            if mode == 'static_profile':
                state[is_write] = state[is_write] + topics[is_write] * sentiment[is_write]
            elif mode == 'recency_profile':
                write_mask = topics[is_write] > 0.5
                s_vals = sentiment[is_write].expand_as(state[is_write])
                state[is_write] = torch.where(write_mask, s_vals, state[is_write])
            else:
                raise ValueError(f'Unknown heuristic mode: {mode}')

        is_query = step[:, q_idx] > 0.5
        if is_query.any():
            topic_score = (state[is_query] * topics[is_query]).sum(dim=-1)
            preds[is_query, t] = (topic_score > 0).long()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    step_ms = round(elapsed_ms / max(1, seq_len), 4)

    metrics = _phase_accuracies(preds, labels, phases)
    state_bytes_fp16 = num_topics * 2 if mode == 'static_profile' else math.ceil(num_topics / 8)
    return metrics, state_bytes_fp16, step_ms


def majority_shortcut_acc(labels) -> float:
    valid = labels[labels != -100]
    if valid.numel() == 0:
        return 0.0
    p1 = valid.float().mean().item()
    return round(100.0 * max(p1, 1.0 - p1), 2)


@torch.inference_mode()
def eval_neural(model, features, labels, phases, device):
    model.eval()
    x = features.to(device)
    logits, _ = model(x)
    preds = logits.argmax(dim=-1).cpu()
    metrics = _phase_accuracies(preds, labels, phases)

    # Measure per-step streaming inference latency on a single batch.
    sample = x[:min(8, x.size(0))]
    seq_len = sample.size(1)
    state = None
    t0 = time.perf_counter()
    for t in range(seq_len):
        _, state = model(sample[:, t:t + 1], state)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    step_ms = round(elapsed_ms / max(1, seq_len), 4)
    return metrics, step_ms


def train_neural(model, seed: int, steps: int, batch: int, seq_len: int, lr: float, device):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for step in range(steps):
        x, y, _ = generate_sessions(batch, seq_len, seed=split_seed(seed, 'train', step))
        x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, 2), y.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()


def build_neural(mode: str, seed: int, width: int, layers: int):
    torch.manual_seed(seed)
    if mode == 'soma_static':
        return SomaStaticInterestModel(width=width, layers=layers)
    if mode == 'gru_matched':
        target_params = count_params(SomaStaticInterestModel(width=width, layers=layers))
        hidden = find_matched_gru_hidden(target_params, layers=layers)
        torch.manual_seed(seed)
        return GRUMatchedInterestModel(hidden_size=hidden, layers=layers)
    raise ValueError(f'Unknown neural mode: {mode}')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modes', nargs='+', choices=ALL_MODES, default=list(ALL_MODES))
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 44, 45])
    parser.add_argument('--width', type=int, default=32)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--seq-len', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.005)
    parser.add_argument('--smoke', action='store_true', help='tiny settings for fast CPU verification')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--out', type=Path, default=None, help='optional JSONL output path')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    if device.type == 'cpu':
        torch.set_num_threads(1)

    if args.smoke:
        steps = 8
        batch = 8
        seq_len = 36
        eval_batch = 16
    else:
        steps = args.steps
        batch = args.batch
        seq_len = args.seq_len
        eval_batch = 128

    out_fh = args.out.open('w', encoding='utf-8') if args.out is not None else None
    try:
        for seed in args.seeds:
            test_x, test_y, test_p = generate_sessions(
                eval_batch, seq_len, seed=split_seed(seed, 'test')
            )
            shortcut_acc = majority_shortcut_acc(test_y)

            for mode in args.modes:
                if mode in ('static_profile', 'recency_profile'):
                    metrics, state_bytes_fp16, step_ms = eval_heuristic(
                        mode, test_x, test_y, test_p
                    )
                    record = {
                        'mode': mode,
                        'seed': seed,
                        'width': 0,
                        'layers': 0,
                        'params': 0,
                        'state_bytes_fp16': state_bytes_fp16,
                        'train_steps': 0,
                        'step_ms': step_ms,
                        'majority_baseline_acc': shortcut_acc,
                        **metrics,
                    }
                else:
                    model = build_neural(mode, seed, args.width, args.layers).to(device)
                    train_neural(model, seed, steps, batch, seq_len, args.lr, device)
                    metrics, step_ms = eval_neural(model, test_x, test_y, test_p, device)
                    record = {
                        'mode': mode,
                        'seed': seed,
                        'width': model.width,
                        'layers': model.layers,
                        'params': count_params(model),
                        'state_bytes_fp16': model.state_bytes_fp16(),
                        'train_steps': steps,
                        'step_ms': step_ms,
                        'majority_baseline_acc': shortcut_acc,
                        **metrics,
                    }

                line = json.dumps(record)
                if out_fh is not None:
                    out_fh.write(line + '\n')
                    out_fh.flush()
                else:
                    print(line, flush=True)
    finally:
        if out_fh is not None:
            out_fh.close()


if __name__ == '__main__':
    main(sys.argv[1:])
