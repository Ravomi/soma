"""Auxiliary future-representation prediction benchmark for SomaCore (Issue #23).

Dataset:
  Each sample consists of:
    - prefix: ``[FACT_f, NOISE * distractor_len]`` (visible at inference)
    - future: paraphrased future segment carrying the same fact ``f`` under
      template A or B (``[START, VAL_f, END, NOISE]``)
  Paired validation/test samples hold distractors and phrasing identical while
  flipping only ``f ∈ {0, 1}``.

Conditions sharing identical ``SomaCore(dynamic_decay=False)`` backbone:
  - ``next_tok_only``: next-token CE on prefix + QA loss
  - ``aux_future_tok``: + auxiliary prediction of future tokens from prefix
  - ``aux_future_rep``: + auxiliary prediction of stop-grad future representation
    encoded from empty state strictly after the split point
  - ``aux_future_rep_shuffled``: negative control with batch-shuffled targets
"""
import argparse
import json
import random
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F

from model.model_soma_core import SomaCore, SomaCoreConfig

VOCAB_SIZE = 15
FACT_0, FACT_1 = 0, 1
NOISE_TOKENS = (2, 3, 4, 5)
PHRASE_A_START, PHRASE_A_END = 6, 7
PHRASE_B_START, PHRASE_B_END = 8, 9
PHRASE_A_VAL_0, PHRASE_A_VAL_1 = 10, 11
PHRASE_B_VAL_0, PHRASE_B_VAL_1 = 12, 13
QUERY_TOK = 14

FUTURE_LEN = 4
MODES = ('next_tok_only', 'aux_future_tok', 'aux_future_rep', 'aux_future_rep_shuffled')


def _make_future(fact: int, template: int, rng: random.Random):
    if template == 0:
        return [PHRASE_A_START, PHRASE_A_VAL_0 + fact, PHRASE_A_END, rng.choice(NOISE_TOKENS)]
    return [PHRASE_B_START, PHRASE_B_VAL_0 + fact, PHRASE_B_END, rng.choice(NOISE_TOKENS)]


def generate_batch(batch: int, seed: int, distractor_len: int = 12):
    rng = random.Random(seed)
    prefixes, futures, facts = [], [], []
    for _ in range(batch):
        fact = rng.randrange(2)
        template = rng.randrange(2)
        noise = [rng.choice(NOISE_TOKENS) for _ in range(distractor_len)]
        prefixes.append([fact] + noise + [QUERY_TOK])
        futures.append(_make_future(fact, template, rng))
        facts.append(fact)
    return (
        torch.tensor(prefixes, dtype=torch.long),
        torch.tensor(futures, dtype=torch.long),
        torch.tensor(facts, dtype=torch.long),
    )


def generate_paired_dataset(num_pairs: int, seed: int, distractor_len: int = 12):
    """Create paired opposite-fact samples with identical distractors and phrasing."""
    rng = random.Random(seed)
    prefixes, futures, facts = [], [], []
    for _ in range(num_pairs):
        template = rng.randrange(2)
        noise = [rng.choice(NOISE_TOKENS) for _ in range(distractor_len)]
        tail_noise = rng.choice(NOISE_TOKENS)
        for fact in (0, 1):
            prefixes.append([fact] + noise + [QUERY_TOK])
            if template == 0:
                fut = [PHRASE_A_START, PHRASE_A_VAL_0 + fact, PHRASE_A_END, tail_noise]
            else:
                fut = [PHRASE_B_START, PHRASE_B_VAL_0 + fact, PHRASE_B_END, tail_noise]
            futures.append(fut)
            facts.append(fact)
    return (
        torch.tensor(prefixes, dtype=torch.long),
        torch.tensor(futures, dtype=torch.long),
        torch.tensor(facts, dtype=torch.long),
    )


class FutureRepModel(nn.Module):
    """Shared ``SomaCore(dynamic_decay=False)`` backbone with optional training-only aux heads."""

    def __init__(self, width: int = 32, layers: int = 2, vocab_size: int = VOCAB_SIZE):
        super().__init__()
        self.width = width
        self.layers = layers
        self.embedding = nn.Embedding(vocab_size, width)
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.core = SomaCore(
            SomaCoreConfig(
                width=width,
                num_hidden_layers=layers,
                dynamic_decay=False,
                voltage_clamp=4.0,
            )
        )
        self.lm_head = nn.Linear(width, vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight
        self.qa_head = nn.Linear(width, 2, bias=False)

        # Training-only auxiliary heads (never used at inference).
        self.aux_tok_head = nn.Linear(width, FUTURE_LEN * vocab_size, bias=False)
        self.aux_rep_head = nn.Linear(width, width, bias=False)

    def encode_prefix(self, prefix_ids):
        x = self.embedding(prefix_ids)
        hidden, states, _ = self.core(x, state=None)
        lm_logits = self.lm_head(hidden)
        last_hidden = hidden[:, -1]
        qa_logits = self.qa_head(last_hidden)
        return lm_logits, qa_logits, last_hidden, states

    @torch.no_grad()
    def encode_future_stopgrad(self, future_ids):
        """Encode future segment from an empty state strictly after the split point."""
        x = self.embedding(future_ids)
        hidden, _, _ = self.core(x, state=None)
        return hidden.mean(dim=1).detach()


def extract_voltage_vec(states) -> torch.Tensor:
    return torch.cat([voltage for voltage, _ in states], dim=-1)


def train_condition(
    mode: str,
    seed: int,
    *,
    width: int = 32,
    layers: int = 2,
    steps: int = 250,
    batch: int = 32,
    distractor_len: int = 12,
    lr: float = 0.005,
    aux_weight: float = 0.5,
):
    torch.manual_seed(seed)
    model = FutureRepModel(width=width, layers=layers)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()

    t0 = time.perf_counter()
    target_vars = []
    for step in range(steps):
        prefix, future, facts = generate_batch(
            batch, seed=seed * 10000 + step, distractor_len=distractor_len
        )
        lm_logits, qa_logits, last_hidden, _ = model.encode_prefix(prefix)

        next_tok_loss = F.cross_entropy(
            lm_logits[:, :-1].reshape(-1, VOCAB_SIZE),
            prefix[:, 1:].reshape(-1),
        )
        qa_loss = F.cross_entropy(qa_logits, facts)
        loss = next_tok_loss + qa_loss

        if mode == 'aux_future_tok':
            aux_logits = model.aux_tok_head(last_hidden).view(batch, FUTURE_LEN, VOCAB_SIZE)
            aux_loss = F.cross_entropy(aux_logits.reshape(-1, VOCAB_SIZE), future.reshape(-1))
            loss = loss + aux_weight * aux_loss
        elif mode in ('aux_future_rep', 'aux_future_rep_shuffled'):
            z_target = model.encode_future_stopgrad(future)
            if mode == 'aux_future_rep_shuffled':
                # Break target-prefix pairing deterministically.
                perm = torch.roll(torch.arange(batch), shifts=1)
                z_target = z_target[perm]
            target_vars.append(z_target.var(dim=0, unbiased=False).mean().item())
            z_pred = model.aux_rep_head(last_hidden)
            aux_loss = F.mse_loss(z_pred, z_target)
            loss = loss + aux_weight * aux_loss
        elif mode != 'next_tok_only':
            raise ValueError(f'Unknown mode: {mode}')

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    train_sec = round(time.perf_counter() - t0, 3)
    mean_target_var = round(sum(target_vars) / len(target_vars), 6) if target_vars else None
    return model, train_sec, mean_target_var


@torch.no_grad()
def evaluate_qa_and_ce(model: FutureRepModel, prefix, facts):
    model.eval()
    lm_logits, qa_logits, _, states = model.encode_prefix(prefix)
    val_ce = F.cross_entropy(
        lm_logits[:, :-1].reshape(-1, VOCAB_SIZE),
        prefix[:, 1:].reshape(-1),
    ).item()
    ok = (qa_logits.argmax(dim=-1) == facts).view(-1, 2)
    single_acc = round(100.0 * ok.float().mean().item(), 2)
    both_acc = round(100.0 * ok.all(dim=1).float().mean().item(), 2)
    voltage = extract_voltage_vec(states).detach().clone()
    return round(val_ce, 4), single_acc, both_acc, voltage


def linear_probe_acc(train_v, train_y, test_v, test_y, seed: int = 0) -> float:
    torch.manual_seed(seed)
    probe = nn.Linear(train_v.size(-1), 2)
    opt = torch.optim.AdamW(probe.parameters(), lr=0.05)
    for _ in range(150):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(probe(train_v), train_y)
        loss.backward()
        opt.step()
    with torch.inference_mode():
        acc = (probe(test_v).argmax(dim=-1) == test_y).float().mean().item()
    return round(100.0 * acc, 2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modes', nargs='+', choices=MODES, default=list(MODES))
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 44, 45])
    parser.add_argument('--steps', type=int, default=250)
    parser.add_argument('--width', type=int, default=32)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--distractor-len', type=int, default=12)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.005)
    parser.add_argument('--aux-weight', type=float, default=0.5)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(argv)
    torch.set_num_threads(1)

    steps = 10 if args.smoke else args.steps
    batch = 8 if args.smoke else args.batch
    val_pairs = 16 if args.smoke else 128
    probe_pairs = 16 if args.smoke else 64

    probe_train_prefix, _, probe_train_facts = generate_paired_dataset(
        probe_pairs, seed=9001, distractor_len=args.distractor_len
    )
    val_prefix, _, val_facts = generate_paired_dataset(
        val_pairs, seed=9002, distractor_len=args.distractor_len
    )

    for seed in args.seeds:
        for mode in args.modes:
            model, train_sec, target_var = train_condition(
                mode,
                seed,
                width=args.width,
                layers=args.layers,
                steps=steps,
                batch=batch,
                distractor_len=args.distractor_len,
                lr=args.lr,
                aux_weight=args.aux_weight,
            )
            _, _, _, train_v = evaluate_qa_and_ce(model, probe_train_prefix, probe_train_facts)
            val_ce, single_acc, both_acc, test_v = evaluate_qa_and_ce(model, val_prefix, val_facts)
            probe_acc = linear_probe_acc(train_v, probe_train_facts, test_v, val_facts, seed=seed)

            print(
                json.dumps(
                    {
                        'mode': mode,
                        'seed': seed,
                        'steps': steps,
                        'paired_single_acc': single_acc,
                        'paired_both_acc': both_acc,
                        'val_ce': val_ce,
                        'probe_acc': probe_acc,
                        'target_var': target_var,
                        'train_sec': train_sec,
                    }
                ),
                flush=True,
            )


if __name__ == '__main__':
    main(sys.argv[1:])
