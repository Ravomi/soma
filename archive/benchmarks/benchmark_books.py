"""Cross-book FP32 byte prediction with a near-parameter-matched control."""
import argparse
import hashlib
from pathlib import Path
import statistics
import time

import torch
from torch.nn import functional as F

from benchmark_text import corpus, evaluate
from model.event_memory import EventMemory
from model.model_soma import SomaConfig, SomaForCausalLM


def run(name, seed, train, valid, epochs):
    device = train.device
    torch.manual_seed(seed)
    model = SomaForCausalLM(SomaConfig(256, 72 if name == 'wide' else 64, 2))
    if name == 'memory':
        model = EventMemory(model)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    rng = torch.Generator().manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(epochs):
        order = torch.randperm(len(train), generator=rng).to(device)
        for idx in order.split(128):
            batch = train[idx]
            scores, aux, *_ = model(batch[:, :-1])
            loss = F.cross_entropy(scores.flatten(0, 1), batch[:, 1:].reshape(-1))
            if name == 'memory':
                loss = loss + 0.05 * aux.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
    if device.type == 'cuda':
        torch.cuda.synchronize()
    rate = len(train)*32*epochs/(time.perf_counter()-start)
    peak = torch.cuda.max_memory_allocated()/2**20 if device.type == 'cuda' else None
    ppl = evaluate(model.eval(), valid)
    print(name, seed, sum(p.numel() for p in model.parameters()), ppl, round(rate), peak, flush=True)
    return ppl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 44, 45])
    parser.add_argument('--epochs', type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train = torch.cat(corpus()).to(args.device)
    raw = Path('out/pride.txt').read_bytes()
    print('validation sha256', hashlib.sha256(raw).hexdigest())
    text = raw.replace(b'\r\n', b'\n').split(b'Chapter I.]', 1)[1]
    valid = torch.tensor(list(text[:32769]), device=args.device).unfold(0, 33, 32)
    print('target bytes', len(train)*32, len(valid)*32)
    print('model seed parameters byte_ppl train_bytes/s peak_train_MiB')
    for name in ('base', 'wide', 'memory'):
        results = [run(name, seed, train, valid, args.epochs) for seed in args.seeds]
        print(name, 'mean, population std', statistics.mean(results), statistics.pstdev(results))


if __name__ == '__main__':
    main()
