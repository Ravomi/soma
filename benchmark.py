"""Short synthetic training benchmark for the default Soma model."""
import argparse
import time

import torch
from torch.nn import functional as F

from model.model_soma import SomaConfig, SomaForCausalLM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda'])
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    config = SomaConfig()
    model = SomaForCausalLM(config).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters())
    tokens = torch.randint(config.vocab_size, (8, 129), device=args.device)

    def step():
        optimizer.zero_grad(set_to_none=True)
        logits, _, _ = model(tokens[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        loss.item()  # Synchronize device work before timing the next step.

    step()
    start = time.perf_counter()
    for _ in range(5):
        step()
    elapsed = time.perf_counter() - start
    print(f'{args.device}: {5 * tokens[:, 1:].numel() / elapsed:,.0f} tokens/s')


if __name__ == '__main__':
    main()
