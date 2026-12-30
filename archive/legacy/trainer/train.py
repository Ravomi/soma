import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from dataset.lm_dataset import IGNORE, TOKENIZER, JsonLines, collate
from model.model_soma import SomaConfig, SomaForCausalLM, load_model


def main():
    parser = argparse.ArgumentParser(description='Soma pretraining / assistant-only SFT')
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', type=Path, default=Path('out/soma.pt'))
    parser.add_argument('--init', help='Initialize from weights (fresh optimizer)')
    parser.add_argument('--width', type=int, default=256)
    parser.add_argument('--layers', type=int, default=4)
    parser.add_argument('--length', type=int, default=128)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if min(args.length, args.batch, args.epochs) < 1:
        parser.error('length, batch and epochs must be positive')
    torch.manual_seed(42)
    if args.init:
        model = load_model(args.init, args.device)
    else:
        config = SomaConfig(TOKENIZER.get_vocab_size(), args.width, args.layers)
        model = SomaForCausalLM(config).to(args.device)
    print(f'Parameters: {sum(p.numel() for p in model.parameters()):,}')
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loader = DataLoader(JsonLines(args.data, args.length), batch_size=args.batch, collate_fn=collate)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        total, count = 0.0, 0
        for step, (x, y) in enumerate(loader, 1):
            optimizer.zero_grad(set_to_none=True)
            logits, _, rates = model(x.to(args.device))
            loss = F.cross_entropy(logits.flatten(0, 1), y.to(args.device).flatten(), ignore_index=IGNORE)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            n = (y != IGNORE).sum().item()
            total += loss.item() * n
            count += n
            if step == 1 or step % 100 == 0:
                print(f'epoch={epoch+1} step={step} loss={loss.item():.4f} spike_rate={rates.mean().item():.3f}')
        if not count:
            raise ValueError('No supervised tokens. Check data or increase --length.')
        print(f'epoch={epoch+1} mean_loss={total/count:.4f}')
        tmp = args.out.with_suffix('.tmp')
        torch.save({'config': asdict(model.config), 'model': model.state_dict()}, tmp)
        tmp.replace(args.out)


if __name__ == '__main__':
    main()
