"""Byte-level next-token prediction on separate chapters of Gutenberg #11."""
import hashlib
import math
from pathlib import Path
import re

import torch
from torch.nn import functional as F

from model.event_memory import EventMemory
from model.model_soma import SomaConfig, SomaForCausalLM


def corpus():
    raw = Path('out/alice.txt').read_bytes()
    print('sha256', hashlib.sha256(raw).hexdigest())
    text = raw.decode('utf-8').replace('\r\n', '\n').split('*** END OF')[0]
    chapters = re.split(r'^CHAPTER [IVX]+\.\n', text, flags=re.M)[1:]
    if len(chapters) != 12:
        raise ValueError('Expected twelve chapters of Gutenberg #11')
    return [torch.tensor(list(c.encode())).unfold(0, 33, 32) for c in chapters]


@torch.inference_mode()
def evaluate(model, valid):
    total = 0.
    for batch in valid.split(32):
        logits = model(batch[:, :-1])[0]
        total += F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1), reduction='sum').item()
    return math.exp(total / (len(valid)*32))


def main():
    torch.set_num_threads(1)
    chapters = corpus()
    train, valid = torch.cat(chapters[:10]), torch.cat(chapters[10:])
    print('target bytes', len(train)*32, len(valid)*32)
    for memory in (False, True):
        torch.manual_seed(42)
        model = SomaForCausalLM(SomaConfig(256, 64, 2))
        if memory:
            model = EventMemory(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
        rng = torch.Generator().manual_seed(42)
        for epoch in range(3):
            model.train()
            for indices in torch.randperm(len(train), generator=rng).split(32):
                batch = train[indices]
                logits, aux, *_ = model(batch[:, :-1])
                loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1))
                if memory:
                    loss = loss + 0.05 * aux.mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
            print('memory', memory, 'epoch', epoch+1, 'byte PPL', evaluate(model.eval(), valid))


if __name__ == '__main__':
    main()
