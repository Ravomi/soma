"""Experimental causal memory head shared by binding and byte prediction."""
import torch
from torch import nn
from torch.nn import functional as F

from model.model_soma import Spike


class EventMemory(nn.Module):
    def __init__(self, backbone, rank=32, *, dual=False):
        super().__init__()
        if dual and rank % 2:
            raise ValueError('Two memory banks require even rank')
        self.dual = dual
        self.backbone = backbone
        vocab, width = backbone.embedding.weight.shape
        self.address = nn.Embedding(vocab, rank)
        self.control = nn.Linear(2 * width, 2)

    def forward(self, ids, *, skip=False, last=False, mute_slow=False):
        if self.dual and skip:
            raise ValueError('Skipping requires single-bank memory')
        if skip and (self.training or torch.is_grad_enabled() or ids.device.type != 'cpu'):
            raise ValueError('Skipping supports CPU inference only')
        logits, _, _, events = self.backbone(ids, return_events=True)
        x = self.backbone.embedding(ids)
        values = F.rms_norm(x, (x.size(-1),))
        addresses = self.address(ids)
        if self.dual:
            # Stack banks on the batch axis; each bank normalizes its own keys.
            addresses = torch.cat(addresses.chunk(2, -1), dim=0)
        keys = F.normalize(addresses, dim=-1)
        previous = F.pad(values[:, :-1], (0, 0, 1, 0))
        select, drive = self.control(torch.cat((previous, events), -1)).chunk(2, -1)
        select, gates = select.sigmoid(), Spike.apply(drive)
        if self.dual:
            values = values.repeat(2, 1, 1)
            select = select.repeat(2, 1, 1)
            writes = torch.cat((gates, gates * 0.25))
        else:
            writes = gates
        pending = torch.zeros_like(keys[:, :1])
        memory = x.new_zeros(len(keys), keys.size(-1), x.size(-1))
        reads = []
        for t in range(ids.size(1)):
            value = values[:, t:t+1]
            gate = writes[:, t:t+1]
            if skip:
                active = gate[:, 0, 0].bool()
                if active.any():
                    k, m = pending[active], memory[active]
                    memory[active] = m + k.transpose(1, 2).bmm(value[active] - k.bmm(m))
            else:
                error = value - pending.bmm(memory)
                memory = memory + pending.transpose(1, 2).bmm(gate * error)
            key = keys[:, t:t+1]
            pending = torch.lerp(pending, key, select[:, t:t+1])
            if not last or t == ids.size(1) - 1:
                reads.append(key.bmm(memory))
        read = torch.cat(reads, 1)
        if self.dual:
            fast, slow = read.chunk(2, 0)
            read = fast if mute_slow else fast + slow
        extra = F.linear(read, self.backbone.embedding.weight)
        return (logits[:, -1:] if last else logits) + extra, gates
