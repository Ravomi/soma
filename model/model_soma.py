from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class SomaConfig:
    vocab_size: int = 6400
    hidden_size: int = 256
    num_hidden_layers: int = 4

    def __post_init__(self):
        if min(self.vocab_size, self.hidden_size, self.num_hidden_layers) < 1:
            raise ValueError('Model dimensions must be positive')


class Spike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return (x >= 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return grad / (1 + 2 * x.abs()).square()


class SpikingBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.RMSNorm(width)
        self.current = nn.Linear(width, width, bias=False)
        self.recurrent = nn.Linear(width, width, bias=False)
        self.readout = nn.Linear(width, width, bias=False)
        # Different neurons start with different memory timescales.
        self.decay_logit = nn.Parameter(torch.linspace(0, 4, width))

    def communicate(self, drive, fired):
        """Default transmission is exactly the event used for subtractive reset."""
        return fired

    def forward(self, x, state, *, return_events=False):
        currents = self.current(self.norm(x))
        if state is None:
            voltage = spikes = torch.zeros_like(currents[:, 0])
        else:
            voltage, spikes = state
        decay = self.decay_logit.sigmoid()
        events = []
        for current in currents.unbind(dim=1):
            voltage = decay * voltage + current + self.recurrent(spikes)
            drive = voltage - 1.0
            fired = Spike.apply(drive)
            voltage = voltage - fired  # reset is independent of the communication rule
            spikes = self.communicate(drive, fired)
            events.append(spikes)
        events = torch.stack(events, dim=1)
        result = x + self.readout(events), (voltage, spikes), events.detach().mean()
        return (*result, events) if return_events else result


class SomaForCausalLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        d = config.hidden_size
        self.embedding = nn.Embedding(config.vocab_size, d)
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.layers = nn.ModuleList(SpikingBlock(d) for _ in range(config.num_hidden_layers))
        self.norm = nn.RMSNorm(d)

    def forward(self, input_ids, state=None, *, return_events=False):
        if state is not None and len(state) != len(self.layers):
            raise ValueError('Expected one state per layer')
        x = self.embedding(input_ids)
        states, rates = [], []
        for i, layer in enumerate(self.layers):
            previous = None if state is None else state[i]
            if return_events and i == 0:
                x, next_state, rate, events = layer(x, previous, return_events=True)
            else:
                x, next_state, rate = layer(x, previous)
            states.append(next_state)
            rates.append(rate)
        logits = F.linear(self.norm(x), self.embedding.weight)
        result = logits, states, torch.stack(rates)
        return (*result, events) if return_events else result


def load_model(path, device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = SomaForCausalLM(SomaConfig(**checkpoint['config']))
    model.load_state_dict(checkpoint['model'])
    return model.to(device)
