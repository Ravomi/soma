"""Bounded, single-model cache for batch-one inference with explicit prefixes."""
from collections import OrderedDict

import torch


class PrefixCache:
    def __init__(self, model, capacity=4):
        if capacity < 1:
            raise ValueError('capacity must be positive')
        self.model = model
        self.capacity = capacity
        self._entries = OrderedDict()
        self._signature = None

    def clear(self):
        self._entries.clear()
        self._signature = None

    @torch.inference_mode()
    def prefill(self, ids, prefix_len):
        """Return suffix logits, final state and rates. ids is a list of ints."""
        if self.model.training:
            raise ValueError('Prefix caching requires model.eval()')
        if not 0 <= prefix_len <= len(ids):
            raise ValueError('Invalid prefix length')
        device = self.model.embedding.weight.device
        if not prefix_len or prefix_len == len(ids):
            return self.model(torch.tensor([ids], device=device))

        # Detect model moves, parameter replacement and in-place weight updates.
        signature = tuple((id(p), p.device, p.dtype, p._version) for p in self.model.parameters())
        if signature != self._signature:
            self.clear()
            self._signature = signature

        key = tuple(ids[:prefix_len])
        if key not in self._entries:
            _, state, _ = self.model(torch.tensor([key], device=device))
            if len(self._entries) == self.capacity:
                self._entries.popitem(last=False)
            self._entries[key] = [(v.clone(), s.clone()) for v, s in state]
        self._entries.move_to_end(key)
        # SpikingBlock reads the initial state without modifying it in-place.
        return self.model(torch.tensor([ids[prefix_len:]], device=device), self._entries[key])
