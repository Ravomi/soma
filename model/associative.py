"""Experimental next-token readout for the paired recall benchmark only."""
import torch
from torch import nn
from torch.nn import functional as F


class AssociativeReadout(nn.Module):
    """Bind adjacent tokens with a gated delta rule; query at the final token."""
    def __init__(self, backbone, rank=32):
        super().__init__()
        self.backbone = backbone
        vocab, width = backbone.embedding.weight.shape
        self.address = nn.Embedding(vocab, rank)
        self.write = nn.Linear(width, 1)

    def recall(self, ids):
        x = self.backbone.embedding(ids)
        values = F.rms_norm(x, (x.size(-1),))
        addresses = F.normalize(self.address(ids), dim=-1)
        gates = self.write(values).sigmoid()
        memory = x.new_zeros(x.size(0), addresses.size(-1), x.size(-1))
        for t in range(1, ids.size(1)):
            # Correct only the prediction along the previous token's address.
            key = addresses[:, t-1:t]
            error = values[:, t:t+1] - key.bmm(memory)
            memory = memory + key.transpose(1, 2).bmm(gates[:, t:t+1] * error)
        return addresses[:, -1:].bmm(memory).squeeze(1)

    def forward(self, ids):
        scores = self.backbone(ids)[0][:, -1]
        return scores + F.linear(self.recall(ids), self.backbone.embedding.weight)
