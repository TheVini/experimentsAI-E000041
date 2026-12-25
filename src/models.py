import torch.nn as nn


class GRUNet(nn.Module):
    def __init__(self, din, hidden=64):
        super().__init__()
        self.rnn = nn.GRU(din, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        return self.out(self.rnn(x)[0]).squeeze(-1)

    def muon_params(self):
        """Declared before the run: the two stacked-gate matrices weight_ih_l0 (192 x d_in) and weight_hh_l0 (192 x 64), each orthogonalized as ONE matrix
        (the three gate blocks are not separated). Everything else (biases, the linear head) stays on AdamW."""
        return [self.rnn.weight_ih_l0, self.rnn.weight_hh_l0]
