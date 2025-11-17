import torch
import torch.nn as nn

class HadamardAdapter(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(hidden_size))
        self.bias  = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, x):
        return x * self.scale + self.bias
