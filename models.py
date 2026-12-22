"""Task models returning (logits, embedding)."""
import numpy as np
from torch import nn
from torch.nn import functional as F


class LinearModel(nn.Module):
    def __init__(self, dim, num_classes=10, dropout=0.0):
        super().__init__()
        self.dim = int(np.prod(dim))
        self.lm = nn.Linear(self.dim, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        embedding = x.reshape(-1, self.dim)
        return self.lm(self.dropout(embedding)), embedding

    def get_embedding_dim(self):
        return self.dim


class MLP(nn.Module):
    def __init__(self, dim, emb_size=128, num_classes=10, dropout=0.0, use_nonlin=True):
        super().__init__()
        self.dim = int(np.prod(dim))
        self.embSize = emb_size
        self.lm1 = nn.Linear(self.dim, emb_size)
        self.linear = nn.Linear(emb_size, num_classes, bias=False)
        self.useNonLin = use_nonlin
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        embedding = self.lm1(x.reshape(-1, self.dim))
        if self.useNonLin:
            embedding = F.relu(embedding)
        return self.linear(self.dropout(embedding)), embedding

    def get_embedding_dim(self):
        return self.embSize
