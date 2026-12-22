"""Task-model training and deterministic inference shared across rounds."""
from copy import deepcopy
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader


class Strategy:
    def __init__(self, X, Y, idxs_lb, net, handler, args):
        self.X, self.Y, self.idxs_lb = X, Y, idxs_lb
        self.net, self.handler, self.args = net, handler, args
        requested = args['device']
        if requested == 'auto':
            requested = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(requested)
        self.n_classes = args['n_classes']

    def update(self, idxs_lb):
        self.idxs_lb = idxs_lb

    def train(self):
        # Reset weights and BatchNorm statistics to the shared initial model.
        self.clf = deepcopy(self.net).to(self.device)
        optimizer = torch.optim.Adam(self.clf.parameters(), lr=self.args['lr'])
        indices = np.flatnonzero(self.idxs_lb)
        loader = DataLoader(self.handler(self.X[indices], self.Y[indices], transform=self.args['transform']),
                            shuffle=True, **self.args['loader_tr_args'])
        for _ in range(self.args['max_epochs']):
            self.clf.train()
            for inputs, labels, _ in loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                logits, _ = self.clf(inputs)
                F.cross_entropy(logits, labels).backward()
                for parameter in self.clf.parameters():
                    if parameter.grad is not None:
                        parameter.grad.clamp_(-0.1, 0.1)
                optimizer.step()
        self.epochs_trained = self.args['max_epochs']

    @torch.no_grad()
    def predict(self, X, Y):
        loader = DataLoader(self.handler(X, Y, transform=self.args['transformTest']), shuffle=False,
                            **self.args['loader_te_args'])
        self.clf.eval()
        predictions = torch.zeros(len(Y), dtype=torch.long)
        for inputs, _, indices in loader:
            logits, _ = self.clf(inputs.to(self.device))
            predictions[indices] = logits.argmax(1).cpu()
        return predictions

    @torch.no_grad()
    def get_embedding(self, X, Y, return_probs=False):
        loader = DataLoader(self.handler(X, Y, transform=self.args['transformTest']), shuffle=False,
                            **self.args['loader_te_args'])
        self.clf.eval()
        embeddings = torch.zeros(len(Y), self.clf.get_embedding_dim())
        probabilities = torch.zeros(len(Y), self.n_classes) if return_probs else None
        for inputs, _, indices in loader:
            logits, hidden = self.clf(inputs.to(self.device))
            embeddings[indices] = hidden.cpu()
            if return_probs:
                probabilities[indices] = logits.softmax(1).cpu()
        return (embeddings, probabilities) if return_probs else embeddings
