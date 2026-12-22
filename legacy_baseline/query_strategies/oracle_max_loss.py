import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .strategy import Strategy


class OracleMaxLoss(Strategy):
    """Select the largest current task losses using hidden labels in simulation."""

    @torch.no_grad()
    def query(self, n, *, oracle_pool_labels):
        indices = np.flatnonzero(~self.idxs_lb)
        if not 1 <= n <= len(indices):
            raise ValueError('Invalid maximum-loss oracle query size')

        targets = torch.as_tensor(oracle_pool_labels, dtype=torch.long)[indices]
        dataset = self.handler(self.X[indices], torch.zeros_like(targets),
                               transform=self.args['transformTest'])
        loader = DataLoader(dataset, shuffle=False, **self.args['loader_te_args'])
        losses = torch.empty(len(indices), dtype=torch.float64)
        entropies = torch.empty_like(losses)
        module_modes = [(module, module.training) for module in self.clf.modules()]
        try:
            self.clf.eval()
            for inputs, _, positions in loader:
                logits, _ = self.clf(inputs.to(self.device))
                batch_targets = targets[positions].to(self.device)
                losses[positions] = F.cross_entropy(logits, batch_targets, reduction='none').cpu().double()
                probabilities = logits.softmax(dim=1)
                entropies[positions] = (-torch.special.xlogy(probabilities, probabilities).sum(1)).cpu().double()
        finally:
            for module, training in module_modes:
                module.training = training

        if not torch.isfinite(losses).all() or not torch.isfinite(entropies).all():
            raise FloatingPointError('Non-finite maximum-loss oracle predictions')

        pool_losses = losses.numpy()
        # Pool indices are ascending, so stable sorting resolves ties by index.
        selected_positions = np.argsort(-pool_losses, kind='stable')[:n]
        selected_losses = pool_losses[selected_positions]
        selected_indices = indices[selected_positions]
        self.last_query_details = {
            'oracle_variant': 'oracle-max-loss',
            'uses_hidden_pool_labels': True,
            'candidate_pool_size': len(indices),
            'selected_indices': selected_indices.tolist(),
            'oracle_pool_loss_mean': float(pool_losses.mean()),
            'oracle_pool_loss_median': float(np.median(pool_losses)),
            'oracle_pool_loss_max': float(pool_losses.max()),
            'oracle_selected_loss_mean': float(selected_losses.mean()),
            'oracle_selected_loss_median': float(np.median(selected_losses)),
            'oracle_selected_loss_min': float(selected_losses.min()),
            'selected_entropy_mean': float(entropies[selected_positions].mean()),
        }
        return selected_indices
