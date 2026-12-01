"""
PopArt value normalizer.

Adapted from the MAPPO / on-policy value-normalization style
(https://github.com/marlbenchmark/on-policy).
"""

import torch

class PopArt(torch.nn.Module):
    # running-mean normalizer for critic targets

    def __init__(self, input_dim, beta, epsilon, device):
        # initialize PopArt
        super().__init__()
        self.input_dim = int(input_dim)
        self.beta = float(beta)
        self.epsilon = float(epsilon)
        self.tpdv = dict(dtype=torch.float32, device=device)
        self.running_mean = torch.nn.Parameter(torch.zeros(self.input_dim), requires_grad=False).to(**self.tpdv)
        self.running_mean_sq = torch.nn.Parameter(torch.zeros(self.input_dim), requires_grad=False).to(**self.tpdv)
        self.debiasing_term = torch.nn.Parameter(torch.tensor(0.0), requires_grad=False).to(**self.tpdv)

    def _running_mean_var(self):
        # debiased running mean and variance
        debias = self.debiasing_term.clamp(min=self.epsilon)
        mean = self.running_mean / debias
        mean_sq = self.running_mean_sq / debias
        var = (mean_sq - mean * mean).clamp(min=1e-2)
        return mean, var

    def forward(self, input_tensor, train=True):
        # normalize; update running stats if train=True
        x = input_tensor.to(**self.tpdv)
        if train:
            detached = x.detach()
            batch_mean = detached.mean(dim=0)
            batch_sq_mean = (detached * detached).mean(dim=0)
            self.running_mean.mul_(self.beta).add_(batch_mean * (1.0 - self.beta))
            self.running_mean_sq.mul_(self.beta).add_(batch_sq_mean * (1.0 - self.beta))
            self.debiasing_term.mul_(self.beta).add_(1.0 * (1.0 - self.beta))
        mean, var = self._running_mean_var()
        return (x - mean) / torch.sqrt(var)

    def denormalize_tensor(self, input_tensor):
        # map normalized values to the original scale
        x = input_tensor.to(**self.tpdv)
        mean, var = self._running_mean_var()
        return x * torch.sqrt(var) + mean
