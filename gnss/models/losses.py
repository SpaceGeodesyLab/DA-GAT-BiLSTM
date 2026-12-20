import torch
from torch import nn

from gnss.config import H


class DirectionLoss(nn.Module):
    def __init__(self, cfg, huber=(1.0, 1.0, 1.0), eta=(1.0, 1.0, 1.0)):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("huber", torch.tensor(huber, dtype=torch.float32))
        self.register_buffer("eta", torch.tensor(eta, dtype=torch.float32))
        self.register_buffer("history", torch.ones(3))
        self.register_buffer("seen", torch.zeros(3, dtype=torch.bool))
        self.scores = nn.Parameter(torch.zeros(3), requires_grad=cfg.loss == "direction")

    def weights(self):
        return self.scores.softmax(0) / (self.history + 1e-6) * self.eta

    @torch.no_grad()
    def update(self, absolute, count):
        mae = absolute / count.clamp_min(1)
        next_mae = torch.where(self.seen, self.history.lerp(mae, 0.1), mae)
        self.history.copy_(torch.where(count > 0, next_mae, self.history))
        self.seen.logical_or_(count > 0)

    @staticmethod
    def denominators(target, active):
        valid = torch.isfinite(target) & active.unsqueeze(2)
        adjacent = valid[:, :, 1:] & valid[:, :, :-1]
        pairs = active.sum(-1)
        return (valid.sum((0, 1, 2)), adjacent.sum(), active.sum(), (pairs * (pairs - 1) // 2).sum())

    def forward(self, pred, target, active, totals=None):
        valid = torch.isfinite(target) & active.unsqueeze(2)
        err = (pred - target.nan_to_num()).masked_fill(~valid, 0.0)
        count = valid.sum((0, 1, 2))
        absolute = err.abs().sum((0, 1, 2))
        samples, adjacent_n, active_n, pair_n = (
            totals if totals is not None else self.denominators(target, active)
        )
        if self.cfg.loss == "mse":
            return err.square().sum() / samples.sum().clamp_min(1), absolute.detach(), count
        huber = torch.where(
            err.abs() <= self.huber, 0.5 * err.square(), self.huber * (err.abs() - 0.5 * self.huber)
        )
        main = (self.weights() * huber.sum((0, 1, 2)) / samples.clamp_min(1)).sum()

        def masked_mean(x, mask, n):
            return x.masked_fill(~mask, 0.0).sum() / n.clamp_min(1)

        adjacent = valid[:, :, 1:] & valid[:, :, :-1]
        vel = masked_mean(err.diff(dim=2).square(), adjacent, adjacent_n)
        changes = pred.diff(dim=2)
        drift = masked_mean(changes.abs(), active.unsqueeze(2), active_n * (H - 1))
        smooth = masked_mean(changes.diff(dim=2).square(), active.unsqueeze(2), active_n * (H - 2))
        centered = pred - pred.mean(dim=2, keepdim=True)
        cov = centered.transpose(-1, -2) @ centered / (pred.size(2) - 1)
        pairs = [(0, 1), (0, 2), (1, 2)]
        penalty = torch.stack([cov[..., i, j].abs() for i, j in pairs], -1)
        mask = torch.stack([active[..., i] & active[..., j] for i, j in pairs], -1)
        cross = masked_mean(penalty, mask, pair_n)
        c = self.cfg
        loss = main + c.alpha * vel + c.beta * drift + c.gamma * cross + c.delta * smooth
        return loss, absolute.detach(), count
