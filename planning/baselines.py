"""Convolutional baselines that predict the same 6-token map as HRM, trained on the same data."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from planning.maps import GOAL, PATH, SIDE, START, VOCAB, WALL


def _one_hot(tokens: torch.Tensor) -> torch.Tensor:
    return F.one_hot(tokens.long(), VOCAB).float().view(-1, SIDE, SIDE, VOCAB).permute(0, 3, 1, 2)


def _to_token_logits(path_logit: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """Per-cell path score -> 6-token logits. Every other cell copies its input token."""
    copy = F.one_hot(tokens.long(), VOCAB).float() * 8.0
    fixed = (tokens == WALL) | (tokens == START) | (tokens == GOAL)
    out = copy - 4.0
    out[..., PATH] = torch.where(fixed, torch.full_like(path_logit, -4.0), 4.0 + path_logit)
    return out


def _block(i: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """Three-level U-Net (the encoder-decoder family used by learned grid planners)."""

    def __init__(self, width: int = 64):
        super().__init__()
        w = [width, 2 * width, 4 * width, 8 * width]
        self.down = nn.ModuleList([_block(VOCAB, w[0]), _block(w[0], w[1]), _block(w[1], w[2]), _block(w[2], w[3])])
        self.up = nn.ModuleList([_block(w[3] + w[2], w[2]), _block(w[2] + w[1], w[1]), _block(w[1] + w[0], w[0])])
        self.head = nn.Conv2d(w[0], 1, 1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = F.pad(_one_hot(tokens), (1, 1, 1, 1))  # 30 -> 32, so three halvings are exact
        skips = []
        for i, block in enumerate(self.down):
            x = block(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        for block, skip in zip(self.up, reversed(skips[:-1])):
            x = block(torch.cat([F.interpolate(x, scale_factor=2.0), skip], 1))
        return _to_token_logits(self.head(x)[:, 0, 1:-1, 1:-1].reshape(tokens.shape), tokens)


class VIN(nn.Module):
    """Value Iteration Network (Tamar et al., 2016) with a dense per-cell read-out.

    Two value maps are iterated with shared weights, one seeded at the goal and one at the start, because a
    cell is on a shortest path only if both distances agree. This read-out replaces the original reactive policy.
    """

    def __init__(self, hidden: int = 128, actions: int = 8, iterations: int = 80):
        super().__init__()
        self.iterations = iterations
        self.reward = nn.Sequential(nn.Conv2d(3, hidden, 3, padding=1), nn.ReLU(), nn.Conv2d(hidden, 1, 1))
        self.q = nn.Conv2d(2, actions, 3, padding=1, bias=False)
        self.head = nn.Sequential(nn.Conv2d(2 * actions + 2 + VOCAB, hidden, 1), nn.ReLU(),
                                  nn.Conv2d(hidden, hidden, 3, padding=1), nn.ReLU(), nn.Conv2d(hidden, 1, 1))

    def _iterate(self, wall: torch.Tensor, seed: torch.Tensor) -> torch.Tensor:
        r = self.reward(torch.cat([wall, seed, 1 - wall], 1))
        v = torch.zeros_like(r)
        for _ in range(self.iterations):
            v = self.q(torch.cat([r, v], 1)).amax(1, keepdim=True)
        return torch.cat([self.q(torch.cat([r, v], 1)), v], 1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = _one_hot(tokens)
        feats = [self._iterate(x[:, WALL:WALL + 1], x[:, t:t + 1]) for t in (GOAL, START)]
        return _to_token_logits(self.head(torch.cat(feats + [x], 1))[:, 0].reshape(tokens.shape), tokens)


BASELINES = {"unet": UNet, "vin": VIN}
