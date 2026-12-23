"""Official LTSF-Linear baselines and the predeclared multiscale variants.

No forecasting targets, timestamps or dataset-level test statistics enter a gate.
"""
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import random
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
IDS = ['B1', 'B2', 'B3', 'B4', 'B5', 'M0', 'M1', 'M2']
NAMES = {'B0': 'Last', 'B1': 'Linear', 'B2': 'NLinear',
         'B3': 'DLinear-25', 'B4': 'DLinear-13', 'B5': 'DLinear-49',
         'M0': 'EqualMS', 'M1': 'ChannelStaticMS', 'M2': 'AdaptiveMSDLinear'}

def official(name):
    spec = importlib.util.spec_from_file_location('official_' + name,
                        ROOT / 'vendor' / 'LTSF-Linear' / 'models' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

DLINEAR = official('DLinear')
LINEAR = official('Linear')
NLINEAR = official('NLinear')

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def roughness(x):
    """Unclipped per-channel q, shape [B,C]; population moments."""
    return x.diff(dim=1).var(dim=1, correction=0) / (x.var(dim=1, correction=0) + 1e-6)

def history_features(x):
    var = x.var(dim=1, correction=0)
    q = roughness(x)
    u = torch.linspace(0, 1, x.shape[1], device=x.device, dtype=x.dtype)
    u = u - u.mean()
    beta = ((x - x.mean(dim=1, keepdim=True)) * u[None, :, None]).sum(dim=1) / u.square().sum()
    f2 = (beta.abs() / (var + 1e-6).sqrt()).clamp(max=10)
    a, b = x[:, :-1], x[:, 1:]
    va, vb = a.var(dim=1, correction=0), b.var(dim=1, correction=0)
    cov = ((a-a.mean(dim=1, keepdim=True)) * (b-b.mean(dim=1, keepdim=True))).mean(dim=1)
    corr = (cov / ((va*vb).sqrt() + 1e-6)).clamp(-1, 1)
    corr = torch.where((va < 1e-8) | (vb < 1e-8), torch.zeros_like(corr), corr)
    phi = torch.stack((q.clamp(max=10).log1p(), f2, corr), dim=-1)
    constant = (x.amax(dim=1) == x.amin(dim=1))
    return torch.where(constant[:, :, None], torch.zeros_like(phi), phi)

class Multiscale(nn.Module):
    def __init__(self, length, horizon, mode, channels=7):
        super().__init__()
        self.mode = mode
        self.Linear_Seasonal = nn.Linear(length, horizon)
        self.Linear_Trend = nn.Linear(length, horizon)
        self.averages = nn.ModuleList([DLINEAR.moving_avg(k, 1) for k in [13, 25, 49]])
        if mode == 'M1':
            self.logits = nn.Parameter(torch.zeros(channels, 3))
        elif mode == 'M2':
            self.gate = nn.Linear(3, 3)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    def weights(self, x):
        if self.mode == 'M0':
            return x.new_full((x.shape[0], x.shape[2], 3), 1/3)
        if self.mode == 'M1':
            return self.logits.softmax(dim=-1)[None].expand(x.shape[0], -1, -1)
        return self.gate(history_features(x)).softmax(dim=-1)

    def decompose(self, x):
        pi = self.weights(x)
        scales = torch.stack([ma(x) for ma in self.averages], dim=-1)
        trend = (scales * pi[:, None]).sum(dim=-1)
        return x - trend, trend, pi

    def forward(self, x):
        remainder, trend, _ = self.decompose(x)
        return (self.Linear_Seasonal(remainder.transpose(1, 2)) +
                self.Linear_Trend(trend.transpose(1, 2))).transpose(1, 2)

class Last(nn.Module):
    def __init__(self, horizon):
        super().__init__()
        self.horizon = horizon

    def forward(self, x):
        return x[:, -1:, :].expand(-1, self.horizon, -1)

def make_model(model_id, horizon, seed, length=336):
    seed_all(seed)
    cfg = SimpleNamespace(seq_len=length, pred_len=horizon, individual=False, enc_in=7)
    if model_id == 'B0':
        return Last(horizon)
    if model_id in ('B1', 'B2'):
        return (LINEAR if model_id == 'B1' else NLINEAR).Model(cfg)
    base = DLINEAR.Model(cfg)
    if model_id in ('B3', 'B4', 'B5'):
        # The official --moving_avg argument does not affect this module.
        base.decompsition = DLINEAR.series_decomp({'B3': 25, 'B4': 13, 'B5': 49}[model_id])
        return base
    model = Multiscale(length, horizon, model_id)
    # Identical two prediction heads across all six decomposition variants.
    model.Linear_Seasonal.load_state_dict(base.Linear_Seasonal.state_dict())
    model.Linear_Trend.load_state_dict(base.Linear_Trend.state_dict())
    return model

def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
