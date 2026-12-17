"""GemNet: the neural network inside GemReader.

A small 1D convolutional network (TCN-style dilated residual blocks, ~250k
parameters) that reads one Uncut Gem measurement and returns:
  * field strength |B| in mT and its own error bar (Gaussian NLL training)
  * a cleaned-up ODMR spectrum (interference and noise removed)
  * the probability that a quantum signal is present at all
  * a per-frequency map of where leftover interference sits
  * a feature vector, used by the trust check to spot unfamiliar data

Input, 6 channels x 128 frequency points:
  0 LED-on sweep, 1 LED-off sweep, 2 their difference (median removed, in units of 5 mV)
  3 frequency position (so the network knows where 2870 MHz is)
  4 the unit's calibration sweep (LED on - LED off with no magnet), or zeros
  5 1 if a calibration is given, else 0
"""
import numpy as np
import torch
from torch import nn

from .sim import X01

SCALE_MV = 5.0
N_IN = 6


def _norm(a):
    return (a - np.median(a, axis=-1, keepdims=True)) / SCALE_MV


def make_inputs(on, off, cal_diff=None):
    on = np.atleast_2d(np.asarray(on, np.float32)); off = np.atleast_2d(np.asarray(off, np.float32))
    n = on.shape[0]
    pos = np.broadcast_to(X01.astype(np.float32), on.shape)
    if cal_diff is None:
        cal = np.zeros_like(on); flag = np.zeros_like(on)
    else:
        cal_diff = np.broadcast_to(np.atleast_2d(np.asarray(cal_diff, np.float32)), on.shape)
        cal = _norm(cal_diff); flag = np.ones_like(on)
    x = np.stack([_norm(on), _norm(off), _norm(on - off), pos, cal, flag], axis=1)
    return x.astype(np.float32).reshape(n, N_IN, -1)


class Block(nn.Module):
    def __init__(self, c, dilation, k=5, p_drop=0.05):
        super().__init__()
        pad = dilation * (k - 1) // 2
        self.net = nn.Sequential(
            nn.Conv1d(c, c, k, padding=pad, dilation=dilation), nn.GroupNorm(8, c), nn.GELU(),
            nn.Dropout(p_drop),
            nn.Conv1d(c, c, k, padding=pad, dilation=dilation), nn.GroupNorm(8, c))
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.net(x))


class GemNet(nn.Module):
    def __init__(self, c=48, dilations=(1, 2, 4, 8, 16, 1, 2, 4, 8, 16)):
        super().__init__()
        self.config = dict(c=c, dilations=list(dilations))
        self.stem = nn.Sequential(nn.Conv1d(N_IN, c, 7, padding=3), nn.GELU())
        self.blocks = nn.Sequential(*[Block(c, d) for d in dilations])
        self.point_head = nn.Conv1d(c, 2, 1)          # cleaned spectrum, interference logit
        self.attn = nn.Conv1d(c, 1, 1)
        self.head = nn.Sequential(nn.Linear(2 * c, 128), nn.GELU(), nn.Linear(128, 3))

    def forward(self, x):
        h = self.blocks(self.stem(x))
        p = self.point_head(h)
        spec = torch.sigmoid(p[:, 0])
        mask_logit = p[:, 1]
        w = torch.softmax(self.attn(h), dim=-1)
        feat = torch.cat([(h * w).sum(-1), h.amax(-1)], dim=1)
        out = self.head(feat)
        return dict(mu=out[:, 0], log_sigma=out[:, 1].clamp(-6, 3), signal_logit=out[:, 2],
                    spec=spec, mask_logit=mask_logit, feat=feat)


def run(model, x, batch=1024):
    """Run the network on prepared inputs; returns numpy arrays."""
    model.eval()
    x = torch.as_tensor(x)
    outs = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            outs.append(model(x[i:i + batch]))
    r = {k: torch.cat([o[k] for o in outs]).numpy() for k in outs[0]}
    return dict(field_mT=r["mu"], sigma_mT=np.exp(r["log_sigma"]),
                signal_prob=1 / (1 + np.exp(-r["signal_logit"])), clean_spectrum=r["spec"],
                interference_prob=1 / (1 + np.exp(-r["mask_logit"])), features=r["feat"])


def save(model, path, ood=None, meta=None):
    torch.save(dict(state_dict=model.state_dict(), config=model.config, ood=ood or {},
                    meta=meta or {}), path)


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = GemNet(**ck["config"])
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck.get("ood", {}), ck.get("meta", {})
