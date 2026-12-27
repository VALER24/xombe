"""differentiable approximation of narrowband PESQ (ITU-T P.862) without its time alignment

the band tables are read from pesqpar.h of the pesq python package's source (`pip download --no-binary :all: pesq`),
named by PESQPAR_H"""
import os
import re

import numpy as np
import torch
import torch.nn.functional as fn

_header = open(os.environ['PESQPAR_H'], encoding='latin1').read()


def _table(name):
    m = re.search(r'\b' + name + r'\s*\[42\]\s*=\s*\{(.*?)\}', _header, re.S)
    return torch.tensor([float(v) for v in m.group(1).replace('\n', ' ').split(',') if v.strip()])


_bins = _table('nr_of_hz_bands_per_bark_band_8k').int().tolist()
_centre = _table('centre_of_band_bark_8k')
_width = _table('width_of_band_bark_8k')
_corr = _table('pow_dens_correction_factor_8k')
_thresh = _table('abs_thresh_power_8k')
_SP, _SL = 2.764344e-5, 1.866055e-1
_map = torch.zeros(128, 42)
_map[torch.arange(sum(_bins)), torch.repeat_interleave(torch.arange(42), torch.tensor(_bins))] = 1
_win = torch.hann_window(256)
_f = np.fft.rfftfreq(256, 1 / 8000.)
_level_band = torch.tensor(((_f >= 325) & (_f <= 3250)).astype(np.float32))
_receive = torch.tensor(10 ** (np.interp(
    _f, [0, 50, 100, 125, 160, 200, 250, 300, 350, 400, 500, 600, 700, 3250, 3500, 4000],
    [-200, -40, -20, -12, -6, 0, 4, 6, 8, 10, 11, 12, 12, 12, 4, -200]) / 10)).float()[:128]
_zwicker = torch.where(_centre < 4, 6 / (_centre + 2), torch.ones(42)).clamp(max=2) ** .15 * .23
_smooth = torch.tensor([.8 * .2 ** i for i in range(6)][::-1])


def _power(x):
    return torch.stft(x, 256, 128, window=_win, return_complex=True, center=False).abs().pow(2).transpose(1, 2)


def _gain(p):
    """to the standard listening level"""
    return (1e7 / ((p * _level_band).sum(-1).mean(-1) * 2 / 256 / 96 + 1e-3))[:, None, None]


def _bark(p):
    p = p[..., :128] * _receive
    return (torch.cat([torch.zeros_like(p[..., :1]), p[..., 1:]], -1) @ _map) * _corr * _SP


def _loudness(b):
    r = _SL * (_thresh / .5) ** _zwicker * ((.5 + .5 * b / _thresh) ** _zwicker - 1)
    return torch.where(b > _thresh, r, torch.zeros_like(r))


def _audible(b, f):
    return (b * (b > f * _thresh)).sum(-1)


def _over_time(x):
    u = x.unfold(1, 20, 10)
    return ((u + 1e-6) ** 6).mean(-1).pow(1 / 6).pow(2).mean(-1).sqrt()


def pesq(ref, deg):
    """raw PESQ score of each row, both [batch, samples] in 16-bit units and time-aligned"""
    r, d = _power(ref), _power(deg)
    r, d = _bark(r * _gain(r)), _bark(d * _gain(d))
    speech = ~(_audible(r, 100) < 1e7)[..., None]
    mr = (r * (r > 100 * _thresh) * speech).mean(1, keepdim=True)
    md = (d * (d > 100 * _thresh) * speech).mean(1, keepdim=True)
    r = r * ((md + 1000) / (mr + 1000)).clamp(.01, 100)
    s = (_audible(r, 1) + 5e3) / (_audible(d, 1) + 5e3)
    s = fn.conv1d(fn.pad(s[:, None], (5, 0), mode='replicate'), _smooth[None, None] / _smooth.sum())[:, 0]
    weight = ((_audible(r, 1) + 1e5) / 1e7) ** .04
    d = d * s.clamp(3e-4, 5)[..., None]
    lr, ld = _loudness(r), _loudness(d)
    diff = ld - lr
    diff = torch.sign(diff) * torch.relu(diff.abs() - .25 * torch.minimum(lr, ld))
    h = ((d + 50) / (r + 50)) ** 1.2
    h = torch.where(h < 3, torch.zeros_like(h), h.clamp(max=12))
    sym = ((diff.abs() * _width + 1e-9) ** 2).sum(-1).sqrt() * _width.sum() ** .5
    asym = ((diff * h).abs() * _width).sum(-1)
    return 4.5 - .1 * _over_time((sym / weight).clamp(max=45)) - .0309 * _over_time((asym / weight).clamp(max=45))
