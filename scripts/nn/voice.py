"""the decoder's voice model (src/nn/voice.c) and a differentiable copy of its synthesizer

a set is one of the decoder's half-frames as a record of 130 floats (dump_set in src/dec/decoder.c):
class, f0, L, repeat, 8 band voicings, log2 amplitudes 0..56, phases 0..56, FEC errors, 0, average f0, 0"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as fn

SET = 130
G = 32 # gain grid
HALF = 80
GRID = (np.arange(G) + .5) * 125 / 8000
TAU = 2 * np.pi
GAIN_RANGE = 2.5


def features(F):
    """network input of the sets F [T, SET]"""
    f0, L, amp = F[:, 1:2], F[:, 2], F[:, 12:69]
    row = np.arange(len(F))[:, None]
    pos = np.clip(GRID[None] / f0, 1, L[:, None])
    i = np.minimum(np.floor(pos).astype(int), (L[:, None] - 1).astype(int)).clip(1)
    e = amp[row, i] * (1 - pos + i) + amp[row, np.minimum(i + 1, 55)] * (pos - i) - .5 * np.log2(f0 / .02)
    cls = F[:, :1].astype(int)
    e = np.where(cls == 3, -5, e)
    return np.concatenate([e / 6. - .7, np.log2(f0) + 5.6, F[:, 4:12] - .5, cls == 0, cls == 2, cls == 3, F[:, 3:4],
                           F[:, 126:127] / 4], 1).astype(np.float32)


def pitch_track(F):
    """[T, 6]: phase at the start of each half-frame (periods) and pitch at its start and end, for the harmonics of
    the previous set and for the current set's, as src/nn/voice.c"""
    out = np.zeros((len(F), 6), np.float32)
    ph, fp, pv = 0., .03125, False
    for t in range(len(F)):
        fc, cv, m = F[t, 1], F[t, 0] == 0 and F[t, 4:12].sum() > 0, 1.
        fs = fe = fp if pv else fc
        if pv and cv:
            fe = fc
            if .4 * fc < fp < .6 * fc and fp < .03125:
                fe, m = fc / 2, 2.
            elif .41667 * fp < fc < .625 * fp and fc < .03125:
                fe, m = 2 * fc, .5
        out[t] = ph, fs, fe, ph * m % 1., fs * m, fe * m
        ph = (ph * m + HALF * (fs + fe) * m / 2) % 1.
        fp, pv = fc, cv
    return out


class Net(nn.Module):
    def __init__(self, h=128):
        super().__init__()
        self.i = nn.Linear(G + 14, h)
        self.g1 = nn.GRU(h, h, batch_first=True)
        self.g2 = nn.GRU(h, h, batch_first=True)
        self.o = nn.Linear(h, 2 * G + 16)
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.o.bias)

    def forward(self, f, vb):
        """log2 gains of harmonics and noise, and the harmonic share of 16 bands that starts from the decoded
        voicing vb"""
        a = torch.tanh(self.i(f))
        b, _ = self.g1(a)
        c, _ = self.g2(b)
        o = self.o(b + c)
        return (GAIN_RANGE * torch.tanh(o[..., :G]), GAIN_RANGE * torch.tanh(o[..., G:2 * G]),
                torch.sigmoid(o[..., 2 * G:] * 2 + (vb * 6 - 3)))


def voicing(F):
    return F[..., 4:12].repeat_interleave(2, -1)


def at(g, x):
    x = x.clamp(0, g.shape[-1] - 1 - 1e-3)
    i = x.long()
    f = x - i
    return g.gather(-1, i) * (1 - f) + g.gather(-1, i + 1) * f


def synth(F, K, gh, gn, v, noise):
    """F [B, T, SET], K their pitch tracks, noise [B, T * HALF] uniform in +-0.5: returns audio [B, T * HALF]"""
    B, T, _ = F.shape
    f0, L, l = F[..., 1:2], F[..., 2:3], torch.arange(1, 57).float()
    n = torch.arange(HALF).float()
    fl = l * f0
    M = torch.exp2(F[..., 13:69]) * ((l <= L) & (fl < .5))
    x = fl * 8000 / 125 - .5
    V = at(v, fl * 8000 / 250 - .5)
    harm = M * torch.exp2(at(gh, x)) * torch.sqrt(V + 1e-6)
    aper = M * torch.exp2(at(gn, x)) * torch.sqrt(1 - V + 1e-6)
    psi = F[..., 70:126] - TAU * l * 16 * f0
    last = lambda a: fn.pad(a[:, :-1], (0, 0, 1, 0))

    def phase(k):
        return K[..., k:k + 1] + n * (K[..., k + 1:k + 2] + n * (K[..., k + 2:k + 3] - K[..., k + 1:k + 2]) / 160)

    def bank(A, psi, t):
        a = TAU * t[..., None, :] * l[:, None]
        return ((A * torch.cos(psi))[..., None, :] @ torch.cos(a) -
                (A * torch.sin(psi))[..., None, :] @ torch.sin(a))[..., 0, :]

    r = n / HALF
    y = 2 * (bank(harm, psi, phase(3)) * r + bank(last(harm), last(psi), phase(0)) * (1 - r))
    # noise, shaped in the frequency domain with the power of each harmonic's bins normalized
    w = torch.sqrt(torch.cat([n, HALF - n]) / HALF)
    X = torch.fft.rfft(fn.pad(noise, (HALF, 0)).unfold(-1, 2 * HALF, HALF)[:, :T] * w, 256)
    k = torch.arange(129).float()
    i = torch.floor(k / 256 / f0 + .5)
    on = (i >= 1) & (i <= L) & (k < 121) & (k >= torch.floor(256 * F[..., 128:129]))
    i = i.long().clamp(0, 56)
    p = X.abs() ** 2
    e = torch.zeros(B, T, 57).scatter_add_(-1, i, p)
    c = torch.zeros(B, T, 57).scatter_add_(-1, i, torch.ones_like(p))
    g = 1.65 * torch.sqrt(L * HALF) / torch.sqrt(e / c.clamp(min=1) + 1e-12) * fn.pad(aper, (1, 0))
    u = torch.fft.irfft(X * g.gather(-1, i) * on, 256)[..., :2 * HALF] * w
    y = y + u[..., :HALF] + fn.pad(u[:, :-1, HALF:], (0, 0, 1, 0))
    return y.reshape(B, -1)
