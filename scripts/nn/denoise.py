#!/usr/bin/env python3
"""denoise.py MODEL.pt MINUTES: trains the encoder's noise suppressor (src/nn/denoise.c), resuming MODEL.pt if it
exists. speech is mixed with recorded noise, FM discriminator noise, coloured noise, CTCSS tones, and mains hum as
it goes, so there is no data set to overfit

LR (default 2e-3) is the peak learning rate, SIZE (default 128) the width of the network"""
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import fftconvolve, lfilter

from common import FS, Corpus, fm_noise, microphone

HOP, WIN, BINS = 80, 320, 161
_wa = np.concatenate([np.sin(np.pi / 2 * (np.arange(240) + .5) / 240),
                      np.sin(np.pi / 2 * (np.arange(80)[::-1] + .5) / 80)])
_ws = np.zeros(WIN)
_ws[160:] = np.sin(np.pi * (np.arange(160) + .5) / 160) ** 2 / _wa[160:]
ANALYSIS, SYNTHESIS = torch.tensor(_wa).float(), torch.tensor(_ws).float()


def stft(x):
    """frame t covers the samples up to (t + 1) * HOP"""
    return torch.fft.rfft(nn.functional.pad(x, (WIN - HOP, 0)).unfold(-1, WIN, HOP) * ANALYSIS)


def istft(X):
    f = torch.fft.irfft(X, WIN) * SYNTHESIS
    y = nn.functional.fold(f.transpose(1, 2), (1, (f.shape[1] - 1) * HOP + WIN), (1, WIN), stride=(1, HOP))
    return y[:, 0, 0, WIN - HOP:]


class Net(nn.Module):
    """gain of each bin, for the frame before the newest one"""

    def __init__(self, h=128):
        super().__init__()
        self.i = nn.Linear(BINS, h)
        self.g1 = nn.GRU(h, h, batch_first=True)
        self.g2 = nn.GRU(h, h, batch_first=True)
        self.o = nn.Linear(h, BINS)
        nn.init.constant_(self.o.bias, 1.)

    def forward(self, X):
        a = torch.tanh(self.i((torch.log10(X.real ** 2 + X.imag ** 2 + 1e-9) + 3) / 2.5))
        b, _ = self.g1(a)
        c, _ = self.g2(b)
        return torch.sigmoid(self.o(b + c))


def load(path):
    p = torch.load(path)
    net = Net(p['i.weight'].shape[0])
    net.load_state_dict(p)
    return net


def enhance(net, x, floor=0.):
    """x in +-1 units, no delay"""
    n = len(x)
    with torch.no_grad():
        t = torch.tensor(np.concatenate([x, np.zeros(400)])).float()[None]
        X = stft(t[:, :t.shape[1] // HOP * HOP])
        M = net(X)
        M = torch.cat([M[:, 1:], M[:, -1:]], 1)
        return istft(X * torch.clamp(M, min=floor))[0].numpy()[:n]


def tilt(x, s, rng):
    """random mild equaliser"""
    a, b = rng.uniform(-s, s, 2), rng.uniform(-s, s, 2)
    return lfilter([1, b[0], b[1]], [1, a[0], a[1]], x)


def room(x, rng):
    """a small room's echoes, part of the speech that is to be kept"""
    n = int(rng.uniform(.03, .25) * FS)
    h = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
    h *= rng.uniform(.05, .5) / np.sqrt((h ** 2).sum())
    h[0] = 1
    return fftconvolve(x, h)[:len(x)]


def speech_track(speech, n, rng):
    """utterances of different talkers, microphones, rooms, and levels"""
    s = np.zeros(n)
    p = rng.integers(0, 6000)
    while p < n:
        u = speech.pick(rng)[:rng.integers(8000, 64000)]
        if rng.random() < .5: # pitch and speed
            u = np.interp(np.arange(0, len(u) - 1, rng.uniform(.8, 1.25)), np.arange(len(u)), u)
        if rng.random() < .3:
            u = room(u, rng)
        u = microphone(u, rng)
        u *= 10 ** (rng.uniform(-12, 0) / 20) / (np.sqrt((u ** 2).mean()) + 1e-3)
        k = min(len(u), n - p)
        s[p:p + k] = u[:k]
        p += k + rng.integers(0, 12000)
    return s


def example(speech, noise, n, rng):
    """returns (noisy, clean)"""
    s = speech_track(speech, n, rng)
    rms = np.sqrt((s ** 2).mean() / max(.1, (abs(s) > .02 * abs(s).max()).mean())) + 1e-6
    g = 10 ** (rng.uniform(-48, -14) / 20)
    s = s * g / rms
    below = lambda db: g * 10 ** (-db / 20)
    t = np.arange(n) / FS
    y = s.copy()
    r = rng.random()
    if r < .45:
        u = noise.pick(rng)
        if len(u) < n:
            u = np.tile(u, n // len(u) + 1)
        o = rng.integers(0, len(u) - n + 1)
        u = tilt(u[o:o + n], .4, rng)
        y += u / (u.std() + 1e-6) * below(rng.uniform(-2, 28))
    if .4 < r < .8:
        y += fm_noise(n, rng) * below(rng.uniform(0, 30))
    if .75 < r < .9:
        u = lfilter([1], [1, -rng.uniform(-.3, .98)], rng.standard_normal(n))
        y += u / u.std() * below(rng.uniform(0, 30))
    if rng.random() < .35: # CTCSS
        y += 1.41 * np.sin(2 * np.pi * rng.uniform(60, 260) * t + rng.uniform(0, 6)) * below(rng.uniform(2, 25))
    if rng.random() < .15: # mains hum
        f = rng.choice([50, 60])
        for h in range(1, 8):
            y += 1.41 * np.sin(2 * np.pi * f * h * t + rng.uniform(0, 6)) * below(rng.uniform(8, 35))
    y += rng.standard_normal(n) * 3e-5
    if rng.random() < .1:
        m = .8 * abs(y).max()
        y = np.clip(y, -m, m)
    m = max(1., abs(y).max())
    return y / m, s / m


def generate(seed, batch, n, q):
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    speech, noise = Corpus('clean'), Corpus('noise')
    while True:
        e = [example(speech, noise, n, rng) for _ in range(batch)]
        q.put(tuple(np.stack(x).astype(np.float32) for x in zip(*e)))


def bands():
    e = [0, 1]
    while e[-1] < BINS:
        e.append(min(BINS, int(round(e[-1] + max(1., e[-1] * .09)))))
    F = torch.zeros(BINS, len(e) - 1)
    for i in range(len(e) - 1):
        F[e[i]:e[i + 1], i] = 1
    return F


def spectral_loss(S, E, B):
    """compressed magnitudes and log band energies, lost speech weighs more than leftover noise"""
    ps, pe = S.real ** 2 + S.imag ** 2 + 1e-10, E.real ** 2 + E.imag ** 2 + 1e-10
    top = ps.sum(-1).amax(1)[:, None, None]
    d = (ps / top) ** .15 - (pe / top) ** .15
    b = torch.log10(ps @ B / top + 10 ** -4.5) - torch.log10(pe @ B / top + 10 ** -4.5)
    return (d ** 2 * (1 + 3 * (d > 0))).mean() * 30 + (b.abs() * (1 + 1.5 * (b > 0))).mean()


def main():
    from pesq_loss import pesq
    out, minutes = sys.argv[1], float(sys.argv[2])
    rate = float(os.environ.get('LR', '2e-3'))
    torch.set_flush_denormal(True)
    q = mp.Queue(8)
    for i in range(2):
        mp.Process(target=generate, args=(int(time.time()) + i, 15, 8 * FS, q), daemon=True).start()
    torch.set_num_threads(max(1, os.cpu_count() - 1))
    net = load(out) if os.path.exists(out) else Net(int(os.environ.get('SIZE', '128')))
    opt = torch.optim.AdamW(net.parameters(), rate, weight_decay=1e-3)
    B, t0, it, av = bands(), time.time(), 0, 0
    while (done := (time.time() - t0) / 60 / minutes) < 1:
        for g in opt.param_groups:
            g['lr'] = rate * min(1, (it + 1) / 200) * (.5 + .5 * np.cos(np.pi * done)) + 1e-5
        x, s = (torch.tensor(v) for v in q.get())
        X, S = stft(x), stft(s)
        E = X[:, :-1] * net(X)[:, 1:]
        y = istft(E)[:, 1600:-240]
        loss = spectral_loss(S[:, 20:-1], E[:, 20:], B)
        loss = loss + .12 * (4.5 - pesq(s[:, 1600:1600 + y.shape[1]] * 32768, y * 32768)).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        av = .98 * av + .02 * loss.item() if it else loss.item()
        it += 1
        if it % 100 == 0:
            print(it, '%.1f min %.4f' % ((time.time() - t0) / 60, av), flush=True)
            torch.save(net.state_dict(), out)
    torch.save(net.state_dict(), out)


if __name__ == '__main__':
    main()
