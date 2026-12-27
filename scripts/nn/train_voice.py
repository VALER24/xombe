#!/usr/bin/env python3
"""train_voice.py MODEL.pt MINUTES DATA.npz...: trains the decoder's voice model on the output of voice_data.py,
resuming MODEL.pt if it exists. MODEL.pt keeps the best validation score, the latest weights go to MODEL.pt.last

LR (default 2e-3) is the peak learning rate, PQ (default 0.3) the weight of the PESQ loss, COLOUR
(default 0.5) that of the long-term spectrum"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as fn

from pesq_loss import pesq
from voice import HALF, Net, features, synth, voicing

VALIDATION, SEGMENT, WARMUP = 32, 150, 1600
DECODER_DELAY = 40


def spectral_loss(s, y):
    """compressed and log magnitudes at three resolutions, and band energies smoothed over time and frequency that
    ignore phase and the fine structure of noise"""
    level = torch.sqrt((s ** 2).mean(-1, keepdim=True)) + 1
    s, y, total = s / level, y / level, 0
    for n in (128, 256, 512):
        w = torch.hann_window(n)
        a, b = (torch.stft(x, n, n // 4, window=w, return_complex=True, center=False).abs() / n ** .5 for x in (s, y))
        p, q = a.clamp(min=1e-3), b.clamp(min=1e-3)
        total = total + ((p ** .3 - q ** .3) ** 2).mean() * 8
        total = total + (torch.log(p + .02) - torch.log(q + .02)).abs().mean() * .6
        k = (max(1, n // 32), 3 if n < 512 else 1)
        p, q = (fn.avg_pool2d((x ** 2)[:, None], k, 1) for x in (a, b))
        total = total + (torch.log(p + 4e-4) - torch.log(q + 4e-4)).abs().mean() * .4
    return total / 3


def colour_loss(s, y):
    """difference of the long-term spectra. PESQ forgives a constant equalization, listeners do not"""
    a, b = (torch.stft(x, 256, 64, window=torch.hann_window(256), return_complex=True, center=False).abs()[:, 4:116]
            for x in (s, y))
    a, b = (fn.avg_pool1d((x ** 2).mean(-1)[:, None], 8, 4) for x in (a, b))
    return (torch.log(a + 1) - torch.log(b + 1)).abs().mean()


def main():
    out, minutes, data = sys.argv[1], float(sys.argv[2]), [np.load(p) for p in sys.argv[3:]]
    rate, pq = float(os.environ.get('LR', '2e-3')), float(os.environ.get('PQ', '.3'))
    colour = float(os.environ.get('COLOUR', '.5'))
    F, K, s = (np.concatenate([d[k] for d in data]) for k in ('F', 'K', 's'))
    f = torch.tensor(np.stack([features(x) for x in F]))
    F, K, s = torch.tensor(F), torch.tensor(K), torch.tensor(s)
    torch.set_flush_denormal(True)
    net = Net()
    if os.path.exists(out):
        net.load_state_dict(torch.load(out))
    opt = torch.optim.AdamW(net.parameters(), rate, weight_decay=1e-2, betas=(.8, .99))

    def loss(i, t, T):
        x = fn.pad(s[i, t * HALF:(t + T) * HALF].float()[:, :-DECODER_DELAY], (DECODER_DELAY, 0))
        a = F[i, t:t + T]
        gh, gn, v = net(f[i, t:t + T], voicing(a))
        y = synth(a, K[i, t:t + T], gh, gn, v, torch.rand(len(a), T * HALF) - .5)
        x, y = x[:, WARMUP:], y[:, WARMUP:]
        e = spectral_loss(x, y) + colour * colour_loss(x, y)
        return e + pq * (4.5 - pesq(x, y)).mean() + .002 * (gh ** 2 + gn ** 2).mean()

    def validate():
        with torch.no_grad():
            torch.manual_seed(1)
            return sum(loss(slice(j, j + 1), 0, F.shape[1] - 20).item() for j in range(VALIDATION)) / VALIDATION

    best = validate()
    print('start: %.4f' % best, flush=True)
    t0, it, av = time.time(), 0, 0
    while (done := (time.time() - t0) / 60 / minutes) < 1:
        for g in opt.param_groups:
            g['lr'] = rate * min(1, (it + 1) / 50) * (.5 + .5 * np.cos(np.pi * done)) + 1e-6
        torch.manual_seed(int(time.time()) + it)
        i = torch.randint(VALIDATION, len(F), (12,))
        e = loss(i, int(torch.randint(0, F.shape[1] - SEGMENT, (1,))), SEGMENT)
        opt.zero_grad()
        e.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        av = .97 * av + .03 * e.item() if it else e.item()
        it += 1
        if it % 200 == 0:
            v = validate()
            print(it, '%.1f min %.4f val %.4f' % ((time.time() - t0) / 60, av, v), flush=True)
            torch.save(net.state_dict(), out + '.last')
            if v < best:
                best = v
                torch.save(net.state_dict(), out)


if __name__ == '__main__':
    main()
