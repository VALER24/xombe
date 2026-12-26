#!/usr/bin/env python3
"""voice_data.py OUT.npz COUNT SEED ENCODER...: training data for the decoder's voice model

encodes COUNT clips of 8 s with the ENCODERs in turn (command lines of xombe-enc, quoted), half of them for D-STAR,
and records what the decoder decodes next to the clean speech. DUMP_DEC names an xombe-dec that was built with
-DCMAKE_C_FLAGS=-DXOMBE_VOICE_DUMP"""
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import Corpus, fm_noise, microphone, write_raw
from voice import SET, pitch_track

N = 64000
_corpora = {}


def corpus(name):
    if name not in _corpora:
        _corpora[name] = Corpus(name)
    return _corpora[name]


def one(job):
    seed, encoder, dstar = job
    rng = np.random.default_rng(seed)
    parts, n = [], 0
    while n < N:
        u = microphone(corpus('clean').pick(rng), rng)
        parts += [u, np.zeros(rng.integers(0, 4000), np.float32)]
        n += len(u) + len(parts[-1])
    s = np.concatenate(parts)[:N]
    g = 10 ** (rng.uniform(-34, -18) / 20)
    s = np.clip(s * g / (np.sqrt((s ** 2).mean()) * 1.3), -1, 1)
    y = s + rng.standard_normal(N) * 3e-5
    r = rng.random()
    if r < .6:
        level = g * 10 ** (-rng.uniform(8, 30) / 20)
        u = fm_noise(N, rng) if r < .3 else np.tile(corpus('noise').pick(rng), 8)[:N]
        y[:len(u)] += u / (u.std() + 1e-5) * level
    with tempfile.TemporaryDirectory() as t:
        p = lambda name: os.path.join(t, name)
        write_raw(p('in'), y)
        ds = ['--dstar'] if dstar else []
        subprocess.run(encoder.split() + ds + [p('in'), p('bits')], check=True, stderr=subprocess.DEVNULL)
        subprocess.run([os.environ['DUMP_DEC']] + ds + [p('bits'), p('out')], check=True, stderr=subprocess.DEVNULL,
                       env=dict(os.environ, XOMBE_VOICE_DUMP=p('sets')))
        F = np.fromfile(p('sets'), '<f4').reshape(-1, SET)
    return F, pitch_track(F), np.round(s * 32767).astype(np.int16)[:len(F) * 80]


if __name__ == '__main__':
    out, count, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    enc = sys.argv[4:]
    jobs = [(seed * 100000 + i, enc[i // 2 % len(enc)], i % 2) for i in range(count)]
    with ProcessPoolExecutor() as ex:
        r = list(ex.map(one, jobs, chunksize=8))
    np.savez(out, F=np.stack([x[0] for x in r]), K=np.stack([x[1] for x in r]), s=np.stack([x[2] for x in r]))
