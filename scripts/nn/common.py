"""paths, corpora, and signals shared by the scripts here

XOMBE_NN_WORK   work directory for data sets, models, and results (default ./nn-work)
MS_SNSD         checkout of https://github.com/microsoft/MS-SNSD (default $XOMBE_NN_WORK/MS-SNSD)
"""
import glob
import os
import re
import zlib

import numpy as np
from scipy.signal import lfilter

FS = 8000
WORK = os.environ.get('XOMBE_NN_WORK', 'nn-work')
SNSD = os.environ.get('MS_SNSD', os.path.join(WORK, 'MS-SNSD'))


def work(*p):
    path = os.path.join(WORK, *p)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def read_wav(path):
    import soundfile as sf
    from scipy.signal import resample_poly
    x, fs = sf.read(path)
    return resample_poly(x if x.ndim == 1 else x[:, 0], FS, fs)


def write_raw(path, x):
    """x in +-1 units"""
    np.clip(np.round(x * 32768), -32768, 32767).astype('<i2').tofile(path)


def read_raw(path):
    return np.fromfile(path, '<i2').astype(float)


def speaker(path):
    b = os.path.basename(path)
    m = re.match(r'(p\d+|.*?[MF]\d+)', b)
    return m.group(1).split('_')[-1] if m else b


def dev_speech(path):
    """speakers kept out of training, for development scores"""
    return zlib.crc32(speaker(path).encode()) % 12 == 3


def dev_noise(path):
    return zlib.crc32(os.path.basename(path).encode()) % 6 == 1


def wavs(folder):
    p = sorted(glob.glob(os.path.join(SNSD, folder, '*.wav')))
    if not p:
        raise SystemExit('no wav files in %s, set MS_SNSD' % os.path.join(SNSD, folder))
    return p


def fm_noise(n, rng):
    """noise of a weak FM signal after the discriminator: rises with frequency, partly flattened by de-emphasis,
    with threshold clicks"""
    t = lfilter([1], [1, -0.55], np.diff(rng.standard_normal(n + 1)))
    c = np.zeros(n)
    k = rng.integers(0, n, max(1, n // 4000))
    c[k] = rng.choice([-1, 1], len(k)) * rng.uniform(4, 9, len(k))
    return t / t.std() + lfilter([1], [1, -0.8], c)


class Corpus:
    """clips of clean.npz or noise.npz (prepare.py) as float arrays"""

    def __init__(self, name):
        z = np.load(work(name + '.npz'))
        self.x = z['x']
        self.start = np.concatenate([[0], np.cumsum(z['l'])])

    def pick(self, rng):
        i = rng.integers(len(self.start) - 1)
        return self.x[self.start[i]:self.start[i + 1]].astype(np.float32) / 32768
