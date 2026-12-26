"""paths, corpora, and signals shared by the scripts here

XOMBE_NN_WORK   work directory for data sets, models, and results (default ./nn-work)
MS_SNSD         checkout of https://github.com/microsoft/MS-SNSD (default $XOMBE_NN_WORK/MS-SNSD)
FLEURS          directory with languages of Google's FLEURS, as unpacked (default $XOMBE_NN_WORK/fleurs)
"""
import glob
import os
import re
import zlib

import numpy as np
from scipy.signal import butter, lfilter

FS = 8000
WORK = os.environ.get('XOMBE_NN_WORK', 'nn-work')
SNSD = os.environ.get('MS_SNSD', os.path.join(WORK, 'MS-SNSD'))

FLEURS = os.environ.get('FLEURS', os.path.join(WORK, 'fleurs'))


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


def fleurs(split):
    """split train: every language but en_us, pt_br, and sw_ke, whatever the split, and en_us train. dev: en_us dev.
    test: en_us test, pt_br, and sw_ke"""
    out = []
    for p in sorted(glob.glob(os.path.join(FLEURS, '**', 'audio', '*', '*.wav'), recursive=True)):
        part, lang = p.split(os.sep)[-2], p.split(os.sep)[-4]
        s = part if lang == 'en_us' else 'test' if lang in ('pt_br', 'sw_ke') else 'train'
        if s == split:
            out.append(p)
    if not out:
        raise SystemExit('no FLEURS recordings in %s, set FLEURS' % FLEURS)
    return out


def quiet_room(x):
    """clean enough to be a training target: 40 dB between its loud and its quietest frames, not clipped"""
    e = np.sort((x[:len(x) // 160 * 160].reshape(-1, 160) ** 2).mean(1))
    return len(e) > 50 and e[-len(e) // 10] > 1e4 * e[len(e) // 20] and abs(x).max() < .99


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


def microphone(x, rng):
    """the tone of a random microphone and audio path, from the recording's own to a radio's bright and narrow one"""
    level = np.sqrt((x ** 2).mean())
    if rng.random() < .6:
        x = lfilter([1, -rng.uniform(.2, .95)], [1, -rng.uniform(0, .4)], x)
    if rng.random() < .3:
        x = lfilter(*butter(int(rng.integers(1, 4)), rng.uniform(80, 350), 'high', fs=FS), x)
    if rng.random() < .2:
        x = lfilter(*butter(int(rng.integers(1, 5)), rng.uniform(2700, 3800), 'low', fs=FS), x)
    a, b = rng.uniform(-.4, .4, 2), rng.uniform(-.4, .4, 2)
    x = lfilter([1, b[0], b[1]], [1, a[0], a[1]], x)
    return x * level / (np.sqrt((x ** 2).mean()) + 1e-9)


class Corpus:
    """clips of the speech or noise that prepare.py packed, as float arrays"""

    def __init__(self, name):
        self.x = np.load(work(name + '.npy'), mmap_mode='r')
        self.start = np.concatenate([[0], np.cumsum(np.load(work(name + '_lengths.npy')))])

    def pick(self, rng):
        i = rng.integers(len(self.start) - 1)
        return self.x[self.start[i]:self.start[i + 1]].astype(np.float32) / 32768
