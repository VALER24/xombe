#!/usr/bin/env python3
"""prepare.py: packs the training speech and noise of MS-SNSD into clean.npz and noise.npz at 8 kHz, without the
development speakers and noises"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import dev_noise, dev_speech, read_wav, wavs, work


def load(path):
    return np.clip(read_wav(path) * 32767, -32768, 32767).astype(np.int16)


if __name__ == '__main__':
    for name, folder, dev in (('clean', 'clean_train', dev_speech), ('noise', 'noise_train', dev_noise)):
        with ProcessPoolExecutor() as ex:
            xs = [x for x in ex.map(load, [p for p in wavs(folder) if not dev(p)], chunksize=32) if len(x) > 8000]
        np.savez(work(name + '.npz'), x=np.concatenate(xs), l=np.array([len(x) for x in xs]))
        print(name, len(xs), 'clips, %.0f minutes' % (sum(map(len, xs)) / 8000 / 60))
