#!/usr/bin/env python3
"""prepare.py: packs the training speech of MS-SNSD and FLEURS and the training noise of MS-SNSD at 8 kHz, without
the development speakers and noises. noises with an intelligible talker are left out: the suppressor would learn to
fade out talkers"""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import dev_noise, dev_speech, fleurs, quiet_room, read_wav, wavs, work

TALKERS = ('NeighborSpeaking', 'AirportAnnouncement')


def pack(x):
    return np.clip(x * 32767, -32768, 32767).astype(np.int16)


def snsd(path):
    return pack(read_wav(path))


def field(path):
    """a FLEURS recording, at a common level, None if it is noisy"""
    x = read_wav(path)[:10 * 8000]
    if not quiet_room(x):
        return None
    return pack(x * min(.1 / np.sqrt((x ** 2).mean()), .95 / abs(x).max()))


def save(name, clips):
    clips = [x for x in clips if x is not None and len(x) > 8000]
    np.save(work(name + '.npy'), np.concatenate(clips))
    np.save(work(name + '_lengths.npy'), np.array([len(x) for x in clips]))
    print(name, len(clips), 'clips, %.0f minutes' % (sum(map(len, clips)) / 8000 / 60))


if __name__ == '__main__':
    with ProcessPoolExecutor() as ex:
        speech = list(ex.map(snsd, [p for p in wavs('clean_train') if not dev_speech(p)], chunksize=32))
        save('clean', speech + list(ex.map(field, fleurs('train'), chunksize=32)))
        save('noise', ex.map(snsd, [p for p in wavs('noise_train') if not dev_noise(p) and
                                    not os.path.basename(p).startswith(TALKERS)]))
