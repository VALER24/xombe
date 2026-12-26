#!/usr/bin/env python3
"""scores encoder and decoder builds on noisy speech

bench.py build                              writes the test sets (once)
bench.py [options] NAME=ENCODER,DECODER...  scores each pair, command lines of xombe-enc and xombe-dec

sets: dev, for choosing between builds, and test, only for final results. neither has a talker or a noise of the
training data. their speech is from MS-SNSD and FLEURS, test has two languages that training does not.
every other talker is heard through a different microphone needs pesq, pystoi, visqol-python, and speechmos (DNSMOS)"""
import argparse
import glob
import os
import subprocess
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.signal import lfilter, resample_poly

from common import (FS, SNSD, dev_noise, dev_speech, fleurs, fm_noise, microphone, quiet_room, read_raw, read_wav,
                    wavs, work, write_raw)

CONDITIONS = {
    'clean': 'no noise', 'quiet': 'no noise, 15 dB lower', 'babble10': 'other talkers, 10 dB SNR',
    'machine5': 'vacuum cleaner, air conditioner, copier, 5 dB', 'car10': 'low-frequency rumble, 10 dB',
    'fm15': 'FM discriminator noise, 15 dB', 'fm8': 'FM discriminator noise, 8 dB',
    'ctcss': 'CTCSS tone 8 dB below the speech', 'ctcssfm': 'CTCSS tone and FM noise at 15 dB'}
CTCSS = [67., 88.5, 100., 123., 141.3, 162.2, 203.5, 250.3]
COLUMNS = ('pesq', 'estoi', 'visqol', 'ovrl', 'sig', 'bak')


def active_level(x):
    p = (x[:len(x) // 160 * 160].reshape(-1, 160) ** 2).mean(1)
    return np.sqrt(p[p > p.max() * 1e-3].mean())


def noise_files(split):
    folder = os.path.join(SNSD, 'noise_test' if split == 'test' else 'noise_train')
    find = lambda *names: sorted({p for n in names for p in glob.glob(os.path.join(folder, n))})
    kinds = {'babble10': find('*abble*'), 'machine5': find('Vacuum*', 'AirCond*', 'CopyM*', '*VacuumC*', '*AirCond*')}
    if split == 'dev':
        kinds = {k: [p for p in v if dev_noise(p)] or v for k, v in kinds.items()}
    return kinds


def talkers(split, rng):
    """recordings for a set, one of each source at a time"""
    mix = lambda p: [p[i] for i in rng.permutation(len(p))]

    def usable(paths):
        for p in paths:
            x = read_wav(p)
            if len(x) >= 3 * FS and ('audio' not in p or quiet_room(x)):
                yield x

    held = wavs('clean_test')
    held = [held[i] for i in np.random.default_rng(5).permutation(len(held))]
    f = mix(fleurs(split))
    if split == 'dev':
        return zip(*map(usable, (mix([p for p in wavs('clean_train') if dev_speech(p)]), held[:20], f)))
    english = [p for p in f if 'en_us' in p]
    return zip(*map(usable, (held[20:50], english, held[50:], [p for p in f if 'en_us' not in p])))


def build(split, count):
    rng = np.random.default_rng(8 if split == 'test' else 7)
    kinds, k = noise_files(split), 0
    for x in (x for group in talkers(split, rng) for x in group):
        x = np.concatenate([np.zeros(4000), x[:6 * FS], np.zeros(1600)])
        if k % 2:
            x = microphone(x, rng)
        x *= 10 ** (-24 / 20) / active_level(x)
        x *= min(1, .95 / abs(x).max())
        level, n = active_level(x), len(x)
        at = lambda u, db: u / u.std() * level * 10 ** (-db / 20)
        hiss = rng.standard_normal(n) * 1e-4
        tone = np.sqrt(2) * np.sin(2 * np.pi * CTCSS[k % 8] * np.arange(n) / FS + k) * level * 10 ** (-8 / 20)
        for c in CONDITIONS:
            ref = x
            if c == 'clean':
                y = x + hiss
            elif c == 'quiet':
                ref = x * 10 ** (-15 / 20)
                y = ref + hiss
            elif c in kinds:
                u = np.tile(read_wav(kinds[c][k % len(kinds[c])]), 5)
                o = rng.integers(0, len(u) - n)
                y = x + at(u[o:o + n], 10 if c == 'babble10' else 5)
            elif c == 'car10':
                y = x + at(lfilter([1], [1, -.97], rng.standard_normal(n)) + .05 * rng.standard_normal(n), 10)
            elif c == 'ctcss':
                y = x + tone + hiss
            elif c == 'ctcssfm':
                y = x + tone + at(fm_noise(n, rng), 15)
            else:
                y = x + at(fm_noise(n, rng), int(c[2:]))
            write_raw(work('set', split, '%s_%02d.ref' % (c, k)), ref)
            write_raw(work('set', split, '%s_%02d.in' % (c, k)), y)
        k += 1
        if k == count:
            return


def score(job):
    ref, out = job
    from pesq import pesq
    from pystoi import stoi
    from speechmos import dnsmos
    from visqol import VisqolApi
    r, d = read_raw(ref), read_raw(out)
    n = min(len(r), len(d)) # align to a sample
    c = np.fft.irfft(np.fft.rfft(d[:n], 2 * n) * np.conj(np.fft.rfft(r[:n], 2 * n)))
    lag = int(np.argmax(np.concatenate([c[-800:], c[:800]]))) - 800
    d = d[lag:] if lag > 0 else np.concatenate([np.zeros(-lag), d])
    n = min(len(r), len(d))
    r, d = r[:n], d[:n]
    wide = lambda x: resample_poly(x, 2, 1)
    global _visqol
    if '_visqol' not in globals():
        _visqol = VisqolApi()
        _visqol.create(mode='speech')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        v = float(_visqol.measure_from_arrays(wide(r), wide(d), 16000).moslqo)
    m = dnsmos.run(np.clip(wide(d) / 32768, -1, 1).astype(np.float32), 16000)
    return [pesq(FS, r / 32768, d / 32768, 'nb'), stoi(r, d, FS, extended=True), v, m['ovrl_mos'], m['sig_mos'],
            m['bak_mos']]


def codec(job):
    src, out, enc, dec, dstar = job
    f = ['--dstar'] if dstar else []
    subprocess.run(enc.split() + f + [src, out + '.bits'], check=True, stderr=subprocess.DEVNULL)
    subprocess.run(dec.split() + f + [out + '.bits', out + '.out'], check=True, stderr=subprocess.DEVNULL)
    return out + '.out'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--set', default='dev', choices=('dev', 'test'))
    ap.add_argument('--dstar', action='store_true')
    ap.add_argument('--clips', type=int, default=99)
    ap.add_argument('--conditions', default=','.join(CONDITIONS))
    ap.add_argument('pairs', nargs='+')
    a = ap.parse_args()
    if a.pairs == ['build']:
        build('test', 24)
        build('dev', 18)
        return
    conds = a.conditions.split(',')
    with ProcessPoolExecutor() as ex:
        for pair in a.pairs:
            name, cmds = pair.split('=', 1)
            enc, dec = cmds.split(',')
            clips = [(c, p[:-3]) for c in conds
                     for p in sorted(glob.glob(work('set', a.set, c + '_*.in')))[:a.clips]]
            outs = list(ex.map(codec, [(p + '.in', work('out', name, os.path.basename(p)), enc, dec, a.dstar)
                                       for _, p in clips]))
            s = np.array(list(ex.map(score, [(p + '.ref', o) for (_, p), o in zip(clips, outs)])))
            print('%-24s' % name + ''.join('%8s' % k for k in COLUMNS))
            means = [s[[c == k for k, _ in clips]].mean(0) for c in conds]
            for c, m in zip(conds + ['mean'], means + [np.mean(means, 0)]):
                print('  %-22s' % c + ''.join('%8.3f' % v for v in m), flush=True)


if __name__ == '__main__':
    main()
