#include <math.h>
#include <string.h>
#include "voice.h"
#include "../dec/dkernels.h"

#define GAIN_STEP XOMBE_HZ(125.0f)
#define BAND_STEP XOMBE_HZ(250.0f)
#define GAIN_RANGE 2.5f /* log2, both signs */
#define MIX_FLOOR 1e-6f
#define WT_SIZE XOMBE_WT_SIZE
/* octave jumps, as dec/synth_voiced.c */
#define OCTAVE_UP_LO 0.4f
#define OCTAVE_UP_HI 0.6f
#define OCTAVE_DOWN_LO 0.41667f
#define OCTAVE_DOWN_HI 0.625f
#define OCTAVE_MAX XOMBE_HZ(250.0f)

/* g on a grid whose point i sits at x = i, held beyond both ends */
static float grid_at(const float *g, int n, float x)
{
    int i;
    if (x <= 0.0f)
        return g[0];
    if (x >= (float)(n - 1))
        return g[n - 1];
    i = (int)x;
    return g[i] + (g[i + 1] - g[i]) * (x - (float)i);
}

static void features(const xombe_set *s, const float *M, int eps_t, float f[XOMBE_VM_IN])
{
    const int G = XOMBE_VM_GAINS;
    float m[XOMBE_LMAX + 1], density = 0.5f * log2f(s->f0 / 0.02f);
    int i;
    for (i = 1; i <= s->L; i++)
        m[i] = M[i] > 0.0f ? log2f(M[i]) : -15.0f;
    for (i = 0; i < G; i++) {
        float e = -5.0f;
        if (s->cls != XOMBE_CLASS_TONE)
            e = grid_at(m + 1, s->L, ((float)i + 0.5f) * GAIN_STEP / s->f0 - 1.0f) - density;
        f[i] = e / 6.0f - 0.7f;
    }
    f[G] = log2f(s->f0) + 5.6f;
    for (i = 0; i < 8; i++)
        f[G + 1 + i] = (s->vb[i] ? 1.0f : 0.0f) - 0.5f;
    f[G + 9] = s->cls == XOMBE_CLASS_VOICE;
    f[G + 10] = s->cls == XOMBE_CLASS_SILENCE;
    f[G + 11] = s->cls == XOMBE_CLASS_TONE;
    f[G + 12] = s->repeat != 0;
    f[G + 13] = (float)eps_t / 4.0f;
}

void xombe__voice_run(xombe_nn_state *vm, const xombe_set *s, const float *M, int eps_t,
                      float harm[XOMBE_LMAX + 1], float noise[XOMBE_LMAX + 1])
{
    const int G = XOMBE_VM_GAINS;
    float f[XOMBE_VM_IN], o[XOMBE_VM_OUT];
    int i, l;
    features(s, M, eps_t, f);
    xombe__nn_run(&xombe__nn_voice, vm, f, o);
    if (s->cls != XOMBE_CLASS_VOICE)
        return;
    for (i = 0; i < 2 * G; i++)
        o[i] = GAIN_RANGE * tanhf(o[i]);
    for (i = 0; i < XOMBE_VM_BANDS; i++) /* the decoded band voicing is the starting point */
        o[2 * G + i] = xombe__nn_sigmoid(2.0f * o[2 * G + i] + (s->vb[i / 2] ? 3.0f : -3.0f));
    harm[0] = noise[0] = 0.0f;
    for (l = 1; l <= s->L; l++) {
        float fl = (float)l * s->f0, x = fl / GAIN_STEP - 0.5f;
        float v = grid_at(o + 2 * G, XOMBE_VM_BANDS, fl / BAND_STEP - 0.5f);
        harm[l] = M[l] * exp2f(grid_at(o, G, x)) * sqrtf(v + MIX_FLOOR);
        noise[l] = M[l] * exp2f(grid_at(o + G, G, x)) * sqrtf(1.0f - v + MIX_FLOOR);
    }
}

/* cubic (Catmull-Rom) read of a period at phase th in periods */
static float wave_at(const float *tab, float th)
{
    float x, f, a, b, c, d;
    int i;
    th -= floorf(th);
    x = th * WT_SIZE;
    i = (int)x;
    f = x - (float)i;
    a = tab[(i - 1) & (WT_SIZE - 1)];
    b = tab[i & (WT_SIZE - 1)];
    c = tab[(i + 1) & (WT_SIZE - 1)];
    d = tab[(i + 2) & (WT_SIZE - 1)];
    return b + 0.5f * f * (c - a + f * (2.0f * a - 5.0f * b + 4.0f * c - d + f * (3.0f * (b - c) + d - a)));
}

/* real voices do not repeat exactly from one pitch period to the next, less so at higher frequencies. harmonics with
   the set's phases alone pulse more sharply there than speech does, which sounds buzzy, so each half-frame moves
   them at random, from not at all at LOOSE_LO to LOOSE_RAD (standard deviation) at LOOSE_HI (cycles per sample) */
#define LOOSE_LO 0.0875f  /* 700 Hz */
#define LOOSE_HI 0.3125f  /* 2500 Hz */
#define LOOSE_RAD 0.8f

static void loosen(xombe_dec *d, xombe_set *s)
{
    int l, k;
    for (l = 1; l <= XOMBE_LMAX; l++) {
        float w = ((float)l * s->f0 - LOOSE_LO) / (LOOSE_HI - LOOSE_LO), u = -2.0f;
        for (k = 0; k < 4; k++) {
            d->loose = d->loose * 1664525u + 1013904223u;
            u += (float)(d->loose >> 16) / 65536.0f;
        }
        if (w > 0.0f)
            s->phi[l] += LOOSE_RAD * 1.7320508f * (w < 1.0f ? w : 1.0f) * u; /* u has variance 1/3 */
    }
}

void xombe__voice_harmonics(xombe_dec *d, const xombe_set *s, const float *A, int voiced, int N, float *out)
{
    float cur[WT_SIZE], fp = d->prev_f0, fc = s->f0, fs, fe, ph = d->pitch_phase, rate = 1.0f, h, pn;
    uint8_t all[XOMBE_LMAX + 1];
    int n;
    memset(all, 1, sizeof(all));
    if (s->cls == XOMBE_CLASS_VOICE) {
        xombe_set q = *s;
        loosen(d, &q);
        xombe__dk_wavetable(&q, A, all, cur);
    } else {
        xombe__dk_wavetable(s, A, all, cur);
    }
    if (d->prev_voiced && voiced) {
        fs = fp;
        fe = fc;
        if (OCTAVE_UP_LO * fc < fp && fp < OCTAVE_UP_HI * fc && fp < OCTAVE_MAX) {
            fe = 0.5f * fc;
            rate = 2.0f;
        } else if (OCTAVE_DOWN_LO * fp < fc && fc < OCTAVE_DOWN_HI * fp && fc < OCTAVE_MAX) {
            fe = 2.0f * fc;
            rate = 0.5f;
        }
    } else {
        fs = fe = d->prev_voiced ? fp : fc;
    }
    h = 0.5f * (fe - fs) / (float)N;
    pn = ph * rate;
    for (n = 0; n < N; n++) {
        float t = (float)n, adv = t * (fs + h * t), r = t / (float)N;
        out[n] += (1.0f - r) * wave_at(d->wprev, ph + adv) + r * wave_at(cur, pn + rate * adv);
    }
    ph = pn + rate * (float)N * (fs + h * (float)N);
    d->pitch_phase = ph - floorf(ph);
    d->prev_f0 = fc;
    d->prev_voiced = voiced;
    memcpy(d->wprev, cur, sizeof(cur));
}
