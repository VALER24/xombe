#include <math.h>
#include <string.h>
#include "../state.h"

#define N XOMBE_DN_WIN
#define HOP XOMBE_DN_HOP
#define BINS XOMBE_DN_BINS
#define PCM_SCALE 32768.0f

static xombe_cpx mul(xombe_cpx a, xombe_cpx b)
{
    xombe_cpx c;
    c.re = a.re * b.re - a.im * b.im;
    c.im = a.re * b.im + a.im * b.re;
    return c;
}

/* n-point forward transform of x[0], x[stride], ..., n = 5 * 2^k dividing N: halves down to 5-point sums */
static void fft(const xombe_cpx *x, int stride, xombe_cpx *y, int n)
{
    const int step = N / n;
    int j, k;
    if (n == 5) {
        for (k = 0; k < 5; k++) {
            y[k] = x[0];
            for (j = 1; j < 5; j++) {
                xombe_cpx t = mul(x[j * stride], xombe__dn_tw[j * k % 5 * step]);
                y[k].re += t.re;
                y[k].im += t.im;
            }
        }
        return;
    }
    fft(x, 2 * stride, y, n / 2);
    fft(x + stride, 2 * stride, y + n / 2, n / 2);
    for (k = 0; k < n / 2; k++) {
        xombe_cpx a = y[k], b = mul(y[k + n / 2], xombe__dn_tw[k * step]);
        y[k].re = a.re + b.re;
        y[k].im = a.im + b.im;
        y[k + n / 2].re = a.re - b.re;
        y[k + n / 2].im = a.im - b.im;
    }
}

static void analyze(const float in[N], xombe_cpx X[BINS])
{
    xombe_cpx x[N], y[N];
    int i;
    for (i = 0; i < N; i++) {
        x[i].re = in[i] * xombe__dn_window[i];
        x[i].im = 0.0f;
    }
    fft(x, 1, y, N);
    memcpy(X, y, sizeof(X[0]) * BINS);
}

/* the synthesis window is zero over all but the last two hops */
static void synthesize(const xombe_cpx X[BINS], float out[2 * HOP])
{
    xombe_cpx x[N], y[N];
    int i;
    /* the inverse as the conjugate of the forward transform of the conjugate, real output */
    for (i = 0; i < BINS; i++) {
        x[i].re = X[i].re;
        x[i].im = -X[i].im;
    }
    x[0].im = x[BINS - 1].im = 0.0f;
    for (i = BINS; i < N; i++)
        x[i] = X[N - i];
    fft(x, 1, y, N);
    for (i = 0; i < 2 * HOP; i++)
        out[i] = y[N - 2 * HOP + i].re * xombe__dn_synth[i] / (float)N;
}

void xombe__denoise_init(xombe_denoise *d)
{
    memset(d, 0, sizeof(*d));
}

static void hop(xombe_denoise *d, const int16_t *pcm, float floor, float *out)
{
    xombe_cpx X[BINS];
    float f[BINS], g[BINS], y[2 * HOP];
    int i;
    memmove(d->in, d->in + HOP, sizeof(d->in[0]) * (N - HOP));
    for (i = 0; i < HOP; i++)
        d->in[N - HOP + i] = (float)pcm[i] / PCM_SCALE;
    analyze(d->in, X);
    for (i = 0; i < BINS; i++)
        f[i] = (log10f(X[i].re * X[i].re + X[i].im * X[i].im + 1e-9f) + 3.0f) / 2.5f;
    xombe__nn_run(&xombe__nn_denoise, &d->nn, f, g);
    for (i = 0; i < BINS; i++) {
        float m = xombe__nn_sigmoid(g[i]);
        if (m < floor)
            m = floor;
        d->spec[i].re *= m;
        d->spec[i].im *= m;
    }
    synthesize(d->spec, y);
    for (i = 0; i < HOP; i++) {
        out[i] = (d->ola[i] + y[i]) * PCM_SCALE;
        d->ola[i] = y[HOP + i];
    }
    memcpy(d->spec, X, sizeof(X));
}

void xombe__denoise_frame(xombe_denoise *d, const int16_t pcm[160], float floor, float out[160])
{
    hop(d, pcm, floor, out);
    hop(d, pcm + HOP, floor, out + HOP);
}
