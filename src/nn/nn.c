#include <math.h>
#include "nn.h"

float xombe__nn_sigmoid(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

static void mat_vec(const xombe_nn_mat *m, const float *x, float *y)
{
    int r, k;
    for (r = 0; r < m->out; r++) {
        const int8_t *w = m->w + r * m->in;
        /* four partial sums, so compilers can vectorize without reassociating */
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (k = 0; k + 3 < m->in; k += 4) {
            s0 += (float)w[k] * x[k];
            s1 += (float)w[k + 1] * x[k + 1];
            s2 += (float)w[k + 2] * x[k + 2];
            s3 += (float)w[k + 3] * x[k + 3];
        }
        for (; k < m->in; k++)
            s0 += (float)w[k] * x[k];
        y[r] = ((s0 + s1) + (s2 + s3)) * m->scale[r] + m->bias[r];
    }
}

static void gru(const xombe_nn_gru *g, const float *x, float *h)
{
    float a[3 * XOMBE_NN_HIDDEN], b[3 * XOMBE_NN_HIDDEN];
    const int n = XOMBE_NN_HIDDEN;
    int i;
    mat_vec(&g->x, x, a);
    mat_vec(&g->h, h, b);
    for (i = 0; i < n; i++) {
        float r = xombe__nn_sigmoid(a[i] + b[i]);
        float z = xombe__nn_sigmoid(a[n + i] + b[n + i]);
        float c = tanhf(a[2 * n + i] + r * b[2 * n + i]);
        h[i] = (1.0f - z) * c + z * h[i];
    }
}

void xombe__nn_run(const xombe_nn_net *net, xombe_nn_state *st, const float *in, float *out)
{
    float a[XOMBE_NN_HIDDEN];
    int i;
    mat_vec(&net->in, in, a);
    for (i = 0; i < XOMBE_NN_HIDDEN; i++)
        a[i] = tanhf(a[i]);
    gru(&net->gru[0], a, st->h[0]);
    gru(&net->gru[1], st->h[0], st->h[1]);
    for (i = 0; i < XOMBE_NN_HIDDEN; i++)
        a[i] = st->h[0][i] + st->h[1][i];
    mat_vec(&net->out, a, out);
}
