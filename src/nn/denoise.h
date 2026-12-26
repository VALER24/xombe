#ifndef XOMBE_DENOISE_H
#define XOMBE_DENOISE_H

/* included by state.h, which defines xombe_cpx first */
#include "nn.h"

/* neural noise suppressor: 40 ms asymmetric analysis window, 10 ms hop, a gain per 25 Hz bin predicted one hop
   ahead, 20 ms synthesis overlap. output lags input by XOMBE_DN_DELAY samples */
#define XOMBE_DN_HOP 80
#define XOMBE_DN_WIN 320
#define XOMBE_DN_BINS (XOMBE_DN_WIN / 2 + 1)
#define XOMBE_DN_DELAY 160

typedef struct {
    xombe_nn_state nn;
    float in[XOMBE_DN_WIN];        /* newest last, full scale 1 */
    xombe_cpx spec[XOMBE_DN_BINS]; /* the previous hop's, still waiting for its gains */
    float ola[XOMBE_DN_HOP];
} xombe_denoise;

void xombe__denoise_init(xombe_denoise *d);
/* 160 samples at 16-bit scale in, 160 out, the input of one call earlier. floor: smallest gain */
void xombe__denoise_frame(xombe_denoise *d, const int16_t pcm[160], float floor, float out[160]);

/* denoise_weights.c */
extern const float xombe__dn_window[XOMBE_DN_WIN], xombe__dn_synth[2 * XOMBE_DN_HOP];
extern const xombe_cpx xombe__dn_tw[XOMBE_DN_WIN]; /* exp(-2 pi i k / 320) */

#endif
