#ifndef XOMBE_VOICE_H
#define XOMBE_VOICE_H

#include "../state.h"

/* neural voice model of the decoder: from each half-frame's decoded parameters (spectral envelope, pitch, band
   voicing) and their past it predicts what the quantizer and the binary voicing decisions lost: gains for the
   harmonic and the noise part of the excitation, and how the two mix, on fixed frequency grids */
#define XOMBE_VM_GAINS 32 /* gain grid: 62.5 Hz + 125 Hz steps */
#define XOMBE_VM_BANDS 16 /* mixing grid: 125 Hz + 250 Hz steps */
#define XOMBE_VM_IN (XOMBE_VM_GAINS + 14)
#define XOMBE_VM_OUT (2 * XOMBE_VM_GAINS + XOMBE_VM_BANDS)

/* M[1..L]: the set's shaped linear amplitudes (xombe__shape). for a voice set writes the amplitudes of the
   harmonics to harm[1..L] and of the noise to noise[1..L], for any other class only advances the state */
void xombe__voice_run(xombe_nn_state *vm, const xombe_set *s, const float *M, int eps_t,
                      float harm[XOMBE_LMAX + 1], float noise[XOMBE_LMAX + 1]);
/* harmonic part of a half-frame of N samples added to out: amplitudes A[l] at phases s->phi, cross-faded from the
   previous half-frame's along a continuous pitch track. voiced: the pitch is meaningful (some band voiced or a
   tone) */
void xombe__voice_harmonics(xombe_dec *d, const xombe_set *s, const float *A, int voiced, int N, float *out);

#endif
