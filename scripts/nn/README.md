# training and scoring the neural parts

`src/nn/denoise_weights.c` (noise suppressor of the encoder) and
`src/nn/voice_weights.c` (voice model of the decoder) come from these scripts.
a normal build does not need them.

they need numpy, scipy, soundfile, torch, and the source of the `pesq` python
package for its band tables. `bench.py` also needs pesq, pystoi, visqol-python
and speechmos.

    git clone https://github.com/microsoft/MS-SNSD nn-work/MS-SNSD
    pip download --no-binary :all: --no-deps pesq   # unpack it
    export PESQPAR_H=.../pesq/pesqpar.h
    cd scripts/nn && export XOMBE_NN_WORK=.../nn-work

    python prepare.py
    python denoise.py denoise.pt 60
    python export.py denoise denoise.pt ../../src/nn/denoise_weights.c

then build xombe, and once more with `-DCMAKE_C_FLAGS=-DXOMBE_VOICE_DUMP` for
the decoder that writes training data:

    export DUMP_DEC=.../xombe-dec
    python voice_data.py a.npz 3600 1 .../xombe-enc ".../xombe-enc --ns classic"
    python train_voice.py voice.pt 60 a.npz
    python export.py voice voice.pt ../../src/nn/voice_weights.c

scores:

    python bench.py build
    python bench.py "new=../../build/xombe-enc,../../build/xombe-dec" \
        "old=../../build/xombe-enc --ns classic,../../build/xombe-dec --voice classic"

## data

MS-SNSD's speech comes from the Edinburgh 56 speaker data set and PTDB-TUG, its
noise from Freesound and DEMAND, each under its own license (see the MS-SNSD
repository). no recordings are part of this repository, only the weights
trained on them.
