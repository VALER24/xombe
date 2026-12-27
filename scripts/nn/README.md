# training and scoring the neural parts

`src/nn/denoise_weights.c` (noise suppressor of the encoder) and
`src/nn/voice_weights.c` (voice model of the decoder) come from these scripts.
a normal build does not need them.

they need numpy, scipy, soundfile, torch, and the source of the `pesq` python
package for its band tables. `bench.py` also needs pesq, pystoi, visqol-python
and speechmos.

    git clone https://github.com/microsoft/MS-SNSD nn-work/MS-SNSD
    # FLEURS, for each language: en_us pt_br sw_ke and any others
    curl https://storage.googleapis.com/xtreme_translations/FLEURS102/en_us.tar.gz |
        tar xz -C nn-work/fleurs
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

the suppressor's failure to watch for is fading out a talker it does not know,
which scores on familiar voices do not show. keep `test` for final results and
look at clean and quiet speech there.

## data

 - speech: MS-SNSD (from the Edinburgh 56 speaker data set) and Google's FLEURS
   (CC-BY 4.0), en_us and part of ar_eg, cmn_hans_cn, de_de, es_419, fr_fr,
   hi_in, it_it, ja_jp, pl_pl, and ru_ru
 - noise: MS-SNSD (from Freesound and DEMAND), and synthetic FM noise, hum, and
   CTCSS tones

each has its own license, MS-SNSD's are listed in its repository. no recordings
are part of this repository, only the weights trained on them.
