# changelog

## unreleased

- decoder: neural voice model, on by default in float builds
  (`xombe_dec_set_voice`, `xombe-dec --voice`). its harmonics above 700 Hz get
  small random phase offsets, which takes away some of the buzz
- encoder: neural noise suppressor, on by default in float builds. it adds one
  frame of delay, ask `xombe_enc_delay` (`cfg.ns`, `xombe-enc --ns`)
- encoder: spectral targets of both half-frames are fitted jointly to what the
  decoder will play, in float and q15 builds
- `XOMBE_DEC_SIZE` and `XOMBE_ENC_SIZE` grow with the neural parts
- `XOMBE_NEURAL` build option, training scripts and benchmark in `scripts/nn`

## 0.1.0

first release

- decoder for AMBE 2400 (D-STAR) and AMBE+2 half-rate (DMR)
- encoder for D-STAR and DMR
- single encoder produces both outputs
- one API for both codecs, picked by `enum xombe_codec`
- transcoding between codecs in parameter space (without converting to PCM)
- q15 kernel for Cortex-M33 with DSP extension (RP2350)
- conformance and test suites
