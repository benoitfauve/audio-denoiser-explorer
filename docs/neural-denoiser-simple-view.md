# Neural Audio Denoising: Simple View

Practitioner's map. Depth and papers: [review.md](review.md). SSL roles: [ssl-roles.md](ssl-roles.md).

## The trade-off

```
  predicted   ▲
  quality     │                                 Sidon, UniPASE  (generative, voice may drift)
  (MOS)       │                       RE-USE    SGMSE+ (diffusion)
              │            ClearVoice
              │  DeepFilterNet3
              │  Silero
              │  Wiener, SpecSub
              └────────────────────────────────────────────────▶ latency / compute
                real time, CPU                       offline, GPU
```

There is a third axis: **fidelity** (same voice, same words). Generative models score high on MOS but lose there. Predictive models keep it.

## Architecture: three independent choices

Every neural denoiser is a combination of three choices. Reading a model = placing it on each.

**1. What the network outputs**
- **Gain / mask** on the noisy spectrum: a learned Wiener filter. Safe, cannot add what is missing.
- **Clean signal** directly (spectrum or waveform): can fix phase and fill gaps, still a regression.
- **Regenerated speech**: a generator (vocoder, diffusion) writes new audio. Best sound, can drift.

**2. How it sees time** (the sequence core)
- **CNN**: local window. Cheap.
- **GRU / LSTM**: past context, frame by frame. Causal, streams.
- **Attention**: whole clip at once. Strong, O(T²), hard to stream.
- **Mamba (state space)**: whole clip, linear cost, has a recurrent form that can stream.

**3. Where SSL is** (see [ssl-roles.md](ssl-roles.md))
- **None**: trained from scratch.
- **Loss only**: SSL judges the output during training, gone at inference.
- **Backbone**: the SSL encoder *is* the front of the model; a vocoder generates the audio.

| Model | Output | Sequence core | SSL | Params |
|---|---|---|---|---|
| Wiener, SpecSub | gain | none (DSP) | none | 0 |
| DeepFilterNet3 | gain + complex filter | CNN + GRU | none | 2.1M |
| Demucs | clean waveform | CNN + LSTM | none | 33.5M |
| ClearVoice (MossFormer2) | mask | attention + recurrent | none | 55M |
| **RE-USE** | clean spectrum (magnitude + phase) | CNN + Mamba | none at inference | 9.6M |
| SGMSE+ | regenerated (diffusion) | U-Net, ~30 steps | none, or conditioning | |
| **Sidon** | regenerated (vocoder) | w2v-BERT 2.0 encoder | backbone | 251M |
| UniPASE | regenerated (vocoder) | WavLM encoder | backbone | 500M |

Silero is not listed: its architecture is not published.

**The SSL point.** SSL is the strongest model of *what speech is*, so it gives the best-sounding output when used as a backbone. But the audio is then written by a vocoder from features, not kept from the input: that is where the voice drift comes from. RE-USE gets its fidelity with no SSL at inference, from a predictive output and better training targets and data (its paper's title). Generative = sounds best, predictive = stays closest.

## Timeline

```
2018  Wave-U-Net      first end-to-end waveform U-Net
2020  Demucs          causal waveform enhancement, real time on CPU
2020  DiffWave        diffusion for audio
2022  DeepFilterNet   ERB gains + deep filter, real time
2022  SGMSE+          score-based diffusion enhancement
2023  DeepFilterNet3  current real-time CPU reference
2024  MossFormer2     attention, ClearVoice (pip)
2024  SEMamba         Mamba for speech enhancement
2025  Sidon           SSL + vocoder restoration, open, fast
2026  RE-USE          universal, 9.6M, Mamba, best fidelity on URGENT 2025
2026  UniPASE         WavLM + vocoder universal restoration
```

## Decision guide

- **Real time on CPU**: DeepFilterNet3. Silero is smaller but noncommercial and clearly changed the voice on one of our test clips.
- **Best quality, offline, voice must stay the same** (biometrics, forensics): RE-USE on GPU, ClearVoice on CPU.
- **Best-sounding output, voice drift acceptable** (TTS data, listening): Sidon.
- **Telephone band (8 kHz)**: RE-USE with `--bwe`, or Sidon (both output wideband).
- **No model at all**: spectral Wiener. Deterministic, stationary noise only.

## Ceiling (2026)

Generative models (Sidon, UniPASE, WavLM + SGMSE+) give the best predicted MOS. Small universal predictive models (RE-USE) are close on MOS and better on speaker similarity and ASR accuracy, with 25 to 50 times fewer parameters. Details and numbers: [review.md](review.md#5-universal-speech-enhancement-2026).
