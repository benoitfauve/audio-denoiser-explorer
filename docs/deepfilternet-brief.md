# DeepFilterNet: Architecture Brief

Papers: v1 [2110.05588](https://arxiv.org/abs/2110.05588), v3 [2305.08227](https://arxiv.org/abs/2305.08227) · [GitHub](https://github.com/Rikorose/DeepFilterNet) · v3 is the one in `src/`

## What it is

A **CNN + GRU** model, not a Transformer: convolutions for local spectral patterns, grouped GRUs for context across frames. 2.1M params (v3), 48 kHz, real time on CPU. The key idea is the **two-stage split**.

## Stage 1: ERB gains (broadband noise)

ERB (Equivalent Rectangular Bandwidth) is a perceptual frequency scale: fine at low frequencies, coarse at high. The model predicts **32 gains in ERB bands** instead of ~500 STFT bins.

```
noisy STFT ──▶ ERB projection ──▶ CNN + GRU ──▶ 32 gains ──▶ coarse filtered spectrum
```

Cheap, removes most broadband and stationary noise (hiss, HVAC, wind). Cannot recover harmonic detail.

## Stage 2: deep filtering (voiced speech)

For the low band where voiced speech lives (up to ~5 kHz), it predicts a **complex FIR filter per STFT bin**, applied over a few frames. A filter over time, not a scalar gain, so it can fix phase and recover harmonic structure.

```
coarse spectrum ──▶ CNN + GRU ──▶ complex filter coefficients ──▶ applied per bin (< 5 kHz)
```

| | ERB stage | DF stage |
|---|---|---|
| Resolution | 32 ERB bands | Per STFT bin, low band only |
| Removes | Broadband / stationary noise | Residual noise on harmonics |
| Cost | Low | Medium, on a subset of bins |
| Output | Real gain per band | Complex FIR per bin |

Cheap stage for the easy part, expressive stage only where speech harmonics are: that is why it runs in real time.

## Latency

Causal GRU, plus a **small look-ahead** (2 frames). Algorithmic latency is about **40 ms** for v3 (20 ms window + look-ahead), as reported in the Real-time RE-USE paper ([2606.25621](https://arxiv.org/abs/2606.25621), Table II). Not "< 20 ms": 20 ms is the window alone.

## Versions

- v2: lighter for embedded devices, better training data.
- v3: perceptually motivated training, the current real-time CPU reference.

The ERB + DF structure is the same in all versions.

## One-liner

*"DeepFilterNet splits the problem: a cheap ERB gain for broadband noise, a complex per-bin filter for voiced harmonics. That split is why it runs in real time on CPU, at about 40 ms latency."*
