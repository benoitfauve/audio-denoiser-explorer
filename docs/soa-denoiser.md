# State of the Art: Audio Denoising (2020–2025)

> **Quick reference** — [neural-denoiser-simple-view.md](neural-denoiser-simple-view.md): families at a glance, decision guide, quality timeline.
> **SSL detail** — [ssl-roles.md](ssl-roles.md): the three roles SSL models play in denoising pipelines.

---

## Overview

The field has moved decisively from classical signal processing toward deep learning. Traditional methods like Wiener filtering and spectral subtraction remain relevant for constrained environments — they are cheap, deterministic, and interpretable — but they break down under non-stationary noise (music, crowd, wind). The 2020–2023 period saw deep learning architectures converge on two main formulations: operating directly on the waveform (Demucs, Wave-U-Net) or on a learned spectrogram representation (MANNER, GaNet). Transformer-based models proved especially effective at capturing long-range speech structure, while hybrid architectures like DeepFilterNet and HT-Demucs combined the strengths of both CNNs and Transformers to push the quality-latency frontier.

The current cutting edge is defined by two trends: diffusion models and self-supervised learning (SSL) backbones. Diffusion models (DiffWave, SGMSE+) deliver the highest perceptual quality by learning to iteratively reverse a noise process, at the cost of inference speed. SSL models like WavLM — pre-trained on masked speech denoising — have become the preferred feature backbone for conditioning these generative models, because their internal representations are inherently robust to noise. The practical sweet spot for most applications (real-time conferencing, streaming) remains CNN/Transformer hybrids like DeepFilterNet, which achieve excellent quality at sub-20 ms latency without requiring a GPU.

---

## 1. Traditional Approaches

Foundational techniques for low-latency, low-compute environments. No GPU required; output is deterministic.

- **Wiener Filtering**: Minimises mean square error (MSE) across the signal. Assumes noise statistics are stationary and known (estimated from a noise-only segment). Works well for constant background hiss; breaks on non-stationary noise.
- **Spectral Subtraction**: Estimates the noise power spectrum during "silent" segments and subtracts it from the signal spectrum frame-by-frame. Fast and interpretable; produces musical noise artefacts under aggressive subtraction.

---

## 2. Neural Approaches

### CNN / U-Net — Local Feature Extraction

**How it works**: Convolutional layers extract hierarchical features (pitch, timbre, local transients). The U-Net encoder-decoder structure compresses the signal through a bottleneck, forcing the network to learn what is speech vs noise, then upsamples back to full resolution. Operates on the raw waveform (1D) or spectrogram (2D).

**Strength**: Efficient at capturing local patterns and transient sounds; fast enough for real-time use.
**Weakness**: Limited global context — what happens at t=0 cannot easily influence denoising at t=5 s.

| Model | Paper | Notes |
|---|---|---|
| **Wave-U-Net** | [arXiv:1806.03185](https://arxiv.org/abs/1806.03185) · [PDF](demucs_2006.12847.pdf) | Multi-scale end-to-end waveform processing (2018) |
| **Demucs** | [arXiv:2006.12847](https://arxiv.org/abs/2006.12847) · [PDF](wave_unet_1806.03185.pdf) | Deep encoder-decoder, Facebook Research (2020) |

---

### Transformer-Based — Global Context & Attention

**How it works**: A transformer is a **discriminative** model — given noisy input X, it predicts clean output Y in one forward pass. Self-attention lets every frame attend to every other frame, capturing long-range dependencies that CNNs miss.

```
noisy audio ──▶ [Encoder] ──▶ [Self-Attention layers] ──▶ [Decoder] ──▶ clean audio
                                 (global context)
```

**Training objective**: minimise L1/L2 loss between prediction and ground-truth clean signal.

**Strength**: Exceptional at handling long-range dependencies and complex, variable noise environments.
**Weakness**: The L2 loss pushes the model to predict the *mean* of all plausible clean signals — produces slightly over-smoothed, "safe" output. High-frequency detail tends to be blurred. SSL-based perceptual losses (see [ssl-roles.md](ssl-roles.md)) mitigate this.

| Model | Paper | Notes |
|---|---|---|
| **MANNER** | [arXiv:2203.02181](https://arxiv.org/abs/2203.02181) · [PDF](manner_2203.02181.pdf) | Multi-view Attention Network for Noise Erasure (2022) |
| **GaNet** | [arXiv:2101.11111](https://arxiv.org/abs/2101.11111) · [PDF](ganet_2101.11111.pdf) | Gated Attention Network for global temporal context (2021) |

---

### Diffusion Models — Iterative Refinement

**How it works**: A diffusion model is **generative** — it learns the *distribution* of clean signals, not a point estimate.

**Training** (forward process): gradually corrupt clean audio by adding Gaussian noise over T steps until it becomes pure noise.

```
clean ──▶ slightly noisy ──▶ noisier ──▶ ... ──▶ pure noise
  x₀            x₁              x₂                  x_T
```

The model learns the reverse: given x_t, predict the noise added at step t (score function / ε-prediction).

**Inference** (reverse process): start from the noisy speech (not random noise — SGMSE+ conditions the reverse process on it), and iteratively refine over T steps (~30–50 passes):

```
noisy speech ──▶ [denoise step 1] ──▶ [step 2] ──▶ ... ──▶ clean audio
                  (guided by noisy                  (T steps)
                   conditioning)
```

**Strength**: The generative prior means the model can *invent* plausible high-frequency speech detail even when it has been completely destroyed by noise. Output sounds most natural.
**Weakness**: T forward passes at inference — much slower than a transformer; not suitable for real-time.

| Model | Paper | Notes |
|---|---|---|
| **DiffWave** | [arXiv:2009.09761](https://arxiv.org/abs/2009.09761) · [PDF](diffwave_2009.09761.pdf) | First versatile diffusion model for audio (2020) |
| **CQT-Diff** | [arXiv:2210.15228](https://arxiv.org/abs/2210.15228) · [PDF](cqt_diff_2210.15228.pdf) | Diffusion for audio inverse problems (2023) |
| **SGMSE+** | [sp-uhh/sgmse](https://github.com/sp-uhh/sgmse) | Score-based SDE; current best open-source diffusion denoiser |

---

### SSL Backbones — Representation Power

SSL models (WavLM, wav2vec 2.0) are **not denoisers** — they are encoders pre-trained on massive unlabelled audio that other models borrow from.

**WavLM** is the most effective for denoising: its pre-training task was *masked speech denoising* (input corrupted with noise + masking; model reconstructs clean speech), making its internal representations inherently noise-robust. wav2vec 2.0 was pre-trained on clean speech, so it is less noise-aware.

SSL models appear in denoising pipelines in three roles — see [ssl-roles.md](ssl-roles.md) for the full breakdown:

1. **Perceptual loss during training** (mainstream): WavLM is frozen during training to compute a feature-space loss. Discarded at inference. Result: less over-smoothing than L2 loss alone.
2. **Conditioning inside diffusion at inference** (research): WavLM embeddings guide each diffusion step so the model doesn't hallucinate different words.
3. **Final re-synthesis via vocoder** (experimental): `denoiser → WavLM → HiFi-GAN` strips artefacts by regenerating speech from scratch.

---

## 3. Hybrid Models

Combine CNN (local features, speed) and Transformer (global context, quality) in a single architecture.

| Model | Paper | Notes |
|---|---|---|
| **DeepFilterNet** | [arXiv:2110.05588](https://arxiv.org/abs/2110.05588) · [PDF](deepfilternet_2110.05588.pdf) | CNN+Transformer; < 20 ms latency, real-time, pip-installable |
| **HT-Demucs** | [arXiv:2211.08553](https://arxiv.org/abs/2211.08553) · [PDF](ht_demucs_2211.08553.pdf) | Hybrid time+frequency Transformer Demucs (2023) |

---

## 4. Free Tools & Libraries

| Library | Architecture | Real-time? | Notes |
|---|---|---|---|
| **noisereduce** | Classical (spectral) | Yes | No GPU; stationary noise reduction |
| **RNNoise** | RNN | Yes | Mozilla/Xiph; used in Firefox, Chrome, WebRTC; showing its age |
| **DTLN** | Dual-signal LSTM | Yes | Research baseline; good real-time performance |
| **Silero** | CNN+Transformer | Yes | Small footprint, easy deploy; outputs 32 kHz |
| **DeepFilterNet** | CNN+Transformer hybrid | Yes | Best open-source real-time option; pip-installable |
| **ClearerVoice-Studio** | MossFormer2 (SSL Transformer) | ~ | SOTA on DNS benchmarks (2024); pip-installable; closest to WavLM-era quality without diffusion overhead |
| **SpeechBrain — SepFormer** | Transformer | ~ | Pretrained on DNS4/WHAM; `speechbrain/sepformer-dns4-16k-enhancement` |
| **SpeechBrain — SGMSE+** | Diffusion (score SDE) | No | Best perceptual quality; `speechbrain/sgmse-voicebank` |
| **NVIDIA Maxine** | Closed (production ceiling) | Yes | Native C SDK; used by Zoom, Teams, Broadcast — follow-up project |

---

## 5. Current SotA Ceiling (2025)

The best open-source pipeline combines both dominant trends: **WavLM features conditioning SGMSE+ diffusion**.

- WavLM tells the diffusion model which phonemes and prosody are present, even through heavy noise
- SGMSE+ uses that knowledge to *generate* — not just filter — the clean speech, recovering fine detail

No single pip-installable package implements this end-to-end. The individual pieces (WavLM on HuggingFace, SGMSE+ on GitHub/SpeechBrain) must be wired together manually. **ClearerVoice-Studio** is the closest turnkey alternative at this quality tier without the diffusion inference overhead.
