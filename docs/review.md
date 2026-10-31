# Review: Audio Denoising (2020–2026)

Non-exhaustive: the families, models and papers that matter for this project, not a full survey.

> [neural-denoiser-simple-view.md](neural-denoiser-simple-view.md): quick map and decision guide · [ssl-roles.md](ssl-roles.md): how SSL models enter pipelines · [literature.md](literature.md): all papers with links

## Overview

Classical DSP (Wiener, spectral subtraction) is cheap, deterministic and interpretable, but breaks on non-stationary noise. Neural models took over from 2018: waveform U-Nets (Wave-U-Net, Demucs), attention models (MANNER, MossFormer2), and small CNN + recurrent hybrids (DeepFilterNet) that run in real time on CPU.

Three lines define 2026:
- **Generative restoration**: diffusion (SGMSE+) or SSL features + vocoder (Sidon, UniPASE). Best predicted MOS, but can change the voice or the words.
- **Universal predictive models**: one small model for noise, reverb, clipping, bandwidth and codec damage at any rate (NVIDIA RE-USE, Mamba based).
- **Downstream-aware evaluation**: speaker similarity and ASR accuracy next to MOS, to catch hallucination (URGENT challenge).

## 1. Classical

No GPU, deterministic. Both estimate the noise spectrum from a noise-only segment, so both fail when the noise changes.

- **Wiener filter**: per-bin gain `G = SNR / (1 + SNR)`, MMSE-optimal for Gaussian speech and noise. With a decision-directed SNR estimate (Ephraim-Malah) it gives little musical noise.
- **Spectral subtraction**: subtract the noise magnitude per frame, with over-subtraction and a spectral floor. Fast, but leaves musical noise when pushed.

## 2. Neural, predictive

One forward pass maps noisy to clean, trained with L1/L2 (often plus perceptual) loss. Main weakness: regression to the mean, so slightly over-smoothed output.

| Family | How | Models |
|---|---|---|
| CNN / U-Net | Encoder-decoder with skips on waveform or spectrogram. Good local detail, limited context | **Wave-U-Net** [1806.03185](https://arxiv.org/abs/1806.03185) · [PDF](https://arxiv.org/pdf/1806.03185), **Demucs** [2006.12847](https://arxiv.org/abs/2006.12847) · [PDF](https://arxiv.org/pdf/2006.12847) |
| Attention | Self-attention over the whole clip, long-range context | **MANNER** [2203.02181](https://arxiv.org/abs/2203.02181) · [PDF](https://arxiv.org/pdf/2203.02181), **MossFormer2** / ClearVoice [2312.11825](https://arxiv.org/abs/2312.11825) · [PDF](https://arxiv.org/pdf/2312.11825), **SepFormer** [2010.13154](https://arxiv.org/abs/2010.13154) |
| CNN + recurrent | Conv features, GRU for temporal context, causal with small look-ahead | **DeepFilterNet** [2110.05588](https://arxiv.org/abs/2110.05588) · [PDF](https://arxiv.org/pdf/2110.05588): ERB gains + deep filtering, 2.1M params (v3), 40 ms algorithmic latency |
| CNN + transformer | Time and frequency branches, transformer at the bottleneck | **HT-Demucs** [2211.08553](https://arxiv.org/abs/2211.08553) · [PDF](https://arxiv.org/pdf/2211.08553) (music separation) |
| CNN + Mamba | State-space layers: linear in length, recurrent form for streaming | **SEMamba** [2405.06573](https://arxiv.org/abs/2405.06573), **RE-USE** (section 5) |

**GaNet** (gated attention, 2021) was listed here, but no matching paper exists: the cited arXiv 2101.11111 is an unrelated comic-generation paper. The closest is GaGNet [2106.11789](https://arxiv.org/abs/2106.11789).

## 3. Neural, generative

Learn the distribution of clean speech and sample from it, conditioned on the noisy input. They can invent plausible detail that was destroyed, which is also the risk.

**Diffusion**: start from the noisy signal and refine over ~30 to 50 steps. Slow, not real time.
```
noisy ──▶ [step 1] ──▶ [step 2] ──▶ ... ──▶ clean     (each step conditioned on the noisy input)
```

**SSL features + vocoder**: clean the SSL representation, then resynthesise the waveform. One pass, fast on GPU (see [ssl-roles.md](ssl-roles.md), role 3).
```
noisy ──▶ SSL encoder (fine-tuned) ──▶ cleaned features ──▶ vocoder ──▶ clean 48 kHz
```

| Model | Paper | Notes |
|---|---|---|
| **DiffWave** | [2009.09761](https://arxiv.org/abs/2009.09761) · [PDF](https://arxiv.org/pdf/2009.09761) | Diffusion vocoder (2020), the base of audio diffusion |
| **CQT-Diff** | [2210.15228](https://arxiv.org/abs/2210.15228) · [PDF](https://arxiv.org/pdf/2210.15228) | Diffusion for audio inverse problems (piano) |
| **SGMSE+** | [2208.05830](https://arxiv.org/abs/2208.05830) · [PDF](https://arxiv.org/pdf/2208.05830) · [GH](https://github.com/sp-uhh/sgmse) | Score-based diffusion for denoising and dereverb |
| **Sidon** | [2509.17052](https://arxiv.org/abs/2509.17052) · [PDF](https://arxiv.org/pdf/2509.17052) · [HF](https://huggingface.co/sarulab-speech/sidon-v0.1) | w2v-BERT 2.0 + vocoder, MIT, built to clean TTS datasets. In this project |
| **UniPASE** | [2604.14606](https://arxiv.org/abs/2604.14606) · [PDF](https://arxiv.org/pdf/2604.14606) · [HF](https://huggingface.co/Xiaobin-Rong/unipase) | WavLM + vocoder + PostNet to 48 kHz, 500M |
| **UniSE** | [2510.20441](https://arxiv.org/abs/2510.20441) · [PDF](https://arxiv.org/pdf/2510.20441) | Decoder-only LM over codec tokens. ASR accuracy collapses in the NVIDIA comparison |

## 4. SSL backbones

WavLM and wav2vec 2.0 are encoders, not denoisers. WavLM was pre-trained with masked denoising, so its features are noise-robust. They enter pipelines as a training loss, as diffusion conditioning, or as the input of a resynthesis vocoder: see [ssl-roles.md](ssl-roles.md).

## 5. Universal speech enhancement (2026)

One model for all degradations (noise, reverb, clipping, bandwidth limit, codec, packet loss) and all rates from 8 to 48 kHz. Benchmark: URGENT challenge. It reports MOS predictors (DNSMOS, NISQA, UTMOS), intrusive metrics (PESQ, STOI), and downstream fidelity (speaker similarity, ASR character accuracy).

| Model | Paper | Notes |
|---|---|---|
| **NVIDIA RE-USE** | [2603.02641](https://arxiv.org/abs/2603.02641) · [PDF](https://arxiv.org/pdf/2603.02641) · [HF](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE) | 9.6M, conv + 30 bidirectional Mamba layers, optional BWE. Offline, CUDA only. OpenMDW-1.1. No training code |
| **NVIDIA Real-time RE-USE** | [2606.25621](https://arxiv.org/abs/2606.25621) · [PDF](https://arxiv.org/pdf/2606.25621) · [HF](https://huggingface.co/nvidia/Real-time_RE-USE) | Streaming, 30 latency settings (early exit, 0 to 2 look-ahead frames). Noncommercial |

**Predictive vs generative**, from the URGENT 2025 numbers on the RE-USE card: generative models (Sidon 250M, UniSE, Resemble Enhance) tie or win on MOS predictors but lose on speaker similarity and ASR accuracy, sometimes below the noisy input. RE-USE (9.6M, predictive) wins on PESQ, STOI, speaker similarity and ASR accuracy. On our two 8 kHz test clips, RE-USE has the best NISQA on both and its speaker similarity (ECAPA) is at or above Sidon's (0.78 vs 0.69 on one clip). For voice biometrics, speaker similarity is the metric to watch.

## 6. Tools

| Tool | Type | Real time | Notes |
|---|---|---|---|
| **noisereduce** | Spectral gating | Yes | No model, stationary noise |
| **RNNoise** | DSP + small RNN | Yes | WebRTC era, dated |
| **DTLN** | Dual-signal LSTM | Yes | Research baseline |
| **Silero** | Small neural (architecture not published) | Yes | 16 kHz in, 32 kHz out. CC BY-NC (noncommercial). In this project |
| **DeepFilterNet3** | CNN + GRU | Yes, 40 ms | Best open real-time CPU option, pip. In this project |
| **ClearVoice** | MossFormer2 (attention) | No | Apache, pip `clearvoice`, 48 kHz. In this project |
| **SpeechBrain** | SepFormer, SGMSE+ | No | `speechbrain/sepformer-dns4-16k-enhancement`, `speechbrain/sgmse-voicebank` |
| **Sidon** | SSL + vocoder | No (GPU fast) | MIT, TorchScript CPU/CUDA. In this project |
| **NVIDIA RE-USE** | Predictive, Mamba | No | CUDA only. In this project (GPU server) |
| **NVIDIA Maxine** | Closed SDK | Yes | Production reference, not open |

## 7. Ceiling (2026)

- **Best predicted MOS**: generative resynthesis (Sidon, UniPASE) or SSL-conditioned diffusion (WavLM + SGMSE+). The voice and words may change.
- **Best fidelity per parameter**: universal predictive models (RE-USE): near-top MOS, best speaker similarity and ASR accuracy, 9.6M params. Needs a GPU.
- **Best real time on CPU**: DeepFilterNet3. Real-time RE-USE is slightly better at the same 40 ms latency, but GPU and noncommercial.
