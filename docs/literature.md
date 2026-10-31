# Literature

Every paper cited in [review.md](review.md), [neural-denoiser-simple-view.md](neural-denoiser-simple-view.md), [ssl-roles.md](ssl-roles.md) and [deepfilternet-brief.md](deepfilternet-brief.md), plus the models the project runs or plans to run.

Papers on arXiv have an open PDF link. The classical DSP papers are IEEE only (DOI link, no open PDF). Titles and IDs were checked against the arXiv and Crossref APIs on 2026-10-30.

**Local copies:** PDFs are git-ignored (`*.pdf`). Only the speech enhancement papers closest to the project are kept locally (DeepFilterNet, Demucs, MANNER). The "Local file" column is the name used under `docs/`.

## Models in this project

The methods in `src/denoise_*.py`, with the paper each implementation follows.

| Method | Script | Paper | Link | Code / weights | License |
|---|---|---|---|---|---|
| Wiener (spectral) | `denoise_wiener.py` | Scalart, Vieira Filho, *Speech enhancement based on a priori signal to noise estimation*, ICASSP 1996 (Wiener gain with decision-directed SNR) | [DOI](https://doi.org/10.1109/ICASSP.1996.543199) | ours | |
| | | Ephraim, Malah, *Speech enhancement using a minimum-mean square error short-time spectral amplitude estimator*, IEEE TASSP 1984 (decision-directed a-priori SNR) | [DOI](https://doi.org/10.1109/TASSP.1984.1164453) | | |
| Spectral subtraction | `denoise_specsub.py` | Boll, *Suppression of acoustic noise in speech using spectral subtraction*, IEEE TASSP 1979 | [DOI](https://doi.org/10.1109/TASSP.1979.1163209) | ours | |
| | | Berouti, Schwartz, Makhoul, *Enhancement of speech corrupted by acoustic noise*, ICASSP 1979 (over-subtraction `alpha`, spectral floor `beta`) | [DOI](https://doi.org/10.1109/ICASSP.1979.1170788) | | |
| Silero denoise | `denoise_silero.py` | no paper | | [snakers4/silero-models](https://github.com/snakers4/silero-models) | CC BY-NC 4.0, noncommercial |
| DeepFilterNet3 | `denoise_deepfilternet.py` | Schröter et al., *DeepFilterNet: Perceptually Motivated Real-Time Speech Enhancement*, Interspeech 2023 | [2305.08227](https://arxiv.org/abs/2305.08227) · [PDF](https://arxiv.org/pdf/2305.08227) | [Rikorose/DeepFilterNet](https://github.com/Rikorose/DeepFilterNet), pip `deepfilternet` | MIT / Apache-2.0 |
| ClearVoice (MossFormer2_SE_48K) | `denoise_clearvoice.py` | Zhao et al., *MossFormer2*, ICASSP 2024 | [2312.11825](https://arxiv.org/abs/2312.11825) · [PDF](https://arxiv.org/pdf/2312.11825) | [modelscope/ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio), [HF](https://huggingface.co/alibabasglab/MossFormer2_SE_48K) | Apache-2.0 |
| | | Zhao et al., *ClearerVoice-Studio: Bridging Advanced Speech Processing Research and Practical Deployment*, Interspeech 2025 | [2506.19398](https://arxiv.org/abs/2506.19398) · [PDF](https://arxiv.org/pdf/2506.19398) | | |
| Sidon | `denoise_sidon.py` | Nakata et al., *Sidon: Fast and Robust Open-Source Multilingual Speech Restoration for Large-scale Dataset Cleansing*, ICASSP 2026 | [2509.17052](https://arxiv.org/abs/2509.17052) · [PDF](https://arxiv.org/pdf/2509.17052) | [sarulab-speech/Sidon](https://github.com/sarulab-speech/Sidon), [HF](https://huggingface.co/sarulab-speech/sidon-v0.1) | MIT |
| NVIDIA RE-USE | `denoise_reuse.py` (GPU) | Fu et al., *Rethinking Training Targets, Architectures and Data Quality for Universal Speech Enhancement*, NeurIPS 2026 | [2603.02641](https://arxiv.org/abs/2603.02641) · [PDF](https://arxiv.org/pdf/2603.02641) | [HF](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE) | OpenMDW-1.1 |

## Quality metrics (`src/score.py`)

| Metric | Paper | Venue | arXiv | PDF |
|---|---|---|---|---|
| DNSMOS (P.808) | Reddy et al., *DNSMOS: A Non-Intrusive Perceptual Objective Speech Quality metric to evaluate Noise Suppressors* | ICASSP 2021 | [2010.15258](https://arxiv.org/abs/2010.15258) | [PDF](https://arxiv.org/pdf/2010.15258) |
| DNSMOS P.835 (SIG / BAK / OVRL, used here) | Reddy et al., *DNSMOS P.835: A Non-Intrusive Perceptual Objective Speech Quality Metric to Evaluate Noise Suppressors* | ICASSP 2022 | [2110.01763](https://arxiv.org/abs/2110.01763) | [PDF](https://arxiv.org/pdf/2110.01763) |
| NISQA | Mittag et al., *NISQA: A Deep CNN-Self-Attention Model for Multidimensional Speech Quality Prediction with Crowdsourced Datasets* | Interspeech 2021 | [2104.09494](https://arxiv.org/abs/2104.09494) | [PDF](https://arxiv.org/pdf/2104.09494) |
| UTMOS | Saeki et al., *UTMOS: UTokyo-SaruLab System for VoiceMOS Challenge 2022* | Interspeech 2022 | [2204.02152](https://arxiv.org/abs/2204.02152) | [PDF](https://arxiv.org/pdf/2204.02152) |
| Speaker similarity (ECAPA-TDNN, shown as Spk) | Desplanques et al., *ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation in TDNN Based Speaker Verification* | Interspeech 2020 | [2005.07143](https://arxiv.org/abs/2005.07143) | [PDF](https://arxiv.org/pdf/2005.07143) |
| Speaker similarity (WavLM-base-plus-SV, kept as `spk_wavlm`) | Chen et al., *WavLM* (see SSL backbones below) | IEEE JSTSP 2022 | [2110.13900](https://arxiv.org/abs/2110.13900) | [PDF](https://arxiv.org/pdf/2110.13900) |

## Other models in the NVIDIA RE-USE comparison

Not run in the project.

| Paper | Authors | Venue | arXiv | PDF | Code / weights |
|---|---|---|---|---|---|
| UniPASE: A Generative Model for Universal Speech Enhancement with High Fidelity and Low Hallucinations | X. Rong et al. | IEEE TASLP | [2604.14606](https://arxiv.org/abs/2604.14606) | [PDF](https://arxiv.org/pdf/2604.14606) | [GH](https://github.com/xiaobin-rong/unipase), [HF](https://huggingface.co/Xiaobin-Rong/unipase) |
| UniSE: A Unified Framework for Decoder-Only Autoregressive LM-Based Speech Enhancement | H. Yan et al. | Interspeech 2026 | [2510.20441](https://arxiv.org/abs/2510.20441) | [PDF](https://arxiv.org/pdf/2510.20441) | [HF](https://huggingface.co/QuarkAudio/QuarkAudio-UniSE) |
| Resemble Enhance (no paper) | Resemble AI | | | | [GH](https://github.com/resemble-ai/resemble-enhance), [HF](https://huggingface.co/ResembleAI/resemble-enhance) |

## Classical and early neural baselines

| Paper | Authors | Venue | arXiv | PDF | Local file |
|---|---|---|---|---|---|
| A Hybrid DSP/Deep Learning Approach to Real-Time Full-Band Speech Enhancement (RNNoise) | J.-M. Valin | MMSP 2018 | [1709.08243](https://arxiv.org/abs/1709.08243) | [PDF](https://arxiv.org/pdf/1709.08243) | |
| Dual-Signal Transformation LSTM Network for Real-Time Noise Suppression (DTLN) | N. L. Westhausen, B. T. Meyer | Interspeech 2020 | [2005.07551](https://arxiv.org/abs/2005.07551) | [PDF](https://arxiv.org/pdf/2005.07551) | |

## CNN / U-Net (waveform)

| Paper | Authors | Venue | arXiv | PDF | Local file |
|---|---|---|---|---|---|
| Wave-U-Net: A Multi-Scale Neural Network for End-to-End Audio Source Separation | D. Stoller et al. | ISMIR 2018 | [1806.03185](https://arxiv.org/abs/1806.03185) | [PDF](https://arxiv.org/pdf/1806.03185) | |
| Real Time Speech Enhancement in the Waveform Domain (Demucs denoiser) | A. Défossez et al. | Interspeech 2020 | [2006.12847](https://arxiv.org/abs/2006.12847) | [PDF](https://arxiv.org/pdf/2006.12847) | `demucs_2006.12847.pdf` |

## Transformer / attention

| Paper | Authors | Venue | arXiv | PDF | Local file |
|---|---|---|---|---|---|
| MANNER: Multi-view Attention Network for Noise Erasure | H. J. Park et al. | ICASSP 2022 | [2203.02181](https://arxiv.org/abs/2203.02181) | [PDF](https://arxiv.org/pdf/2203.02181) | `manner_2203.02181.pdf` |
| Attention is All You Need in Speech Separation (SepFormer) | C. Subakan et al. | ICASSP 2021 | [2010.13154](https://arxiv.org/abs/2010.13154) | [PDF](https://arxiv.org/pdf/2010.13154) | |
| MossFormer2: Combining Transformer and RNN-Free Recurrent Network for Enhanced Time-Domain Monaural Speech Separation (ClearerVoice-Studio) | S. Zhao et al. | ICASSP 2024 | [2312.11825](https://arxiv.org/abs/2312.11825) | [PDF](https://arxiv.org/pdf/2312.11825) | |

## Diffusion / generative

| Paper | Authors | Venue | arXiv | PDF | Local file |
|---|---|---|---|---|---|
| DiffWave: A Versatile Diffusion Model for Audio Synthesis | Z. Kong et al. | ICLR 2021 | [2009.09761](https://arxiv.org/abs/2009.09761) | [PDF](https://arxiv.org/pdf/2009.09761) | |
| Solving Audio Inverse Problems with a Diffusion Model (CQT-Diff) | E. Moliner et al. | ICASSP 2023 | [2210.15228](https://arxiv.org/abs/2210.15228) | [PDF](https://arxiv.org/pdf/2210.15228) | |
| Speech Enhancement with Score-Based Generative Models in the Complex STFT Domain (SGMSE) | S. Welker et al. | Interspeech 2022 | [2203.17004](https://arxiv.org/abs/2203.17004) | [PDF](https://arxiv.org/pdf/2203.17004) | |
| Speech Enhancement and Dereverberation with Diffusion-based Generative Models (SGMSE+) | J. Richter et al. | IEEE/ACM TASLP 2023 | [2208.05830](https://arxiv.org/abs/2208.05830) | [PDF](https://arxiv.org/pdf/2208.05830) | |

## Hybrid CNN + recurrent / transformer

| Paper | Authors | Venue | arXiv | PDF | Local file |
|---|---|---|---|---|---|
| DeepFilterNet: A Low Complexity Speech Enhancement Framework for Full-Band Audio based on Deep Filtering | H. Schröter et al. | ICASSP 2022 | [2110.05588](https://arxiv.org/abs/2110.05588) | [PDF](https://arxiv.org/pdf/2110.05588) | `deepfilternet_2110.05588.pdf` |
| DeepFilterNet2: Towards Real-Time Speech Enhancement on Embedded Devices for Full-Band Audio | H. Schröter et al. | IWAENC 2022 | [2205.05474](https://arxiv.org/abs/2205.05474) | [PDF](https://arxiv.org/pdf/2205.05474) | |
| DeepFilterNet: Perceptually Motivated Real-Time Speech Enhancement (DeepFilterNet3, the version used in `src/`) | H. Schröter et al. | Interspeech 2023 (show and tell) | [2305.08227](https://arxiv.org/abs/2305.08227) | [PDF](https://arxiv.org/pdf/2305.08227) | |
| Hybrid Transformers for Music Source Separation (HT-Demucs) | S. Rouard et al. | ICASSP 2023 | [2211.08553](https://arxiv.org/abs/2211.08553) | [PDF](https://arxiv.org/pdf/2211.08553) | |

## SSL backbones and vocoders

| Paper | Authors | Venue | arXiv | PDF | Local file |
|---|---|---|---|---|---|
| wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations | A. Baevski et al. | NeurIPS 2020 | [2006.11477](https://arxiv.org/abs/2006.11477) | [PDF](https://arxiv.org/pdf/2006.11477) | |
| WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing | S. Chen et al. | IEEE JSTSP 2022 | [2110.13900](https://arxiv.org/abs/2110.13900) | [PDF](https://arxiv.org/pdf/2110.13900) | |
| HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis | J. Kong et al. | NeurIPS 2020 | [2010.05646](https://arxiv.org/abs/2010.05646) | [PDF](https://arxiv.org/pdf/2010.05646) | |

## State-space models and universal speech enhancement (2026)

| Paper | Authors | Venue | arXiv | PDF | Local file |
|---|---|---|---|---|---|
| Mamba: Linear-Time Sequence Modeling with Selective State Spaces | A. Gu, T. Dao | 2023 | [2312.00752](https://arxiv.org/abs/2312.00752) | [PDF](https://arxiv.org/pdf/2312.00752) | |
| An Investigation of Incorporating Mamba for Speech Enhancement (SEMamba) | R. Chao et al. | IEEE SLT 2024 | [2405.06573](https://arxiv.org/abs/2405.06573) | [PDF](https://arxiv.org/pdf/2405.06573) | |
| Rethinking Training Targets, Architectures and Data Quality for Universal Speech Enhancement (NVIDIA RE-USE) | S.-W. Fu et al. | NeurIPS 2026 | [2603.02641](https://arxiv.org/abs/2603.02641) | [PDF](https://arxiv.org/pdf/2603.02641) | |
| One Model, Many Latencies: Universal Speech Enhancement for Diverse Real-Time Applications (Real-time RE-USE) | S.-W. Fu et al. | IEEE SLT 2026 | [2606.25621](https://arxiv.org/abs/2606.25621) | [PDF](https://arxiv.org/pdf/2606.25621) | |

