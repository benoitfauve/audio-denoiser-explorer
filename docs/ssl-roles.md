# SSL Models in Denoising Pipelines

SSL models (WavLM, wav2vec 2.0, w2v-BERT 2.0) are encoders: they output features, not audio. They enter denoising pipelines in three roles, depending on whether they run at inference and where.

## Role 1: perceptual loss, training only

The SSL model is frozen and compares denoised vs clean speech in feature space during training. It is gone at inference, its knowledge is in the denoiser weights.

```
TRAINING:   denoised ──▶ WavLM ──▶ features ┐
                                            ├── loss
            clean    ──▶ WavLM ──▶ features ┘
INFERENCE:  noisy ──▶ denoiser ──▶ clean          (no WavLM)
```

Waveform loss alone gives "mathematically close" output that can sound unnatural; the feature loss pushes towards "sounds like speech". **Status**: mainstream in recent speech enhancement.

## Role 2: conditioning inside diffusion

WavLM embeddings of the noisy input guide every diffusion step, so the model knows which phonemes are there and does not invent other words.

```
noisy ──▶ WavLM ──▶ embeddings ──┐
noisy ──▶ [step 1] ──▶ [step 2] ──▶ ... ──▶ clean   (each step conditioned)
```

**Status**: research (SGMSE+ variants), no turnkey tool.

## Role 3: feature cleaning + vocoder resynthesis

Fine-tune the SSL encoder to output *clean* features from noisy input, then a vocoder regenerates the waveform from those features. The output is new speech, not the filtered input.

```
noisy ──▶ SSL encoder (fine-tuned) ──▶ cleaned features ──▶ vocoder ──▶ clean 48 kHz
```

- **Pro**: no residual noise, natural sound, can restore missing bandwidth.
- **Con**: the vocoder has its own character, non-speech content is lost, and the voice can drift.

**Status**: shipping since 2025.
- **Sidon** ([2509.17052](https://arxiv.org/abs/2509.17052)): w2v-BERT 2.0 + vocoder, MIT, fast on GPU, runs on CPU. In this project.
- **UniPASE** ([2604.14606](https://arxiv.org/abs/2604.14606)): WavLM + vocoder + PostNet to 48 kHz.

The voice drift is measurable. In NVIDIA's URGENT 2025 table, Sidon has the best DNSMOS but speaker similarity 0.74, against 0.86 for the predictive RE-USE. On our two 8 kHz test clips (ECAPA), Sidon keeps the voice less well than RE-USE on one clip (0.69 vs 0.78) and about as well on the other.

## Summary

| Role | SSL at inference | Where | Status |
|---|---|---|---|
| Perceptual loss | No | Training only | Mainstream |
| Diffusion conditioning | Yes, every step | Middle | Research |
| Feature cleaning + vocoder | Yes, it is the model | Whole pipeline | Shipping (Sidon, UniPASE) |
