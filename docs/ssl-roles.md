# SSL Models in Denoising Pipelines

SSL models (WavLM, wav2vec 2.0) are **not denoisers** — they are encoders that produce
embeddings, not audio. But they appear in denoising pipelines in three distinct roles,
distinguished by whether WavLM is present at inference time and where in the pipeline it sits.

---

## Role 1 — Perceptual loss during training only

WavLM is used **only during training**, then discarded.
The denoiser learns to produce output that matches clean speech in WavLM's feature space.
At inference, WavLM is gone — its knowledge is baked into the denoiser's weights.

```
TRAINING:
  denoised output ──▶ WavLM (frozen) ──▶ features ┐
                                                    ├── loss → update denoiser weights
  clean reference ──▶ WavLM (frozen) ──▶ features ┘

INFERENCE:
  noisy ──▶ denoiser ──▶ clean    (WavLM not present)
```

**Status**: already mainstream. HT-Demucs and several 2023+ models do this.
The "waveform loss vs perceptual loss" difference:

```
Without SSL:  denoiser output ──▶ waveform loss ──▶ "mathematically close" but sounds unnatural
With SSL:     denoiser output ──▶ WavLM ──▶ feature loss ──▶ "perceptually sounds like speech"
```

---

## Role 2 — Conditioning inside diffusion at inference time

WavLM runs **at every diffusion step** to guide the reverse process.
It is present at inference, but embedded in the middle — not as a final step.

```
INFERENCE:
  noisy ──▶ WavLM ──▶ embeddings ──┐
                                    ▼
  noisy ──▶ [diffusion step 1] ──▶ [step 2] ──▶ ... ──▶ clean
             ↑ conditioned on WavLM embeddings at each step
```

The embeddings tell the diffusion model *which phonemes and prosody are present* so it
does not hallucinate different words while generating the clean signal.

**Status**: research, SGMSE+ variants. No turnkey pip-installable tool yet.

---

## Role 3 — Final re-synthesis via vocoder (possible, not standard)

WavLM alone cannot produce audio — it is encoder-only. But paired with a neural vocoder
it can form a post-processing final stage:

```
noisy ──▶ denoiser ──▶ rough clean ──▶ WavLM ──▶ features ──▶ HiFi-GAN / BigVGAN ──▶ clean
           (removes noise)             (re-encodes)             (re-synthesises)
```

This "extract-and-re-synthesise" approach:
- Strips any remaining noise artifacts by re-generating speech from scratch
- Produces very natural-sounding output because the vocoder was trained on clean speech
- **Downside**: vocoders introduce their own character (slight metallic quality);
  also loses non-speech content (music, background, reverb)

The pattern already exists in **voice conversion and TTS research** pipelines
(WavLM features → HiFi-GAN), and some experimental enhancement systems apply it.
SpeechBrain has both pieces available and could be assembled manually as an experiment.

**Status**: possible, not standard. Would be a novel experiment in this project.

---

## Summary

| Role | WavLM at inference? | In the pipeline | Status |
|---|---|---|---|
| Perceptual loss during training | No — baked into weights | Training only | Already mainstream |
| Conditioning inside diffusion steps | Yes — at every step | Middle of pipeline | Research, SGMSE+ variants |
| Final re-synthesis via vocoder | Yes — as post-processor | End of pipeline | Possible, not standard |
