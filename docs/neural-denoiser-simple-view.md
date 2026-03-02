# Neural Audio Denoising — Simple View

A practitioner's map of the landscape. For technical depth and paper references see
[soa-denoiser.md](soa-denoiser.md). For SSL pipeline roles see [ssl-roles.md](ssl-roles.md).

---

## The core trade-off

Every denoising approach sits somewhere on two axes:

```
                     HIGH QUALITY
                          ▲
                          │          Diffusion
                          │         (SGMSE+)
              Transformer │
              (MANNER,    │
               SepFormer) │
                          │
  CNN/Hybrid──────────────┼──────────────────────────▶  REAL-TIME CAPABLE
  (DeepFilterNet,         │
   Silero)                │
                          │
  Classical               │
  (Wiener, SpecSub)       │
```

The top-left corner (real-time + perfect quality) does not exist yet.
Every model makes a trade-off.

---

## Five families, one sentence each

| Family | What it does | Real-time? | Typical use |
|---|---|---|---|
| **Classical** (Wiener, SpecSub) | Subtracts estimated noise spectrum mathematically | ✅ Yes | Stationary noise, no GPU, deterministic |
| **CNN / U-Net** (Demucs, Wave-U-Net) | Compresses audio through a bottleneck, learns to keep speech and drop noise | ✅ Yes | Waveform-domain, general enhancement |
| **Hybrid CNN+Transformer** (DeepFilterNet, Silero, HT-Demucs) | CNN for local patterns, attention for global context | ✅ Yes (< 20 ms) | Current practical sweet spot |
| **Pure Transformer** (MANNER, GaNet, SepFormer) | Attends to the whole clip to understand context | ⚠️ Near real-time | Complex or non-stationary noise |
| **Diffusion** (SGMSE+, DiffWave) | Iteratively generates the clean signal from scratch | ❌ No (30–50 steps) | Best perceptual quality, post-processing |

---

## What SSL models (WavLM, wav2vec) actually are

They are **not denoisers**. They are pre-trained "speech understanding" models that other denoisers borrow from.

Think of them as a very experienced human listener:
- A diffusion model can ask "does this sound like speech?" at each refinement step → better guidance
- A transformer denoiser can be *trained* with a loss that says "your output must sound like speech to WavLM" → less over-smoothing

WavLM is the most useful for denoising because its pre-training task was explicitly noise-robust (masked denoising on noisy speech). wav2vec was pre-trained on clean speech, so it is less noise-aware.

```
Without SSL:  denoiser output ──▶ waveform loss ──▶ "mathematically close" but sounds unnatural
With SSL:     denoiser output ──▶ WavLM ──▶ feature loss ──▶ "perceptually sounds like speech"
```

---

## How quality improved over time

```
2018  Wave-U-Net         CNN, first end-to-end waveform model
2020  Demucs             Deeper CNN encoder-decoder, Facebook Research
2020  DiffWave           First diffusion model for audio
2021  GaNet              Gated attention, global temporal context
2022  MANNER             Multi-view transformer for noise erasure
2022  DeepFilterNet      CNN+Transformer hybrid, < 20 ms, real-time
2022  SGMSE+             Score-based diffusion, best perceptual quality
2023  HT-Demucs          Hybrid time+frequency transformer
2024  ClearerVoice       MossFormer2, SOTA on DNS benchmarks, pip-installable
~~~~  WavLM + diffusion  Research direction, no turnkey tool yet
```

---

## Practical decision guide

**I need real-time denoising (conferencing, streaming, embedded):**
→ DeepFilterNet or Silero. DeepFilterNet wins on benchmarks; Silero is smaller and easier to deploy.

**I need the best quality and latency is not a constraint (post-processing, forensics):**
→ SGMSE+ (via SpeechBrain or the sp-uhh GitHub). Diffusion output sounds most natural.

**I need good quality, pip-installable, no GPU required:**
→ ClearerVoice-Studio (MossFormer2). Better than DeepFilterNet on most metrics without diffusion overhead.

**I want to understand what's in the audio before denoising (transcription, speaker ID):**
→ Run WavLM as a feature extractor first; its representations are noise-robust enough to work directly on degraded audio.

**I have no GPU at all and need something that just works:**
→ Wiener filtering or noisereduce. Deterministic, no models, always produces output.

---

## The current SotA ceiling (as of 2025)

The best open-source pipeline is: **WavLM features conditioning SGMSE+** diffusion.
- WavLM tells the model which words and prosody are present (even through heavy noise)
- SGMSE+ uses that knowledge to generate — not just filter — the clean speech

This combination does not have a single pip-installable package yet. The individual pieces (WavLM on HuggingFace, SGMSE+ on GitHub) must be wired together manually. ClearerVoice-Studio is the closest turnkey tool to this quality tier without requiring diffusion.
