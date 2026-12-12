"""Non-intrusive quality scores for every file in an audio folder

Our recordings have no clean reference, so PESQ / STOI / SI-SDR do not apply.
Instead, per file:

  DNSMOS P.835   SIG (speech), BAK (background), OVRL (overall), 1..5
                 Microsoft DNS challenge predictor (torchmetrics, ONNX)
  NISQA          overall MOS, 1..5 (torchmetrics)
  UTMOS          UTMOS22 strong, naturalness MOS, 1..5 (tarepan/SpeechMOS).
                 Opt-in with --utmos: torch.hub downloads and runs code from
                 the tarepan/SpeechMOS GitHub repo (pinned to v1.2.0)
  Spk            speaker similarity to the noisy input of the same group,
                 cosine of ECAPA-TDNN embeddings (speechbrain/spkrec-ecapa-voxceleb,
                 the model family NVIDIA reports), -1..1. Catches models that
                 sound clean but change the voice (generative resynthesis).
                 Not computed for the noisy file itself.
  spk_wavlm      same with WavLM-base-plus-SV x-vectors, kept in scores.json
                 for comparison (bunched in 0.96..0.99), not shown in the app.

All predictors are trained on short clips, so each file is resampled to
16 kHz and scored on 10 s segments (last one kept if >= 3 s); scores are
averaged over segments, speaker embeddings are averaged before the cosine.

Note: 16 kHz scoring hides anything above 8 kHz, so bandwidth extension to
48 kHz is not rewarded. 8 kHz inputs are scored on their upsampled version.

Output: <folder>/scores.json  {filename: {metric: value}}, read by app.py.

Env: main, `ml` extra. Models download on first run.

Usage:
    python src/score.py static/audio/
    python src/score.py static/audio/ --only-missing    # skip files already scored
    python src/score.py static/audio/ --utmos           # add UTMOS (runs torch.hub code)
    python src/score.py static/audio/ --no-wavlm --skip-native
                                                        # faster: only the scores the app shows
"""

import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import torch
from speechbrain.inference.speaker import EncoderClassifier
from torchmetrics.functional.audio.dnsmos import deep_noise_suppression_mean_opinion_score
from torchmetrics.functional.audio.nisqa import non_intrusive_speech_quality_assessment
from transformers import AutoFeatureExtractor, WavLMForXVector

from denoise_common import AUDIO_EXTS

SR = 16_000
SEG_S = 10.0
MIN_SEG_S = 3.0
WAVLM_SV = "microsoft/wavlm-base-plus-sv"
ECAPA = "speechbrain/spkrec-ecapa-voxceleb"


def segments(x: np.ndarray) -> list[np.ndarray]:
    seg, min_len = int(SEG_S * SR), int(MIN_SEG_S * SR)
    out = [x[i : i + seg] for i in range(0, len(x), seg)]
    if len(out) > 1 and len(out[-1]) < min_len:
        out.pop()
    return out


def noisy_reference(path: Path) -> Path | None:
    """{base}_noisy_{method}.wav, {base}_ext-{tag}.* or {base}_denoised.* -> {base}_noisy.*"""
    stem = path.stem
    if stem.endswith("_noisy"):
        return None
    if stem.endswith("_denoised"):
        base = stem[: -len("_denoised")]
    elif "_ext-" in stem:
        base = stem.rpartition("_ext-")[0]
    else:
        base, sep, _ = stem.rpartition("_noisy_")
        if not sep:
            return None
    matches = [p for p in path.parent.glob(f"{base}_noisy.*") if p.suffix.lower() in AUDIO_EXTS]
    return matches[0] if matches else None


class Scorer:
    """Loads the scoring models once, then scores files one by one."""

    def __init__(self, utmos: bool = False, wavlm: bool = True):
        self.utmos = None
        self.wavlm: WavLMForXVector | None = None
        if utmos:
            self.utmos = torch.hub.load(
                "tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True
            ).eval()
        if wavlm:  # spk_wavlm: kept in scores.json for comparison, not shown in the app
            self.wavlm_fe = AutoFeatureExtractor.from_pretrained(WAVLM_SV)
            self.wavlm = WavLMForXVector.from_pretrained(WAVLM_SV).eval()
        self.ecapa = EncoderClassifier.from_hparams(
            source=ECAPA,
            savedir=str(Path.home() / ".cache/speechbrain/spkrec-ecapa-voxceleb"),
            run_opts={"device": "cpu"},
        )
        self._emb_cache: dict[tuple[str, Path], np.ndarray] = {}

    @torch.inference_mode()
    def mos(self, segs: list[np.ndarray]) -> dict:
        """DNSMOS (sig, bak, ovrl), NISQA and optional UTMOS, averaged over segments."""
        rows = []
        for s in segs:
            t = torch.from_numpy(s)
            dns = deep_noise_suppression_mean_opinion_score(t, SR, personalized=False)
            nisqa = non_intrusive_speech_quality_assessment(t, SR)
            utmos = self.utmos(t[None, :], SR).squeeze() if self.utmos else np.nan
            # dnsmos: [p808, sig, bak, ovrl]; nisqa: [mos, noi, dis, col, loud]
            rows.append(
                [float(dns[1]), float(dns[2]), float(dns[3]), float(nisqa[0]), float(utmos)]
            )
        m = np.mean(rows, axis=0)
        row = {"dnsmos_sig": m[0], "dnsmos_bak": m[1], "dnsmos_ovrl": m[2], "nisqa": m[3]}
        if self.utmos:
            row["utmos"] = m[4]
        return row

    @torch.inference_mode()
    def embedding(self, model: str, path: Path, segs: list[np.ndarray] | None = None) -> np.ndarray:
        """Mean of the L2-normalised per-segment speaker embeddings ('ecapa' or 'wavlm')."""
        if (model, path) not in self._emb_cache:
            if segs is None:
                segs = segments(load(path))
            embs = []
            for s in segs:
                if model == "ecapa":
                    e = self.ecapa.encode_batch(torch.from_numpy(s)[None, :])[0, 0]
                else:
                    assert self.wavlm is not None, "WavLM not loaded (--no-wavlm)"
                    e = self.wavlm(
                        **self.wavlm_fe(s, sampling_rate=SR, return_tensors="pt")
                    ).embeddings[0]
                embs.append(torch.nn.functional.normalize(e, dim=-1).numpy())
            self._emb_cache[(model, path)] = np.mean(embs, axis=0)
        return self._emb_cache[(model, path)]

    def similarity(self, model: str, path: Path, segs, ref: Path) -> float:
        a, b = self.embedding(model, path, segs), self.embedding(model, ref)
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

    def score(self, path: Path) -> dict:
        """All scores of one file, rounded to 3 decimals; speaker similarity vs its noisy input."""
        x = load(path)
        segs = segments(x)
        row = {
            "duration_s": len(x) / SR,
            "native_sr": librosa.get_samplerate(str(path)),
            **self.mos(segs),
        }
        ref = noisy_reference(path)
        if ref is not None:
            row["spk"] = self.similarity("ecapa", path, segs, ref)
            if self.wavlm is not None:
                row["spk_wavlm"] = self.similarity("wavlm", path, segs, ref)
        return {
            k: round(float(v), 3) if isinstance(v, (float, np.floating)) else v
            for k, v in row.items()
        }


def load(path: Path) -> np.ndarray:
    return librosa.load(str(path), sr=SR, mono=True)[0].astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Non-intrusive quality scores")
    parser.add_argument("folder", help="Audio folder, e.g. static/audio/")
    parser.add_argument("--out", default=None, help="Output JSON (default: <folder>/scores.json)")
    parser.add_argument(
        "--only-missing", action="store_true", help="Keep existing scores and only score new files"
    )
    parser.add_argument(
        "--utmos",
        action="store_true",
        help="Also compute UTMOS (loads tarepan/SpeechMOS code via torch.hub)",
    )
    parser.add_argument(
        "--no-wavlm",
        action="store_true",
        help="Skip spk_wavlm (not shown in the app): the WavLM model is not loaded",
    )
    parser.add_argument(
        "--skip-native",
        action="store_true",
        help="Skip the *-native.wav files (model output at its own rate, hidden by default)",
    )
    args = parser.parse_args()

    folder = Path(args.folder)
    out = Path(args.out) if args.out else folder / "scores.json"
    scores = (
        json.loads(out.read_text(encoding="utf-8")) if args.only_missing and out.exists() else {}
    )

    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in AUDIO_EXTS)
    if args.skip_native:
        files = [p for p in files if not p.stem.endswith("-native")]
    todo = [p for p in files if p.name not in scores]
    print(f"Scoring {len(todo)} file(s) ({len(files) - len(todo)} already scored)...")

    scorer = Scorer(utmos=args.utmos, wavlm=not args.no_wavlm)
    for path in todo:
        scores[path.name] = scorer.score(path)
        s = scores[path.name]
        print(
            f"  {path.name:45s} OVRL {s['dnsmos_ovrl']:.2f}  NISQA {s['nisqa']:.2f}  "
            f"UTMOS {s.get('utmos', float('nan')):.2f}  Spk {s.get('spk', float('nan')):.2f}"
        )
        out.write_text(
            json.dumps(scores, indent=1, sort_keys=True), encoding="utf-8"
        )  # save as we go
    print(f"[OK] {out}")


if __name__ == "__main__":
    main()
