"""Silero noise suppression denoiser

Loads the silero_denoise model from torch hub (snakers4/silero-models).
Requires 16 kHz mono input — resampling is handled automatically.

Usage:
    python src/denoise_silero.py <input>           # single file
    python src/denoise_silero.py <folder/>         # all audio in folder
    python src/denoise_silero.py <files.lst>       # paths listed one per line

Options:
    --suffix SUFFIX     Output filename suffix  (default: _silero)
    --out-dir DIR       Output directory        (default: same as input)
"""

import argparse
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
LOAD_SR  = 16_000   # Silero model expects 16 kHz input
WRITE_SR = 32_000   # Silero model outputs at 32 kHz (2× internal upsampling)


def resolve_inputs(source: str) -> list[Path]:
    p = Path(source)
    if p.is_dir():
        return sorted(f for f in p.iterdir() if f.suffix.lower() in AUDIO_EXTS)
    if p.suffix.lower() == ".lst":
        return [Path(line.strip()) for line in p.read_text().splitlines() if line.strip()]
    return [p]


def load_model():
    # hub returns (model, cfg, (read_audio, save_audio, denoise))
    model, _, utils = torch.hub.load(
        repo_or_dir="snakers4/silero-models",
        model="silero_denoise",
        force_reload=False,
        trust_repo=True,
    )
    model.eval()
    return model, utils


def process_file(path: Path, out_dir: Path | None, suffix: str, model, device: str):
    # Load with librosa: mono=True, resample to 16 kHz, returns float32 numpy array
    audio_np = librosa.load(str(path), sr=LOAD_SR, mono=True)[0]  # (samples,)
    waveform = torch.from_numpy(audio_np).unsqueeze(0)  # (1, samples)

    waveform = waveform.to(device)

    with torch.no_grad():
        enhanced = model(waveform)  # (1, 2*samples) — model upsamples to 32 kHz

    enhanced_np = enhanced.squeeze().cpu().numpy().astype(np.float32)

    out_path = (out_dir or path.parent) / f"{path.stem}{suffix}.wav"
    sf.write(str(out_path), enhanced_np, WRITE_SR)
    print(f"  {path.name} -> {out_path.name}  ({WRITE_SR} Hz)")


def main():
    parser = argparse.ArgumentParser(description="Silero noise suppression denoiser")
    parser.add_argument("source", help="Audio file, folder, or .lst file")
    parser.add_argument("--suffix", default="_silero")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading Silero model on {device}...")
    model, _ = load_model()
    model = model.to(device)

    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    inputs = resolve_inputs(args.source)
    print(f"Silero denoise — processing {len(inputs)} file(s)...")
    for path in inputs:
        process_file(path, out_dir, args.suffix, model, device)
    print("Done.")


if __name__ == "__main__":
    main()
