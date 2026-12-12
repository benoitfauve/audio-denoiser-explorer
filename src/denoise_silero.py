"""Silero noise suppression denoiser

Loads the silero_denoise model from torch hub (snakers4/silero-models).
Requires 16 kHz mono input — resampling is handled automatically.

Usage:
    python src/denoise_silero.py <input>           # single file
    python src/denoise_silero.py <folder/>         # its recordings, not earlier outputs
    python src/denoise_silero.py <files.lst>       # paths listed one per line

Options:
    --suffix SUFFIX     Output filename suffix  (default: _silero)
    --out-dir DIR       Output directory        (default: same as input)
    --device DEV        auto | cpu | cuda | mps (default: auto)
"""

import argparse
from pathlib import Path

import librosa
import numpy as np
import torch

from denoise_common import (
    add_device_arg,
    pick_device,
    prepare_out_dir,
    resolve_inputs,
    write_outputs,
)

LOAD_SR = 16_000  # Silero model expects 16 kHz input
WRITE_SR = 32_000  # Silero model outputs at 32 kHz (2× internal upsampling)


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
    """Denoise one file at 16 kHz; the model returns 32 kHz, written by write_outputs."""
    # Load with librosa: mono=True, resample to 16 kHz, returns float32 numpy array
    audio_np = librosa.load(str(path), sr=LOAD_SR, mono=True)[0]  # (samples,)
    waveform = torch.from_numpy(audio_np).unsqueeze(0)  # (1, samples)

    waveform = waveform.to(device)

    with torch.no_grad():
        enhanced = model(waveform)  # (1, 2*samples) — model upsamples to 32 kHz

    enhanced_np = enhanced.squeeze().cpu().numpy().astype(np.float32)

    print(f"  {path.name} -> {write_outputs(path, out_dir, suffix, enhanced_np, WRITE_SR)}")


def main():
    parser = argparse.ArgumentParser(description="Silero noise suppression denoiser")
    parser.add_argument("source", help="Audio file, folder, or .lst file")
    parser.add_argument("--suffix", default="_silero")
    parser.add_argument("--out-dir", default=None)
    add_device_arg(parser)
    args = parser.parse_args()

    device = pick_device(args.device)
    print(f"Loading Silero model on {device}...")
    model, _ = load_model()
    model = model.to(device)

    out_dir = prepare_out_dir(args.out_dir)

    inputs = resolve_inputs(args.source)
    print(f"Silero denoise: processing {len(inputs)} file(s)...")
    for path in inputs:
        process_file(path, out_dir, args.suffix, model, device)
    print("Done.")


if __name__ == "__main__":
    main()
