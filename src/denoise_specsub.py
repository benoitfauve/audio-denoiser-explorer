"""Spectral subtraction denoiser

Estimates noise PSD from the first `--noise-dur` seconds of each file
(assumed to be noise-only / silence), then subtracts it in the STFT domain.
The STFT window is ~32 ms at any sample rate (see denoise_common.stft_params).

Usage:
    python src/denoise_specsub.py <input>           # single file
    python src/denoise_specsub.py <folder/>         # its recordings, not earlier outputs
    python src/denoise_specsub.py <files.lst>       # paths listed one per line

Options:
    --suffix SUFFIX         Output filename suffix        (default: _specsub)
    --out-dir DIR           Output directory              (default: same as input)
    --noise-dur SECS        Noise estimation window, s    (default: 0.5)
    --alpha FLOAT           Over-subtraction factor       (default: 2.0)
    --beta FLOAT            Spectral floor (0..1)         (default: 0.01)
"""

import argparse
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from denoise_common import (
    estimate_noise_psd,
    output_path,
    per_channel,
    prepare_out_dir,
    resolve_inputs,
    stft_params,
)


def _specsub_channel(
    x: np.ndarray, sr: int, noise_dur: float, alpha: float, beta: float
) -> np.ndarray:
    n_fft, hop = stft_params(sr)
    noise_psd = estimate_noise_psd(x, sr, noise_dur, n_fft, hop)

    S = librosa.stft(x, n_fft=n_fft, hop_length=hop)
    mag, phase = np.abs(S), np.angle(S)

    # Subtract noise magnitude with over-subtraction; floor at beta * original
    mag_clean = np.maximum(mag - alpha * np.sqrt(noise_psd), beta * mag)

    return librosa.istft(mag_clean * np.exp(1j * phase), hop_length=hop, length=len(x)).astype(
        np.float32
    )


def process_file(
    path: Path, out_dir: Path | None, suffix: str, noise_dur: float, alpha: float, beta: float
):
    audio, sr = librosa.load(path, sr=None, mono=False)
    if audio.ndim == 2:
        audio = audio.T  # (samples, channels)

    result = per_channel(_specsub_channel, audio, sr, noise_dur, alpha, beta)

    out_path = output_path(path, out_dir, suffix)
    sf.write(out_path, result, sr)
    print(f"  {path.name} -> {out_path.name}")


def main():
    parser = argparse.ArgumentParser(description="Spectral subtraction denoiser")
    parser.add_argument("source", help="Audio file, folder, or .lst file")
    parser.add_argument("--suffix", default="_specsub")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument(
        "--noise-dur",
        type=float,
        default=0.5,
        help="Duration (s) of leading noise-only segment used for PSD estimation",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=2.0,
        help="Over-subtraction factor, higher removes more noise (default 2.0)",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.01,
        help="Spectral floor, prevents musical noise (default 0.01)",
    )
    args = parser.parse_args()

    out_dir = prepare_out_dir(args.out_dir)

    inputs = resolve_inputs(args.source)
    print(f"Spectral subtraction: processing {len(inputs)} file(s)...")
    for path in inputs:
        process_file(path, out_dir, args.suffix, args.noise_dur, args.alpha, args.beta)
    print("Done.")


if __name__ == "__main__":
    main()
