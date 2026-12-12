"""Wiener filter denoiser

Two modes:

  spectral (default)  STFT-domain Wiener filter. Noise PSD is estimated from
                      the first `--noise-dur` seconds (assumed noise only).
                      The a-priori SNR is tracked with the decision-directed
                      rule (Ephraim & Malah, 1984) and the per-bin gain is
                      G = xi / (1 + xi), floored at `--gain-floor`.

  scipy               Legacy baseline: scipy.signal.wiener, a time-domain
                      local mean/variance filter. It has no noise model, so it
                      behaves like an adaptive low-pass. The window is given
                      in ms so the effect is the same at any sample rate.

Usage:
    python src/denoise_wiener.py <input>           # single file
    python src/denoise_wiener.py <folder/>         # its recordings, not earlier outputs
    python src/denoise_wiener.py <files.lst>       # paths listed one per line

Options:
    --suffix SUFFIX     Output filename suffix                 (default: _wiener)
    --out-dir DIR       Output directory                       (default: same as input)
    --mode MODE         spectral | scipy                       (default: spectral)
    --noise-dur SECS    [spectral] noise estimation window, s  (default: 0.5)
    --dd-alpha FLOAT    [spectral] decision-directed smoothing (default: 0.98)
    --gain-floor FLOAT  [spectral] minimum gain, 0..1          (default: 0.1)
    --window-ms MS      [scipy] filter window length, ms       (default: 3.6)
"""

import argparse
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import wiener

from denoise_common import (
    estimate_noise_psd,
    output_path,
    per_channel,
    prepare_out_dir,
    resolve_inputs,
    stft_params,
)

EPS = 1e-12


def _spectral_wiener_channel(
    x: np.ndarray, sr: int, noise_dur: float, dd_alpha: float, gain_floor: float
) -> np.ndarray:
    n_fft, hop = stft_params(sr)
    noise_psd = estimate_noise_psd(x, sr, noise_dur, n_fft, hop)[:, 0] + EPS

    Y = librosa.stft(x, n_fft=n_fft, hop_length=hop)
    gamma = np.abs(Y) ** 2 / noise_psd[:, None]  # a-posteriori SNR, (freq, frames)

    # Decision-directed a-priori SNR: blend the previous frame's clean
    # estimate with the current ML estimate. This recursion is what
    # suppresses the musical noise plain spectral subtraction produces.
    gains = np.empty_like(gamma)
    prev_clean_snr = np.maximum(gamma[:, 0] - 1, 0)
    for t in range(gamma.shape[1]):
        xi = dd_alpha * prev_clean_snr + (1 - dd_alpha) * np.maximum(gamma[:, t] - 1, 0)
        g = np.maximum(xi / (1 + xi), gain_floor)
        gains[:, t] = g
        prev_clean_snr = g**2 * gamma[:, t]

    return librosa.istft(gains * Y, hop_length=hop, length=len(x)).astype(np.float32)


def _scipy_wiener_channel(x: np.ndarray, sr: int, window_ms: float) -> np.ndarray:
    size = max(3, int(round(window_ms * sr / 1000)) | 1)  # odd, >= 3
    return wiener(x, mysize=size).astype(np.float32)


def process_file(path: Path, out_dir: Path | None, suffix: str, args):
    """Denoise one file at its own rate, each channel apart, with the --mode filter."""
    audio, sr = librosa.load(path, sr=None, mono=False)
    if audio.ndim == 2:
        audio = audio.T  # (samples, channels)

    if args.mode == "spectral":
        result = per_channel(
            _spectral_wiener_channel, audio, sr, args.noise_dur, args.dd_alpha, args.gain_floor
        )
    else:
        result = per_channel(_scipy_wiener_channel, audio, sr, args.window_ms)

    out_path = output_path(path, out_dir, suffix)
    sf.write(out_path, result, sr)
    print(f"  {path.name} -> {out_path.name}")


def main():
    parser = argparse.ArgumentParser(description="Wiener filter denoiser")
    parser.add_argument("source", help="Audio file, folder, or .lst file")
    parser.add_argument("--suffix", default="_wiener")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--mode", choices=["spectral", "scipy"], default="spectral")
    parser.add_argument(
        "--noise-dur",
        type=float,
        default=0.5,
        help="[spectral] leading noise-only segment, s (default 0.5)",
    )
    parser.add_argument(
        "--dd-alpha",
        type=float,
        default=0.98,
        help="[spectral] decision-directed smoothing factor (default 0.98)",
    )
    parser.add_argument(
        "--gain-floor",
        type=float,
        default=0.1,
        help="[spectral] minimum per-bin gain (default 0.1, about -20 dB)",
    )
    parser.add_argument(
        "--window-ms",
        type=float,
        default=3.6,
        help="[scipy] filter window in ms (default 3.6, i.e. 29 samples at 8 kHz)",
    )
    args = parser.parse_args()

    out_dir = prepare_out_dir(args.out_dir)

    inputs = resolve_inputs(args.source)
    print(f"Wiener filter ({args.mode}): processing {len(inputs)} file(s)...")
    for path in inputs:
        process_file(path, out_dir, args.suffix, args)
    print("Done.")


if __name__ == "__main__":
    main()
