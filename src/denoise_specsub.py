"""Spectral subtraction denoiser

Estimates noise PSD from the first `--noise-dur` seconds of each file
(assumed to be noise-only / silence), then subtracts it in the STFT domain.

Usage:
    python src/denoise_specsub.py <input>           # single file
    python src/denoise_specsub.py <folder/>         # all audio in folder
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

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}

N_FFT = 2048
HOP = N_FFT // 4


def resolve_inputs(source: str) -> list[Path]:
    p = Path(source)
    if p.is_dir():
        return sorted(f for f in p.iterdir() if f.suffix.lower() in AUDIO_EXTS)
    if p.suffix.lower() == ".lst":
        return [Path(line.strip()) for line in p.read_text().splitlines() if line.strip()]
    return [p]


def _specsub_channel(x: np.ndarray, sr: int, noise_dur: float,
                     alpha: float, beta: float) -> np.ndarray:
    n_noise = max(1, int(noise_dur * sr))
    noise_seg = x[:n_noise]

    noise_stft = librosa.stft(noise_seg, n_fft=N_FFT, hop_length=HOP)
    noise_psd = np.mean(np.abs(noise_stft) ** 2, axis=1, keepdims=True)

    S = librosa.stft(x, n_fft=N_FFT, hop_length=HOP)
    mag, phase = np.abs(S), np.angle(S)

    # Subtract noise magnitude with over-subtraction; floor at beta * original
    mag_clean = np.maximum(mag - alpha * np.sqrt(noise_psd), beta * mag)

    return librosa.istft(mag_clean * np.exp(1j * phase),
                         hop_length=HOP, length=len(x)).astype(np.float32)


def _apply_specsub(audio: np.ndarray, sr: int, noise_dur: float,
                   alpha: float, beta: float) -> np.ndarray:
    if audio.ndim == 1:
        return _specsub_channel(audio, sr, noise_dur, alpha, beta)
    return np.stack(
        [_specsub_channel(audio[:, c], sr, noise_dur, alpha, beta)
         for c in range(audio.shape[1])],
        axis=1,
    )


def process_file(path: Path, out_dir: Path | None, suffix: str,
                 noise_dur: float, alpha: float, beta: float):
    audio, sr = librosa.load(path, sr=None, mono=False)
    if audio.ndim == 2:
        audio = audio.T  # (samples, channels)

    result = _apply_specsub(audio, sr, noise_dur, alpha, beta)

    out_path = (out_dir or path.parent) / f"{path.stem}{suffix}.wav"
    sf.write(out_path, result, sr)
    print(f"  {path.name} -> {out_path.name}")


def main():
    parser = argparse.ArgumentParser(description="Spectral subtraction denoiser")
    parser.add_argument("source", help="Audio file, folder, or .lst file")
    parser.add_argument("--suffix", default="_specsub")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--noise-dur", type=float, default=0.5,
                        help="Duration (s) of leading noise-only segment used for PSD estimation")
    parser.add_argument("--alpha", type=float, default=2.0,
                        help="Over-subtraction factor — higher removes more noise (default 2.0)")
    parser.add_argument("--beta", type=float, default=0.01,
                        help="Spectral floor — prevents musical noise (default 0.01)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    inputs = resolve_inputs(args.source)
    print(f"Spectral subtraction — processing {len(inputs)} file(s)...")
    for path in inputs:
        process_file(path, out_dir, args.suffix, args.noise_dur, args.alpha, args.beta)
    print("Done.")


if __name__ == "__main__":
    main()
