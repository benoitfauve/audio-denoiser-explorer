"""Wiener filter denoiser — scipy.signal.wiener

Usage:
    python src/denoise_wiener.py <input>           # single file
    python src/denoise_wiener.py <folder/>         # all audio in folder
    python src/denoise_wiener.py <files.lst>       # paths listed one per line

Options:
    --suffix SUFFIX     Output filename suffix  (default: _wiener)
    --out-dir DIR       Output directory        (default: same as input)
    --noise-size N      Filter window size in samples, odd int (default: 29)
"""

import argparse
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import wiener

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}


def resolve_inputs(source: str) -> list[Path]:
    p = Path(source)
    if p.is_dir():
        return sorted(f for f in p.iterdir() if f.suffix.lower() in AUDIO_EXTS)
    if p.suffix.lower() == ".lst":
        return [Path(line.strip()) for line in p.read_text().splitlines() if line.strip()]
    return [p]


def _apply_wiener(audio: np.ndarray, noise_size: int) -> np.ndarray:
    if audio.ndim == 1:
        return wiener(audio, mysize=noise_size).astype(np.float32)
    # stereo / multi-channel: apply per channel
    return np.stack(
        [wiener(audio[:, c], mysize=noise_size) for c in range(audio.shape[1])],
        axis=1,
    ).astype(np.float32)


def process_file(path: Path, out_dir: Path | None, suffix: str, noise_size: int):
    audio, sr = librosa.load(path, sr=None, mono=False)
    if audio.ndim == 2:
        audio = audio.T  # (samples, channels)

    result = _apply_wiener(audio, noise_size)

    out_path = (out_dir or path.parent) / f"{path.stem}{suffix}.wav"
    sf.write(out_path, result, sr)
    print(f"  {path.name} -> {out_path.name}")


def main():
    parser = argparse.ArgumentParser(description="Wiener filter denoiser (scipy)")
    parser.add_argument("source", help="Audio file, folder, or .lst file")
    parser.add_argument("--suffix", default="_wiener")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--noise-size", type=int, default=29,
                        help="Wiener filter window size in samples (odd int, default 29)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    inputs = resolve_inputs(args.source)
    print(f"Wiener filter — processing {len(inputs)} file(s)...")
    for path in inputs:
        process_file(path, out_dir, args.suffix, args.noise_size)
    print("Done.")


if __name__ == "__main__":
    main()
