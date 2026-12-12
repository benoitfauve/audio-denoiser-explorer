"""Helpers shared by the src/denoise_*.py scripts

Input resolution, output naming, and the STFT / noise-estimation pieces used
by the classical denoisers (Wiener, spectral subtraction).
"""

import math
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}

# Analysis frame length for the classical denoisers. ~32 ms is the usual
# choice for speech: long enough to resolve pitch harmonics, short enough
# that speech is roughly stationary within a frame.
FRAME_MS = 32.0


# Methods with a script here, plus RE-USE's bandwidth extension
METHODS = {p.stem.removeprefix("denoise_") for p in Path(__file__).parent.glob("denoise_*.py")}
METHODS = METHODS - {"common"} | {"reusebwe"}


def is_output(path: Path) -> bool:
    """True for a denoiser's output ({stem}_{method}[-native]) or an external result."""
    stem = path.stem
    last = stem.removesuffix("-native").rpartition("_")[2]
    return last in METHODS or "_ext-" in stem or stem.endswith("_denoised")


def resolve_inputs(source: str) -> list[Path]:
    """Expand a file, a folder, or a .lst file (one path per line) into paths.

    A folder gives its recordings only: outputs already in it are left out, so
    methods can be run one after the other on the same folder. To chain two
    methods, give the output file itself, or a .lst file.
    """
    p = Path(source)
    if p.is_dir():
        return sorted(f for f in p.iterdir() if f.suffix.lower() in AUDIO_EXTS and not is_output(f))
    if p.suffix.lower() == ".lst":
        return [
            Path(line.strip())
            for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    return [p]


def add_device_arg(parser, choices=("auto", "cpu", "cuda", "mps")):
    parser.add_argument(
        "--device",
        choices=choices,
        default="auto",
        help="auto = cuda if available, else mps (Apple GPU) if available, else cpu",
    )


def pick_device(choice: str, auto_order=("cuda", "mps", "cpu")) -> str:
    """Resolve --device. auto_order lists what 'auto' may pick for this model."""
    import torch  # only the neural scripts need it

    available = {
        "cpu": True,
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
    }
    if choice == "auto":
        return next(d for d in auto_order if available[d])
    if not available[choice]:
        raise SystemExit(f"[FAIL] --device {choice}: not available on this machine")
    return choice


def prepare_out_dir(out_dir: str | None) -> Path | None:
    """Create --out-dir if given; None means 'next to each input'."""
    if not out_dir:
        return None
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def output_path(path: Path, out_dir: Path | None, suffix: str) -> Path:
    """{out_dir or input dir}/{stem}{suffix}.wav"""
    return (out_dir or path.parent) / f"{path.stem}{suffix}.wav"


def write_outputs(path: Path, out_dir: Path | None, suffix: str, y: np.ndarray, y_sr: int) -> str:
    """Write the result at the input's sample rate, for a fair comparison.

    Models that work at another rate (e.g. 48 kHz on an 8 kHz input) also
    keep their native output as {stem}{suffix}-native.wav, so a bandwidth
    extension is not lost. Returns a short log string.
    """
    in_sr = librosa.get_samplerate(str(path))
    main = output_path(path, out_dir, suffix)
    if y_sr == in_sr:
        sf.write(str(main), y, in_sr)
        return f"{main.name}  ({in_sr} Hz)"

    sf.write(str(main), librosa.resample(y, orig_sr=y_sr, target_sr=in_sr, axis=0), in_sr)
    native = output_path(path, out_dir, f"{suffix}-native")
    sf.write(str(native), y, y_sr)
    return f"{main.name}  ({in_sr} Hz) + {native.name}  ({y_sr} Hz)"


def stft_params(sr: int, frame_ms: float = FRAME_MS) -> tuple[int, int]:
    """Return (n_fft, hop) for a ~frame_ms window at this sample rate.

    n_fft is rounded up to a power of two (256 at 8 kHz, 2048 at 48 kHz) so
    the frame duration, not the sample count, stays constant across rates.
    Hop is 25% of the window (75% overlap).
    """
    n_fft = 2 ** math.ceil(math.log2(frame_ms * sr / 1000))
    return n_fft, n_fft // 4


def estimate_noise_psd(
    x: np.ndarray, sr: int, noise_dur: float, n_fft: int, hop: int
) -> np.ndarray:
    """Mean power spectrum of the first noise_dur seconds, shape (freq, 1).

    Assumes the leading segment is noise only (no speech).
    """
    n_noise = max(n_fft, int(noise_dur * sr))
    noise_stft = librosa.stft(x[:n_noise], n_fft=n_fft, hop_length=hop)
    return np.mean(np.abs(noise_stft) ** 2, axis=1, keepdims=True)


def per_channel(fn, audio: np.ndarray, *args) -> np.ndarray:
    """Apply fn(channel, *args) to mono (samples,) or multi-channel (samples, ch)."""
    if audio.ndim == 1:
        return fn(audio, *args)
    return np.stack([fn(audio[:, c], *args) for c in range(audio.shape[1])], axis=1)
