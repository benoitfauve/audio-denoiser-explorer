"""NVIDIA NemotronLabs RE-USE universal speech enhancement

9.6M-param conv encoder/decoder + 30 bidirectional Mamba layers. Handles
noise, reverb, clipping, bandwidth limits and codec artefacts at 8 to 48 kHz.

NVIDIA GPU ONLY: the Mamba kernels (mamba-ssm) need CUDA, and NVIDIA's own
script refuses CPU. Run this on the Linux GPU server, see envs/denoiser-reuse.md.

The model code (models/, utils/, recipes/) is pulled from the Hugging Face
repo at runtime and imported from there. Inference reproduces NVIDIA's
inference_chunk.py: 5 s Hann-windowed chunks with 50% overlap, needed for
files over ~30 s (the model was trained on clips under 10 s).

Usage:
    python src/denoise_reuse.py <input>                  # single file
    python src/denoise_reuse.py <folder/>                # its recordings, not earlier outputs
    python src/denoise_reuse.py <files.lst>              # paths listed one per line
    python src/denoise_reuse.py <input> --bwe 48000      # bandwidth extension to 48 kHz

Options:
    --suffix SUFFIX     Output filename suffix   (default: _reuse, or _reusebwe with --bwe)
    --out-dir DIR       Output directory         (default: same as input)
    --bwe RATE          Resample input to RATE first so the model fills the missing band
    --chunk-s SECS      Chunk length, s          (default: 5)
    --hop FLOAT         Hop as a fraction of chunk (default: 0.5)
    --device DEV        auto | cuda (CPU and Apple GPU are not supported)
"""

import argparse
import math
import sys
from pathlib import Path

import librosa
import numpy as np
import torch
from huggingface_hub import snapshot_download

from denoise_common import (
    add_device_arg,
    pick_device,
    prepare_out_dir,
    resolve_inputs,
    write_outputs,
)

REPO = "nvidia/NVIDIA-NemotronLabs-RE-USE"
RECIPE = "recipes/USEMamba_30x1_lr_00002_norm_05_vq_065_nfft_320_hop_40_NRIR_012_pha_0005_com_04_early_001.yaml"  # pylint: disable=line-too-long
SUPPORTED_SR = {8000, 16000, 22050, 24000, 32000, 44100, 48000}


def make_even(value: float) -> int:
    value = int(round(value))
    return value if value % 2 == 0 else value + 1


def load_model(device):
    repo = snapshot_download(REPO)
    sys.path.insert(0, repo)
    from models.generator_SEMamba_time_d4 import SEMamba  # noqa: E402
    from models.stfts import mag_phase_istft, mag_phase_stft  # noqa: E402
    from utils.util import load_config, pad_or_trim_to_match  # noqa: E402

    cfg = load_config(str(Path(repo) / RECIPE))
    model = SEMamba.from_pretrained(REPO, cfg=cfg).to(device).eval()
    ops = (mag_phase_stft, mag_phase_istft, pad_or_trim_to_match)
    return model, cfg, ops


@torch.no_grad()
def enhance(
    x: np.ndarray, sr: int, model, cfg, ops, device, chunk_s: float, hop_frac: float
) -> np.ndarray:
    """Denoise a mono signal at its own rate, in overlapping chunks.

    Chunks of chunk_s seconds, hop hop_frac of a chunk, cross-faded with a Hann
    window. ops is (mag_phase_stft, mag_phase_istft, pad_or_trim_to_match) from
    the downloaded RE-USE code.
    """
    mag_phase_stft, mag_phase_istft, pad_or_trim_to_match = ops
    stft = cfg["stft_cfg"]
    compress = cfg["model_cfg"]["compress_factor"]
    # STFT sizes are defined at 8 kHz and scaled to the input rate
    n_fft = make_even(stft["n_fft"] * sr // stft["sampling_rate"])
    hop = make_even(stft["hop_size"] * sr // stft["sampling_rate"])
    win = make_even(stft["win_size"] * sr // stft["sampling_rate"])

    wav = torch.from_numpy(x).float().to(device)[None, :]
    chunk = min(int(chunk_s * sr), wav.shape[1])
    step = int(hop_frac * chunk)
    window = torch.clamp(torch.hann_window(chunk, device=device), min=1e-7)
    out = torch.zeros_like(wav)
    weight = torch.zeros_like(wav)

    n_chunks = max(1, math.ceil((wav.shape[1] - chunk) / step) + 1)
    for i in range(n_chunks):
        sl = slice(i * step, i * step + chunk) if i < n_chunks - 1 else slice(-chunk, None)
        seg = wav[:, sl]
        mag, pha, _ = mag_phase_stft(
            seg,
            n_fft=n_fft,
            hop_size=hop,
            win_size=win,
            compress_factor=compress,
            center=True,
            addeps=False,
        )
        amp_g, pha_g, _ = model(mag, pha)
        # NVIDIA's fix for a "strange sweep artifact": zero frames that are mostly silent
        silent = (torch.expm1(torch.relu(amp_g)) == 0).float().mean(1) > 0.5
        amp_g[:, :, silent[0]] = 0
        y = mag_phase_istft(amp_g, pha_g, n_fft, hop, win, compress)
        y = pad_or_trim_to_match(seg, y, pad_value=1e-8)
        out[:, sl] += y * window[: y.shape[1]]
        weight[:, sl] += window[: y.shape[1]]

    return (out / weight)[0].cpu().numpy().astype(np.float32)


def process_file(path: Path, out_dir: Path | None, suffix: str, model, args, device):
    """Denoise one file at its own rate, or at --bwe after resampling (bandwidth extension)."""
    x, file_sr = librosa.load(str(path), sr=None, mono=True)
    sr = int(file_sr)
    if args.bwe:
        x = librosa.resample(x, orig_sr=sr, target_sr=args.bwe, res_type="kaiser_best")
        sr = args.bwe
    if sr not in SUPPORTED_SR:
        raise ValueError(f"{path.name}: {sr} Hz not supported, use --bwe or resample")

    net, cfg, ops = model
    y = enhance(x, sr, net, cfg, ops, device, args.chunk_s, args.hop)

    print(f"  {path.name} -> {write_outputs(path, out_dir, suffix, y, sr)}")


def main():
    parser = argparse.ArgumentParser(description="NVIDIA RE-USE universal speech enhancement")
    parser.add_argument("source", help="Audio file, folder, or .lst file")
    parser.add_argument("--suffix", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument(
        "--bwe",
        type=int,
        default=None,
        help="Bandwidth extension: resample input to this rate first (e.g. 48000)",
    )
    parser.add_argument("--chunk-s", type=float, default=5.0)
    parser.add_argument("--hop", type=float, default=0.5)
    add_device_arg(parser, choices=("auto", "cuda"))  # mamba-ssm kernels: CUDA only
    args = parser.parse_args()
    suffix = args.suffix or ("_reusebwe" if args.bwe else "_reuse")

    if not torch.cuda.is_available():
        sys.exit("[FAIL] RE-USE needs an NVIDIA GPU (mamba-ssm CUDA kernels)")
    device = torch.device(pick_device(args.device, auto_order=("cuda",)))
    print("Loading RE-USE...")
    model = load_model(device)

    out_dir = prepare_out_dir(args.out_dir)

    inputs = resolve_inputs(args.source)
    print(f"RE-USE: processing {len(inputs)} file(s)...")
    for path in inputs:
        process_file(path, out_dir, suffix, model, args, device)
    print("Done.")


if __name__ == "__main__":
    main()
