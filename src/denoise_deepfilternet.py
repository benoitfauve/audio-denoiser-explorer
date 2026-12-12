"""DeepFilterNet denoiser

Uses DeepFilterNet (pip install deepfilternet) for real-time full-band enhancement.
Internally operates at 48 kHz — input is resampled automatically.

Usage:
    python src/denoise_deepfilternet.py <input>           # single file
    python src/denoise_deepfilternet.py <folder/>         # its recordings, not earlier outputs
    python src/denoise_deepfilternet.py <files.lst>       # paths listed one per line

Options:
    --suffix SUFFIX         Output filename suffix  (default: _deepfilternet)
    --out-dir DIR           Output directory        (default: same as input)
    --atten-lim DB          Noise attenuation limit in dB (default: 100)
    --device DEV            auto | cpu | cuda | mps (default: auto)
"""

import argparse
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import soundfile as _sf
import librosa as _librosa
import torch

# ── torchaudio >= 2.10 compatibility shim for DeepFilterNet 0.5.x ───────────
# df/io.py uses torchaudio.backend.common.AudioMetaData and torchaudio.info()
# which were removed in torchaudio 2.1+.  We inject minimal stubs here before
# importing df so the module load succeeds.
import torchaudio as _ta

if not hasattr(_ta, "info"):

    @dataclass
    class _AudioMetaData:
        sample_rate: int
        num_frames: int
        num_channels: int
        bits_per_sample: int
        encoding: str

    def _ta_info(filepath, **_kwargs):
        try:
            info = _sf.info(str(filepath))
            return _AudioMetaData(info.samplerate, info.frames, info.channels, 16, "PCM_S")
        except Exception:  # pylint: disable=broad-exception-caught  # soundfile cannot open it
            sr = _librosa.get_samplerate(str(filepath))
            return _AudioMetaData(sr, 0, 1, 16, "PCM_S")

    _ta.info = _ta_info

    # Also patch ta.load to use soundfile/librosa — ta.load now requires torchcodec
    def _ta_load(filepath, **_kwargs):
        audio_np, sr = _librosa.load(str(filepath), sr=None, mono=False)
        if audio_np.ndim == 1:
            audio_np = audio_np[None, :]  # (1, T); multi-channel is already (C, T)
        return torch.from_numpy(audio_np), sr

    _ta.load = _ta_load

    _backend_mod = types.ModuleType("torchaudio.backend")
    _common_mod = types.ModuleType("torchaudio.backend.common")
    setattr(_common_mod, "AudioMetaData", _AudioMetaData)
    setattr(_backend_mod, "common", _common_mod)
    sys.modules.setdefault("torchaudio.backend", _backend_mod)
    sys.modules.setdefault("torchaudio.backend.common", _common_mod)
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
from df.enhance import enhance, init_df
from df.io import load_audio

from denoise_common import (
    add_device_arg,
    pick_device,
    prepare_out_dir,
    resolve_inputs,
    write_outputs,
)


def process_file(path: Path, out_dir: Path | None, suffix: str, model, df_state, atten_lim: float):
    audio, _ = load_audio(str(path), sr=df_state.sr())

    with torch.no_grad():
        enhanced = enhance(model, df_state, audio, atten_lim_db=atten_lim)

    # Save via soundfile — bypass df.io.save_audio which also uses ta
    enhanced_np = enhanced.squeeze().cpu().numpy().astype(np.float32)
    y = enhanced_np.T if enhanced_np.ndim == 2 else enhanced_np
    print(f"  {path.name} -> {write_outputs(path, out_dir, suffix, y, df_state.sr())}")


def main():
    parser = argparse.ArgumentParser(description="DeepFilterNet denoiser")
    parser.add_argument("source", help="Audio file, folder, or .lst file")
    parser.add_argument("--suffix", default="_deepfilternet")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument(
        "--atten-lim",
        type=float,
        default=100.0,
        help="Maximum noise attenuation in dB (default 100 = unlimited)",
    )
    add_device_arg(parser)
    args = parser.parse_args()

    # auto skips mps: small frame-by-frame GRU model, measured ~2x slower on
    # the Apple GPU than on CPU (same output)
    device = pick_device(args.device, auto_order=("cuda", "cpu"))
    print(f"Loading DeepFilterNet model on {device}...")
    model, df_state, _ = init_df()
    # df picks cuda or cpu by itself (df.utils.get_device); override it in every
    # df module that imported it, so features and the model share our device
    for mod in [m for name, m in sys.modules.items() if name.startswith("df")]:
        if hasattr(mod, "get_device"):
            mod.get_device = lambda: torch.device(device)
    model = model.to(device)

    out_dir = prepare_out_dir(args.out_dir)

    inputs = resolve_inputs(args.source)
    print(f"DeepFilterNet: processing {len(inputs)} file(s)...")
    for path in inputs:
        process_file(path, out_dir, args.suffix, model, df_state, args.atten_lim)
    print("Done.")


if __name__ == "__main__":
    main()
