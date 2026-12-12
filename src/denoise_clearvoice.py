"""ClearVoice denoiser (MossFormer2_SE_48K, ClearerVoice-Studio)

Fullband 48 kHz speech enhancement, predictive mask model. Input is resampled
to 48 kHz mono before inference, so mp3 and 8 kHz files work without FFmpeg.
Weights are fetched from Hugging Face on first run (alibabasglab/MossFormer2_SE_48K).

Env: envs/clearvoice (clearvoice pins numpy<2 and librosa 0.10).

Usage:
    python src/denoise_clearvoice.py <input>           # single file
    python src/denoise_clearvoice.py <folder/>         # its recordings, not earlier outputs
    python src/denoise_clearvoice.py <files.lst>       # paths listed one per line

Options:
    --suffix SUFFIX     Output filename suffix  (default: _clearvoice)
    --out-dir DIR       Output directory        (default: same as input)
    --device DEV        auto | cpu | cuda | mps (default: auto)
"""

import argparse
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from clearvoice import ClearVoice

from denoise_common import (
    add_device_arg,
    pick_device,
    prepare_out_dir,
    resolve_inputs,
    write_outputs,
)

MODEL = "MossFormer2_SE_48K"
SR = 48_000


def process_file(path: Path, out_dir: Path | None, suffix: str, model, tmp_dir: Path):
    audio = librosa.load(str(path), sr=SR, mono=True)[0]
    tmp_in = tmp_dir / f"{path.stem}.wav"
    sf.write(tmp_in, audio, SR)

    enhanced = model(input_path=str(tmp_in), online_write=False)
    enhanced = np.asarray(enhanced, dtype=np.float32).squeeze()

    print(f"  {path.name} -> {write_outputs(path, out_dir, suffix, enhanced, SR)}")


def main():
    parser = argparse.ArgumentParser(description="ClearVoice MossFormer2_SE_48K denoiser")
    parser.add_argument("source", help="Audio file, folder, or .lst file")
    parser.add_argument("--suffix", default="_clearvoice")
    parser.add_argument("--out-dir", default=None)
    add_device_arg(parser)
    args = parser.parse_args()

    device = pick_device(args.device)
    print(f"Loading ClearVoice {MODEL} on {device}...")
    model = ClearVoice(task="speech_enhancement", model_names=[MODEL])
    # ClearVoice picks mps, then cuda, then cpu by itself; force our choice
    for m in model.models:
        m.device = torch.device(device)
        m.model.to(m.device)

    out_dir = prepare_out_dir(args.out_dir)

    inputs = resolve_inputs(args.source)
    print(f"ClearVoice: processing {len(inputs)} file(s)...")
    with tempfile.TemporaryDirectory() as tmp:
        for path in inputs:
            process_file(path, out_dir, args.suffix, model, Path(tmp))
    print("Done.")


if __name__ == "__main__":
    main()
