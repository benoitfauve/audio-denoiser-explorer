"""Sidon speech restoration (sarulab-speech/sidon-v0.1)

Generative restoration: a w2v-BERT 2.0 feature predictor cleans the SSL
features of the noisy input, then a vocoder resynthesises 48 kHz speech from
them. Because the output is regenerated, check speaker similarity in
src/score.py: it can sound clean and still drift from the original voice.

Follows the official demo (huggingface.co/spaces/sarulab-speech/sidon_demo_beta):
50 Hz high-pass, peak-normalise to 0.9, resample to 16 kHz, run in 96 s
chunks, output trimmed to the input duration.

Devices: CUDA and CPU use the published TorchScript exports. On the Apple GPU
(MPS) the vocoder export works as is, but the feature extractor export holds
float64 constants (no float64 on MPS) and frozen weights. It is rebuilt as a
plain transformers model, as in Sidon's export.py: w2v-BERT 2.0 cut to 8
layers + the LoRA of sarulab-speech/sidon_raw_weight, merged. That adapter
lacks the 16 LoRA-trained output_dense biases, so they are taken from the
export. The rebuild is checked against the export (features must match) and
cached in ~/.cache/denoiser/. Same output as CPU, ~3x faster.

Env: main, `ml` extra.

Usage:
    python src/denoise_sidon.py <input>           # single file
    python src/denoise_sidon.py <folder/>         # its recordings, not earlier outputs
    python src/denoise_sidon.py <files.lst>       # paths listed one per line

Options:
    --suffix SUFFIX     Output filename suffix  (default: _sidon)
    --out-dir DIR       Output directory        (default: same as input)
    --device DEV        auto | cpu | cuda | mps (default: auto)
"""

import argparse
from pathlib import Path

import librosa
import numpy as np
import torch
import transformers
from huggingface_hub import hf_hub_download
from scipy.signal import butter, sosfilt

from denoise_common import add_device_arg, prepare_out_dir, resolve_inputs, write_outputs

REPO = "sarulab-speech/sidon-v0.1"
SSL_SR = 16_000  # w2v-BERT 2.0 input rate
OUT_SR = 48_000  # vocoder output rate
CHUNK_S = 96  # chunk length used by the official demo
HOP_OUT = 960  # vocoder samples per feature frame (20 ms at 48 kHz)
FE_CACHE = Path.home() / ".cache/denoiser/sidon_feature_extractor.safetensors"


def export(name: str, dev: str):
    """Published TorchScript export; the CPU one also serves MPS."""
    variant = "cuda" if dev == "cuda" else "cpu"
    return torch.jit.load(hf_hub_download(REPO, f"{name}_{variant}.pt"), map_location=dev).eval()


def base_encoder():
    return transformers.Wav2Vec2BertModel.from_pretrained(
        "facebook/w2v-bert-2.0", num_hidden_layers=8, layerdrop=0.0
    )


def rebuild_feature_extractor() -> torch.nn.Module:
    """Plain-PyTorch copy of the exported feature extractor, verified and cached."""
    from peft import PeftModel  # only needed to build the cache
    from safetensors.torch import load_file, save_file

    if FE_CACHE.exists():
        fe = base_encoder()
        fe.load_state_dict(load_file(str(FE_CACHE)))
        return fe.eval()

    print("Rebuilding the Sidon feature extractor for MPS (once)...")
    ts = export("feature_extractor", "cpu")
    consts = [
        n.t("value").float()
        for n in ts.inlined_graph.nodes()
        if n.kind() == "prim::Constant" and n.output().type().kind() == "TensorType"
    ]
    model = PeftModel.from_pretrained(base_encoder(), "sarulab-speech/sidon_raw_weight")
    params = dict(model.named_parameters())

    # The 16 trained output_dense biases: for each, the export's 1-D constant
    # closest to the base model's bias, among those not matching another tensor
    exact = {
        id(c)
        for c in consts
        for p in params.values()
        if c.shape == p.shape and torch.equal(c, p.detach().float())
    }
    free = [c for c in consts if c.dim() == 1 and id(c) not in exact]
    with torch.no_grad():
        for name, p in params.items():
            if name.endswith("output_dense.base_layer.bias"):
                cands = [c for c in free if c.shape == p.shape]
                best = cands[int(np.argmin([float((c - p).abs().max()) for c in cands]))]
                p.copy_(best)
                free = [c for c in free if c is not best]
    fe = model.merge_and_unload().eval()

    # Must give the export's features, or we would silently change the model
    with torch.inference_mode():
        probe = torch.randn(1, 200, 160)
        ref = ts(probe)["last_hidden_state"]
        err = 10 * torch.log10(ref.pow(2).sum() / (fe(probe).last_hidden_state - ref).pow(2).sum())
    if err < 80:
        raise SystemExit(f"[FAIL] rebuilt feature extractor differs from the export ({err:.0f} dB)")

    FE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in fe.state_dict().items()}, str(FE_CACHE))
    print(f"[OK] rebuilt, matches the export ({err:.0f} dB below), cached in {FE_CACHE}")
    return fe


def pick_devices(choice: str = "auto") -> tuple[str, str]:
    """(feature extractor device, vocoder device)"""
    cuda, mps = torch.cuda.is_available(), torch.backends.mps.is_available()
    if choice == "auto":
        choice = "cuda" if cuda else "mps" if mps else "cpu"
    if (choice == "cuda" and not cuda) or (choice == "mps" and not mps):
        raise SystemExit(f"[FAIL] --device {choice}: not available on this machine")
    return choice, choice


def load_model(fe_dev: str, dec_dev: str):
    if fe_dev == "mps":
        fe = rebuild_feature_extractor().to("mps")
    else:
        fe = export("feature_extractor", fe_dev)
    decoder = export("decoder", dec_dev)
    preprocessor = transformers.SeamlessM4TFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")
    return fe, decoder, preprocessor


@torch.inference_mode()
def restore(
    x: np.ndarray, sr: int, fe, decoder, preprocessor, fe_dev: str, dec_dev: str
) -> np.ndarray:
    """Restore a mono signal at any rate; returns OUT_SR audio of the same duration.

    The feature extractor sees 16 kHz audio in CHUNK_S chunks; each chunk's
    features are decoded with the last frame of the previous chunk as context.
    """
    target_len = int(OUT_SR / sr * len(x))
    x = 0.9 * x / max(np.abs(x).max(), 1e-8)
    x = sosfilt(butter(2, 50, btype="highpass", fs=sr, output="sos"), x)
    x16 = librosa.resample(x.astype(np.float32), orig_sr=sr, target_sr=SSL_SR)
    x16 = np.pad(x16, (0, 24_000))  # same tail padding as the demo

    restored, cache = [], None
    for start in range(0, len(x16), SSL_SR * CHUNK_S):
        chunk = np.pad(x16[start : start + SSL_SR * CHUNK_S], (160, 160))
        inputs = preprocessor(chunk, sampling_rate=SSL_SR, return_tensors="pt")
        feature = fe(inputs["input_features"].to(fe_dev))["last_hidden_state"]
        if cache is not None:
            feature = torch.cat([cache, feature], dim=1)
        restored.append(decoder(feature.transpose(1, 2).to(dec_dev)).view(-1)[:-HOP_OUT].cpu())
        cache = feature[:, -1:]

    return torch.cat(restored).numpy().astype(np.float32)[:target_len]


def process_file(path: Path, out_dir: Path | None, suffix: str, model, devices):
    x, sr = librosa.load(str(path), sr=None, mono=True)
    y = restore(x, int(sr), *model, *devices)

    print(f"  {path.name} -> {write_outputs(path, out_dir, suffix, y, OUT_SR)}")


def main():
    parser = argparse.ArgumentParser(description="Sidon speech restoration")
    parser.add_argument("source", help="Audio file, folder, or .lst file")
    parser.add_argument("--suffix", default="_sidon")
    parser.add_argument("--out-dir", default=None)
    add_device_arg(parser)
    args = parser.parse_args()

    devices = pick_devices(args.device)
    print(f"Loading Sidon (feature extractor on {devices[0]}, vocoder on {devices[1]})...")
    model = load_model(*devices)

    out_dir = prepare_out_dir(args.out_dir)

    inputs = resolve_inputs(args.source)
    print(f"Sidon: processing {len(inputs)} file(s)...")
    for path in inputs:
        process_file(path, out_dir, args.suffix, model, devices)
    print("Done.")


if __name__ == "__main__":
    main()
