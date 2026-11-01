# Audio Denoiser Explorer

Run several speech denoisers on the same recordings, score them, and compare them by ear in a web page. Made for simple quick checks and comparison.

This is a side project: a quick survey of speech denoising and a few tools to explore it. It makes no claim to be exhaustive.

## Methods

| Method | Script | Env | Model rate |
|---|---|---|---|
| Wiener (spectral) | `src/denoise_wiener.py` | main | input rate |
| Spectral subtraction | `src/denoise_specsub.py` | main | input rate |
| Silero (noncommercial license) | `src/denoise_silero.py` | main, `ml` extra | 32 kHz |
| DeepFilterNet3 | `src/denoise_deepfilternet.py` | main, `ml` extra | 48 kHz |
| ClearVoice (MossFormer2) | `src/denoise_clearvoice.py` | `envs/clearvoice` | 48 kHz |
| Sidon | `src/denoise_sidon.py` | main, `ml` extra | 48 kHz |
| NVIDIA RE-USE | `src/denoise_reuse.py` | [`denoiser-reuse`](envs/denoiser-reuse.md) (CUDA) | input rate, 48 kHz with `--bwe 48000` |

- Every script writes its result at the input's sample rate, so all methods are compared on the same band. If the model works at another rate, its own output is also kept as `{name}_noisy_{method}-native.wav`, left out of the app table unless "include native outputs" is on.
- Neural models are tested on both CPU and GPU (`--device auto|cpu|cuda|mps`). RE-USE is CUDA only.

## Setup

Environments are managed with [uv](https://docs.astral.sh/uv/), which also installs Python 3.10.

```bash
uv sync --extra ml                       # main env (.venv): app, classical methods, Silero, DeepFilterNet, Sidon, scoring
uv sync --project envs/clearvoice        # ClearVoice (numpy<2, librosa 0.10), envs/clearvoice/.venv
```

`uv sync` without `--extra ml` is enough for the app and the classical methods. RE-USE needs a Linux + CUDA machine and is set up separately: see [envs/denoiser-reuse.md](envs/denoiser-reuse.md).

## CLI

Your recordings go in `static/audio/` (git-ignored): `{name}_noisy.wav` is the input. Third-party results to compare against can be added as `{name}_ext-{tag}.wav` (the older `{name}_denoised.wav` counts as tag `denoised`). `examples/` holds two open-licence demo recordings with every method's output, see [examples/README.md](examples/README.md).

### Denoise

Each script takes a file, a folder, or a `.lst` file (one path per line), and writes `{name}_noisy_{method}.wav` next to the input.

```bash
uv run python src/denoise_wiener.py static/audio/{name}_noisy.wav    # same for each method in the main env
uv run --project envs/clearvoice python src/denoise_clearvoice.py static/audio/{name}_noisy.wav
uv run python src/denoise_specsub.py static/audio/{name}_noisy_wiener.wav   # chain: specsub on the wiener output
```

All methods on one recording (RE-USE apart, it needs CUDA):

```bash
f=static/audio/{name}_noisy.wav
for m in wiener specsub silero deepfilternet sidon; do uv run python src/denoise_$m.py $f; done
uv run --project envs/clearvoice python src/denoise_clearvoice.py $f
```

### Scores

```bash
uv run python src/score.py static/audio/                  # writes static/audio/scores.json
uv run python src/score.py static/audio/ --only-missing   # only files not scored yet
```

Scores need no clean reference: DNSMOS P.835, NISQA, and speaker similarity to the noisy input (ECAPA-TDNN). UTMOS is opt-in (`--utmos`, runs code from GitHub through `torch.hub`).

## Web app

```bash
uv run python app.py    # http://127.0.0.1:8000
```

The folder menu has two explorers and one runner:

- Explore: "App examples" (`examples/`) or "Local folder" (`static/audio/` by default, or any folder picked with Browse).
- Run: "Upload and denoise" saves a file as `static/audio/uploads/{name}_noisy.{ext}`, runs the denoisers you pick (those that can run on this machine), scores the results and lists the uploads under the form.

The upload has no authentication: keep the default `127.0.0.1` bind.

### How it works

The file names are the contract, no manifest: at each page load the app scans the source folder and groups files by `{name}`.

| File | Shown as |
|---|---|
| `{name}_noisy.*` | Input, pinned at the top. Its sample rate is the rate of the whole table |
| `{name}_ext-{tag}.*` | External output, pinned, labelled `TAG:{tag}`, no params, not ranked |
| `{name}_noisy_{method}.wav` | One row per method (known method names only; `{m1}_{m2}` = m2 run on m1's output) |
| `{name}_noisy_{method}-native.wav` | The model's own-rate output, hidden unless "include native outputs" is on |
| `scores.json` | Scores per file name, from `src/score.py` |

Anything else is ignored. A group without a `_noisy` input is not shown.

## Docs

- [docs/review.md](docs/review.md): review of denoising approaches, 2020 to 2026 (non-exhaustive)
- [docs/neural-denoiser-simple-view.md](docs/neural-denoiser-simple-view.md): quick map, architecture, decision guide
- [docs/ssl-roles.md](docs/ssl-roles.md): how SSL models (WavLM, w2v-BERT) enter denoising
- [docs/literature.md](docs/literature.md): all papers, with links
