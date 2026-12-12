# Audio Denoiser Explorer

Run several speech denoisers on the same recordings, score them, and compare them by ear in a web page. Made for simple quick checks and comparison.

This is a side project: a quick survey of speech denoising and a few tools to explore it. It makes no claim to be exhaustive.

**No model is included.** This repository holds code and two demo recordings, no model weights. The neural methods and the scores download their models from their authors the first time you run them, and each model has its own licence, some of them noncommercial: see [Models and licences](#models-and-licences) before you run or reuse anything.

<p align="center"><a href="docs/img/explorer.webp"><img src="docs/img/explorer.webp" width="480" alt="The explorer on the App examples: two recordings with the scores of several methods, and one of them open with the waveform and spectrogram of the input and of the Sidon output"></a></p>

## Methods

| Method | Script | Env | Model rate |
|---|---|---|---|
| Wiener (spectral) | `src/denoise_wiener.py` | main | input rate |
| Spectral subtraction | `src/denoise_specsub.py` | main | input rate |
| Silero (noncommercial) | `src/denoise_silero.py` | main, `ml` extra | 32 kHz |
| DeepFilterNet3 | `src/denoise_deepfilternet.py` | main, `ml` extra | 48 kHz |
| ClearVoice (MossFormer2) | `src/denoise_clearvoice.py` | `envs/clearvoice` | 48 kHz |
| Sidon | `src/denoise_sidon.py` | main, `ml` extra | 48 kHz |
| NVIDIA RE-USE | `src/denoise_reuse.py` | [`denoiser-reuse`](envs/denoiser-reuse.md) (CUDA) | input rate, 48 kHz with `--bwe 48000` |
| *to be continued...* | | | |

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

Your recordings go in `static/audio/` (git-ignored): `{name}_noisy.wav` is the input. Third-party results to compare against can be added as `{name}_ext-{tag}.wav` (the older `{name}_denoised.wav` counts as tag `denoised`). `examples/` holds two demo recordings with every method's output, see [examples/README.md](examples/README.md).

### All methods at once

`denoise.py` runs the methods on a recording, a folder, or a `.lst` file (one path per line), then scores a folder:

```bash
uv run python denoise.py --list                                    # methods that can run on this machine
uv run python denoise.py static/audio/                             # all of them on every {name}_noisy file, then the scores
uv run python denoise.py static/audio/ --methods wiener sidon      # only these
uv run python denoise.py static/audio/call_noisy.wav --methods wiener_specsub   # one file; specsub on the wiener output
```

- Results go next to each recording, as `{name}_noisy_{method}.wav`: open the folder in the app to compare them.
- Outputs that already exist are skipped, so a batch can be stopped and started again. `--force` redoes them.
- Each model is loaded once for the whole batch. If a method fails, the others still run, and the command ends with an error.
- `--no-score` leaves the scores out.

### One method

Each method also has its own script, with its own options (`--help`). It takes the same inputs; on a folder, it leaves out the outputs already there.

```bash
uv run python src/denoise_wiener.py static/audio/{name}_noisy.wav    # same for each method in the main env
uv run --project envs/clearvoice python src/denoise_clearvoice.py static/audio/{name}_noisy.wav
uv run python src/denoise_specsub.py static/audio/{name}_noisy_wiener.wav   # chain: specsub on the wiener output
```

RE-USE needs CUDA and its own environment: see [envs/denoiser-reuse.md](envs/denoiser-reuse.md).

### Scores

```bash
uv run python src/score.py static/audio/                  # writes static/audio/scores.json
uv run python src/score.py static/audio/ --only-missing   # only files not scored yet
```

Scores need no clean reference: DNSMOS P.835, NISQA, and speaker similarity to the noisy input (ECAPA-TDNN). UTMOS is opt-in (`--utmos`, runs code from GitHub through `torch.hub`).

## Web app

Two versions of the same page:

| | Static | Server |
|---|---|---|
| Shows the results of `examples/` (audio, plots, scores) | ✓ | ✓ |
| Opens a folder of your own recordings | ✗ | ✓ |
| Uploads a recording, runs the denoisers and scores it | ✗ | ✓ |
| Needs | any static file host | Python, on your own machine |

### Static version: results only

```bash
uv run python build_static.py                # writes dist/: one page and its audio
uv run python -m http.server -d dist 8001    # http://localhost:8001
```

The page says that uploading and running need the server version. It runs no model and downloads none.

### Server version: upload and run

```bash
uv run python app.py    # http://127.0.0.1:8000
```

The folder menu has two explorers and one runner:

- Explore: "App examples" (`examples/`) or "Local folder" (`static/audio/` by default, or any folder picked with Browse).
- Run: "Upload and denoise" saves a file as `static/audio/uploads/{name}_noisy.{ext}`, runs the denoisers you pick (those that can run on this machine), scores the results and lists the uploads under the form.

It is meant for your own machine: there are no accounts and no limits on uploads, so keep the default `127.0.0.1` bind. Offering it to other people would also mean running the models for them, noncommercial ones included: check their licences first.

The page uses a small HTTP API, also usable from a script (interactive documentation at http://127.0.0.1:8000/docs while the server runs):

| Request | Does |
|---|---|
| `GET /methods` | Denoisers that can run on this machine, and why the others cannot |
| `POST /upload` | Takes a recording (`file`, optional `name`, `methods`), queues the job and returns its id |
| `GET /jobs/{id}` | State of each step: pending, running, done or failed |

```bash
curl -F file=@call.wav -F methods=wiener -F methods=deepfilternet http://127.0.0.1:8000/upload
```

Results are written to `static/audio/uploads/`, audio and `scores.json`. One job runs at a time, and jobs are forgotten when the server stops.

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

## Models and licences

**Code**: [MIT](LICENSE). It covers neither the models below nor the example recordings and outputs, see [examples/README.md](examples/README.md).

**Models**: Wiener and spectral subtraction are plain signal processing: nothing to download. Everything else fetches a model on its first run, straight from its authors. By running a script you download that model and accept its licence. This project does not host, modify or redistribute any of them.

| Model | Used for | Downloaded from | Licence of the weights |
|---|---|---|---|
| Silero denoise | denoiser | [snakers4/silero-models](https://github.com/snakers4/silero-models) | **Noncommercial**: CC BY-NC 4.0 in its README, CC BY-NC-SA 4.0 in its licence file |
| DeepFilterNet3 | denoiser | [Rikorose/DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) | MIT or Apache-2.0 |
| MossFormer2 (ClearVoice) | denoiser | [alibabasglab/MossFormer2_SE_48K](https://huggingface.co/alibabasglab/MossFormer2_SE_48K) | Apache-2.0 |
| Sidon | denoiser | [sarulab-speech/sidon-v0.1](https://huggingface.co/sarulab-speech/sidon-v0.1), [sidon_raw_weight](https://huggingface.co/sarulab-speech/sidon_raw_weight) | MIT |
| w2v-BERT 2.0 | inside Sidon | [facebook/w2v-bert-2.0](https://huggingface.co/facebook/w2v-bert-2.0) | MIT |
| NVIDIA RE-USE | denoiser | [nvidia/NVIDIA-NemotronLabs-RE-USE](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE) | [OpenMDW-1.1](https://raw.githubusercontent.com/OpenMDW/OpenMDW/refs/heads/main/1.1/LICENSE.OpenMDW-1.1) |
| DNSMOS P.835 | score | [microsoft/DNS-Challenge](https://github.com/microsoft/DNS-Challenge) | CC BY 4.0 (repository content), MIT (code) |
| NISQA | score | [gabrielmittag/NISQA](https://github.com/gabrielmittag/NISQA) | **Noncommercial**: CC BY-NC-SA 4.0 |
| ECAPA-TDNN | score (speaker similarity) | [speechbrain/spkrec-ecapa-voxceleb](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) | Apache-2.0 |
| WavLM-base-plus-SV | score (kept in `scores.json`, skipped with `--no-wavlm`) | [microsoft/wavlm-base-plus-sv](https://huggingface.co/microsoft/wavlm-base-plus-sv) | CC BY-SA 3.0 |
| UTMOS22 | score, only with `--utmos` | [tarepan/SpeechMOS](https://github.com/tarepan/SpeechMOS) | MIT (repository) |

Licences as published by each project, read on 12 December 2026. They can change, so check the source. Silero and UTMOS are loaded with `torch.hub` and RE-USE from its Hugging Face repository: these also download and run the authors' code.
