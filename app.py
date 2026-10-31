"""Audio Denoiser Explorer — web server

Stack
-----
FastAPI   Lightweight async Python web framework. Handles HTTP routing,
          request/response lifecycle, and file uploads. Chosen over Flask
          because it is async-native (built on Starlette/ASGI) and has
          built-in support for typed request bodies and file uploads via
          Pydantic.

StaticFiles  FastAPI/Starlette middleware that serves the contents of a
             directory (here: static/) directly over HTTP with correct
             MIME types. Needed so the browser can fetch audio files and
             any future CSS/JS assets by URL.

Jinja2Templates  Server-side HTML rendering. The template (index.html)
                 receives Python dicts and renders them into HTML at
                 request time. Jinja2 is the same engine used by Flask and
                 Django; FastAPI integrates it via the Starlette adapter.

uvicorn   ASGI server that runs the FastAPI app. Started directly when the
          script is executed as __main__ (dev mode, bound to 127.0.0.1 by
          default; pass --host 0.0.0.0 to expose it on the network).
          In production one would call `uvicorn app:app` from the shell.

Routes
------
GET  /         Scans static/audio/, groups files by base name, renders the
               explorer UI via index.html.
POST /denoise  Placeholder upload endpoint: saves the uploaded file and
               echoes back a stub "denoised" copy. Denoising logic will be
               wired in here once the src/denoise_*.py scripts are
               integrated.
"""

import argparse
import json
import shutil
from pathlib import Path

import soundfile as sf
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

# Resolve everything from this file's location so the server works no
# matter which directory it is started from.
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
AUDIO_DIR = STATIC_DIR / "audio"
SCORES_FILE = AUDIO_DIR / "scores.json"  # written by src/score.py
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac"}
NATIVE = "-native"  # {base}_noisy_{method}-native.wav: model output at its own rate
EXTERNAL = "_ext-"  # {base}_ext-{tag}.wav: third-party output, not produced by our tools

app = FastAPI()

# Serve everything under static/ at the /static URL prefix.
# Audio files placed in static/audio/ become accessible as
# /static/audio/<filename> — the URLs used by the browser audio player
# and WaveSurfer.
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Bind the Jinja2 template directory. TemplateResponse renders
# templates/index.html with a context dict at request time.
templates = Jinja2Templates(directory=BASE_DIR / "templates")

# Denoisers in src/, in display order. A file may also be the output of a
# chain of them, e.g. specsub run on the wiener output gives
# {base}_noisy_wiener_specsub.wav, shown as method "wiener_specsub".
PROCESSORS = ["wiener", "specsub", "silero", "deepfilternet",
              "clearvoice", "sidon", "reuse", "reusebwe"]

# Model size in millions of parameters, counted from the weights we run
# (Sidon: feature extractor 199M + vocoder 52M).
PARAMS_M = {"wiener": 0, "specsub": 0, "silero": 13.6, "deepfilternet": 2.14,
            "clearvoice": 55.3, "sidon": 251, "reuse": 9.6, "reusebwe": 9.6}


def method_sort_key(method: str) -> tuple:
    """Order single methods by PROCESSORS, then chains by length and steps."""
    steps = method.split("_")
    return (len(steps), [PROCESSORS.index(s) for s in steps])


def method_params(method: str) -> float | None:
    """Params of a method or chain (sum of its steps), None if unknown."""
    sizes = [PARAMS_M.get(s) for s in method.split("_")]
    return None if None in sizes else sum(sizes)


def parse_chain(chain: str) -> str | None:
    """Return chain if every '_'-separated step is a known processor."""
    steps = chain.split("_")
    return chain if all(s in PROCESSORS for s in steps) else None


def sample_rate(path: Path) -> int | None:
    try:
        return sf.info(str(path)).samplerate
    except Exception:  # unreadable or unsupported container
        return None


def get_audio_files():
    """Scan static/audio/ and return a grouped structure for the template.

    Naming convention expected on disk:
        {base}_noisy.{ext}              — original noisy recording
        {base}_ext-{tag}.{ext}          — external output tagged {tag}: a third-party
                                          result to compare against, not produced
                                          by our tools, kept apart from methods
        {base}_denoised.{ext}           — older name, same as tag "denoised"
        {base}_noisy_{method}.wav       — output of src/denoise_{method}.py,
                                          at the noisy file's sample rate
        {base}_noisy_{method}-native.wav — same output at the model's own rate,
                                          only when that rate differs
        {base}_noisy_{m1}_{m2}.wav      — m2 applied to the output of m1

    Returns
    -------
    dict[str, dict]  keyed by base name, sorted alphabetically.
        {
          "call_01": {
              "noisy":     "/static/audio/call_01_noisy.mp3",
              "sr":        8000,   # noisy file's rate: display rate of the group
              "external":  {"denoised": "/static/audio/call_01_denoised.mp3", ...},
              "native":    {"silero": {"url": ".../call_01_noisy_silero-native.wav",
                                       "sr": 32000}, ...},
              "methods": {
                  "wiener":         "/static/audio/call_01_noisy_wiener.wav",
                  "wiener_specsub": "/static/audio/call_01_noisy_wiener_specsub.wav",
                  ...
              }
          },
          ...
        }
    Groups that have no noisy anchor are discarded (e.g. orphan method files),
    and so are files whose suffix names an unknown method.
    """
    groups = {}

    def group(base):
        return groups.setdefault(base, {"noisy": None, "sr": None, "external": {},
                                        "native": {}, "methods": {}})

    for f in sorted(AUDIO_DIR.iterdir()):
        if f.suffix.lower() not in AUDIO_EXTS:
            continue
        stem, url = f.stem, f"/static/audio/{f.name}"

        if stem.endswith("_noisy"):
            g = group(stem[: -len("_noisy")])
            g["noisy"], g["sr"] = url, sample_rate(f)
        elif stem.endswith("_denoised"):
            group(stem[: -len("_denoised")])["external"]["denoised"] = url
        elif EXTERNAL in stem:
            base, _, tag = stem.rpartition(EXTERNAL)
            group(base)["external"][tag] = url
        else:
            base, sep, chain = stem.rpartition("_noisy_")
            native = chain.endswith(NATIVE)
            method = parse_chain(chain.removesuffix(NATIVE)) if sep else None
            if method and native:
                group(base)["native"][method] = {"url": url, "sr": sample_rate(f)}
            elif method:
                group(base)["methods"][method] = url

    for g in groups.values():
        for key in ("methods", "native"):
            g[key] = dict(sorted(g[key].items(), key=lambda kv: method_sort_key(kv[0])))

    # Drop groups without a noisy anchor, sort by name
    return dict(sorted((k, v) for k, v in groups.items() if v["noisy"]))


def get_scores() -> dict:
    """{filename: {metric: value}} from src/score.py, or {} if not run yet."""
    try:
        return json.loads(SCORES_FILE.read_text())
    except (OSError, ValueError):
        return {}


@app.get("/")
async def read_root(request: Request):
    """Render the explorer UI.

    Context passed to the template:
      audio_groups  — full grouped structure from get_audio_files()
      all_methods   — ordered list of method names actually present on disk,
                      used to build the method-selector checkboxes.
      params        — {method: params in millions or None}
      scores        — quality scores per filename (may be empty)
      has_utmos     — show the UTMOS column only if some file has it
    """
    audio_groups = get_audio_files()
    present = {m for g in audio_groups.values() for m in g["methods"]}
    all_methods = sorted(present, key=method_sort_key)
    scores = get_scores()
    return templates.TemplateResponse("index.html", {
        "request": request,
        "audio_groups": audio_groups,
        "all_methods": all_methods,
        "params": {m: method_params(m) for m in all_methods},
        "scores": scores,
        "has_utmos": any("utmos" in s for s in scores.values()),
    })


@app.post("/denoise")
async def denoise_audio(file: UploadFile = File(...)):
    """Upload endpoint: placeholder, denoising not yet wired in.

    Saves the uploaded file to static/audio/ and returns a stub response
    pointing to a copy prefixed with 'denoised_'. The actual denoising
    pipeline (src/denoise_*.py) will replace the copy step here.

    Only the base name of the client-supplied filename is used, so a name
    like '../../app.py' cannot write outside static/audio/.
    """
    name = Path(file.filename or "").name
    if not name or Path(name).suffix.lower() not in AUDIO_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Expected an audio file ({', '.join(sorted(AUDIO_EXTS))})",
        )

    upload_path = AUDIO_DIR / name
    with open(upload_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    denoised_path = AUDIO_DIR / f"denoised_{name}"
    shutil.copyfile(upload_path, denoised_path)
    return {
        "original": f"/static/audio/{upload_path.name}",
        "denoised": f"/static/audio/{denoised_path.name}",
    }


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description="Audio Denoiser Explorer")
    parser.add_argument("--host", default="127.0.0.1",
                        help="Bind address (default 127.0.0.1; 0.0.0.0 exposes it on the network)")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)
