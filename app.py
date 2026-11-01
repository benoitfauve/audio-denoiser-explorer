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

Sources
-------
examples   examples/: the committed demo set, open-licence recordings with
           every method's output.
local      static/audio/ by default, or any folder typed in the menu
           (?dir=...): your own recordings.
upload     static/audio/uploads/: recordings added from the page, listed
           under the upload form.

Routes
------
GET  /?source=examples|local  Scans the source folder, groups files by base
               name, renders the explorer UI via index.html.
GET  /?source=upload  The upload form, then the uploaded recordings.
POST /upload   Saves a recording as static/audio/uploads/{name}_noisy.{ext}, queues
               a job: the chosen src/denoise_*.py scripts, each in its own
               env, then src/score.py. One job runs at a time.
GET  /jobs/{id}  Progress of an upload job, polled by the page.
GET  /methods  Which denoisers can run on this machine, and why not.
GET  /browse   Subfolders of a folder, for the local folder picker.
"""

import argparse
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import quote

import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

# Resolve everything from this file's location so the server works no
# matter which directory it is started from.
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
AUDIO_DIR = STATIC_DIR / "audio"
EXAMPLES_DIR = BASE_DIR / "examples"
SCORES = "scores.json"  # in each source folder, written by src/score.py
# source name: (folder, URL prefix the server mounts it at)
UPLOAD_DIR = AUDIO_DIR / "uploads"
SOURCES = {
    "examples": (EXAMPLES_DIR, "/examples"),
    "local": (AUDIO_DIR, "/static/audio"),
    "upload": (UPLOAD_DIR, "/static/audio/uploads"),
}
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac"}
NATIVE = "-native"  # {base}_noisy_{method}-native.wav: model output at its own rate
EXTERNAL = "_ext-"  # {base}_ext-{tag}.wav: third-party output, not produced by our tools

app = FastAPI()

# Serve everything under static/ at the /static URL prefix.
# Audio files placed in static/audio/ become accessible as
# /static/audio/<filename> — the URLs used by the browser audio player
# and WaveSurfer.
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/examples", StaticFiles(directory=EXAMPLES_DIR), name="examples")

# Bind the Jinja2 template directory. TemplateResponse renders
# templates/index.html with a context dict at request time.
templates = Jinja2Templates(directory=BASE_DIR / "templates")

# Denoisers in src/, in display order. A file may also be the output of a
# chain of them, e.g. specsub run on the wiener output gives
# {base}_noisy_wiener_specsub.wav, shown as method "wiener_specsub".
PROCESSORS = [
    "wiener",
    "specsub",
    "silero",
    "deepfilternet",
    "clearvoice",
    "sidon",
    "reuse",
    "reusebwe",
]

# Upload: denoisers offered, each as a step chain run in order.
UPLOAD_METHODS = [
    "wiener",
    "specsub",
    "wiener_specsub",
    "silero",
    "deepfilternet",
    "clearvoice",
    "sidon",
    "reuse",
]
CLEARVOICE_PY = BASE_DIR / "envs" / "clearvoice" / ".venv" / "bin" / "python"

# Model size in millions of parameters, counted from the weights we run
# (Sidon: feature extractor 199M + vocoder 52M).
PARAMS_M = {
    "wiener": 0,
    "specsub": 0,
    "silero": 13.6,
    "deepfilternet": 2.14,
    "clearvoice": 55.3,
    "sidon": 251,
    "reuse": 9.6,
    "reusebwe": 9.6,
}


def method_sort_key(method: str) -> tuple:
    """Order single methods by PROCESSORS, then chains by length and steps."""
    steps = method.split("_")
    return (len(steps), [PROCESSORS.index(s) for s in steps])


def method_params(method: str) -> float | None:
    """Params of a method or chain (sum of its steps), None if unknown."""
    sizes = [PARAMS_M.get(s) for s in method.split("_")]
    known = [s for s in sizes if s is not None]
    return sum(known) if len(known) == len(sizes) else None


def parse_chain(chain: str) -> str | None:
    """Return chain if every '_'-separated step is a known processor."""
    steps = chain.split("_")
    return chain if all(s in PROCESSORS for s in steps) else None


def sample_rate(path: Path) -> int | None:
    try:
        return sf.info(str(path)).samplerate
    except Exception:  # pylint: disable=broad-exception-caught  # any unreadable container
        return None


def get_audio_files(folder: Path, prefix: str):
    """Scan folder and return a grouped structure for the template.

    URLs are {prefix}/{filename}.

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
    groups: dict[str, dict] = {}

    def group(base):
        return groups.setdefault(
            base, {"noisy": None, "sr": None, "external": {}, "native": {}, "methods": {}}
        )

    for f in sorted(folder.iterdir()):
        if f.suffix.lower() not in AUDIO_EXTS:
            continue
        stem, url = f.stem, f"{prefix}/{f.name}"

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


def get_scores(folder: Path) -> dict:
    """{filename: {metric: value}} from src/score.py, or {} if not run yet."""
    try:
        return json.loads((folder / SCORES).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def page_context(source: str, prefix: str, folder: Path | None = None, local_dir: str = "") -> dict:
    """Template context for one source (folder: overrides the source's folder).

    source        — "examples", "local" or "upload", selected in the folder menu
    local_dir     — the folder typed in the menu for "local", "" for the default
    folder_error  — set when that folder does not exist
    audio_groups  — full grouped structure from get_audio_files()
    all_methods   — ordered list of method names actually present on disk,
                    used to build the method-selector checkboxes.
    params        — {method: params in millions or None}
    scores        — quality scores per filename (may be empty)
    has_utmos     — show the UTMOS column only if some file has it
    """
    folder = folder or SOURCES[source][0]
    found = folder.is_dir()
    audio_groups = get_audio_files(folder, prefix) if found else {}
    present = {m for g in audio_groups.values() for m in g["methods"]}
    all_methods = sorted(present, key=method_sort_key)
    scores = get_scores(folder)
    return {
        "source": source,
        "local_dir": local_dir,
        "folder_path": str(folder.resolve()),
        "folder_error": None if found else f"Folder not found: {folder}",
        "audio_groups": audio_groups,
        "all_methods": all_methods,
        "params": {m: method_params(m) for m in all_methods},
        "scores": scores,
        "has_utmos": any("utmos" in s for s in scores.values()),
    }


@app.get("/")
async def read_root(
    request: Request, source: str = "examples", local_dir: str = Query("", alias="dir")
):
    """Render the mode picked in the folder menu: a source's recordings, or the upload form.

    For "local", ?dir= picks another folder than static/audio/: absolute, ~, or
    relative to the repository. Its files are served by /folder/.
    """
    if source not in SOURCES:
        raise HTTPException(
            status_code=404, detail=f"Unknown source, expected one of {list(SOURCES)}"
        )
    folder, prefix = SOURCES[source]
    local_dir = local_dir.strip()
    if source == "local" and local_dir:
        picked = resolve_folder(local_dir)
        if picked != folder.resolve():
            folder, prefix = picked, "/folder" + quote(picked.as_posix())
    ctx = page_context(source, prefix, folder=folder, local_dir=local_dir)
    return templates.TemplateResponse(request, "index.html", ctx)


def resolve_folder(raw: str) -> Path:
    """A folder typed or browsed in the page: absolute, ~, or relative to the repository."""
    picked = Path(raw.strip()).expanduser()
    return (picked if picked.is_absolute() else BASE_DIR / picked).resolve()


def count_recordings(folder: Path) -> int:
    return sum(1 for f in folder.glob("*_noisy.*") if f.suffix.lower() in AUDIO_EXTS)


@app.get("/browse")
async def browse(path: str = ""):
    """Folder picker: a folder's subfolders, each with its number of {name}_noisy recordings."""
    folder = resolve_folder(path) if path.strip() else AUDIO_DIR.resolve()
    if not folder.is_dir():
        raise HTTPException(status_code=404, detail=f"Folder not found: {folder}")
    try:
        subs = sorted(
            (d for d in folder.iterdir() if d.is_dir() and not d.name.startswith(".")),
            key=lambda d: d.name.lower(),
        )
        dirs = []
        for d in subs:
            try:
                dirs.append({"name": d.name, "recordings": count_recordings(d)})
            except OSError:  # unreadable subfolder: listed, not counted
                dirs.append({"name": d.name, "recordings": None})
    except OSError as e:
        raise HTTPException(status_code=403, detail=f"Cannot read {folder}: {e.strerror}") from None
    return {
        "path": str(folder),
        "parent": str(folder.parent) if folder.parent != folder else None,
        "recordings": count_recordings(folder),
        "dirs": dirs,
    }


@app.get("/folder/{path:path}")
async def folder_file(path: str):
    """An audio file from a folder typed in the menu. Audio files only, nothing else."""
    f = Path("/" + path)
    if f.suffix.lower() not in AUDIO_EXTS or not f.is_file():
        raise HTTPException(status_code=404, detail="Not an audio file")
    return FileResponse(f)


def step_missing(step: str) -> str | None:
    """Why a denoiser cannot run here, None if it can. Checks imports, not the models."""
    needs = {"silero": "torch", "deepfilternet": "df", "sidon": "transformers"}
    if step == "clearvoice" and not CLEARVOICE_PY.exists():
        return "needs envs/clearvoice: uv sync --project envs/clearvoice"
    if step == "reuse":
        return "CUDA server only, see envs/denoiser-reuse.md"
    if step in needs and importlib.util.find_spec(needs[step]) is None:
        return "needs the ml extra: uv sync --extra ml"
    return None


def method_missing(method: str) -> str | None:
    return next((r for r in map(step_missing, method.split("_")) if r), None)


def scoring_missing() -> str | None:
    if importlib.util.find_spec("speechbrain") is None:
        return "scoring needs the ml extra: uv sync --extra ml"
    return None


@app.get("/methods")
async def list_methods():
    """{method: None if it can run here, else the reason}, in UPLOAD_METHODS order."""
    return {"methods": {m: method_missing(m) for m in UPLOAD_METHODS}, "scoring": scoring_missing()}


# Upload jobs, kept in memory: {job id: status dict}. One worker, so two jobs
# never compete for the CPU or GPU.
jobs: dict[str, dict] = {}
jobs_lock = threading.Lock()
worker = ThreadPoolExecutor(max_workers=1)


def clean_name(raw: str) -> str:
    """Base name for {name}_noisy.{ext}: letters, digits, '-', '_' only."""
    name = re.sub(r"[^A-Za-z0-9_-]+", "-", raw).strip("-_")
    name = name.removesuffix("_noisy")
    if not name or "_noisy" in name or "_ext-" in name:
        raise HTTPException(status_code=400, detail=f"Invalid recording name: {raw!r}")
    return name


def run_step(step: dict, cmd: list[str]):
    """Run one command for a job step, record its state, time and error."""
    with jobs_lock:
        step["state"] = "running"
    t0 = time.time()
    res = subprocess.run(cmd, cwd=BASE_DIR, capture_output=True, text=True, check=False)
    with jobs_lock:
        step["seconds"] = round(time.time() - t0, 1)
        step["state"] = "done" if res.returncode == 0 else "failed"
        if res.returncode:
            step["error"] = (res.stderr or res.stdout).strip().splitlines()[-1:]


def run_job(job: dict, noisy: Path):
    """Run each method (its steps in order, on the previous step's output), then score."""
    with jobs_lock:
        job["state"] = "running"
    for step in job["steps"]:
        if step["label"] == "score":
            cmd = [
                sys.executable,
                "-W",
                "ignore",
                "src/score.py",
                str(UPLOAD_DIR),
                "--only-missing",
            ]
            run_step(step, cmd)
            continue
        src = noisy
        for s in step["label"].split("_"):
            py = str(CLEARVOICE_PY) if s == "clearvoice" else sys.executable
            run_step(step, [py, "-W", "ignore", f"src/denoise_{s}.py", str(src)])
            if step["state"] == "failed":
                break
            src = src.parent / f"{src.stem}_{s}.wav"
    with jobs_lock:
        failed = any(s["state"] == "failed" for s in job["steps"])
        job["state"] = "failed" if failed else "done"


@app.post("/upload")
async def upload(file: UploadFile = File(...), name: str = Form(""), methods: list[str] = Form([])):
    """Save a recording to static/audio/uploads/{name}_noisy.{ext} and queue its denoising.

    The name comes from the form (default: the file's stem) and is reduced to
    [A-Za-z0-9_-], so it cannot point outside static/audio/uploads/. An
    existing name is refused rather than overwritten.
    """
    ext = Path(file.filename or "").suffix.lower()
    if ext not in AUDIO_EXTS:
        raise HTTPException(
            status_code=400, detail=f"Expected an audio file ({', '.join(sorted(AUDIO_EXTS))})"
        )
    base = clean_name(name or Path(file.filename or "").stem)
    if any(UPLOAD_DIR.glob(f"{base}_noisy.*")):
        raise HTTPException(
            status_code=409, detail=f"{base} already exists in static/audio/uploads/"
        )
    unknown = [m for m in methods if m not in UPLOAD_METHODS]
    unavailable = [m for m in methods if m in UPLOAD_METHODS and method_missing(m)]
    if unknown or unavailable:
        raise HTTPException(
            status_code=400, detail=f"Cannot run here: {', '.join(unknown + unavailable)}"
        )

    noisy = UPLOAD_DIR / f"{base}_noisy{ext}"
    with open(noisy, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    try:
        import librosa  # falls back to audioread for containers soundfile cannot open

        librosa.get_duration(path=str(noisy))
    except Exception:  # any decoder error means the file is unusable
        noisy.unlink()
        raise HTTPException(status_code=400, detail="Could not read the audio file") from None

    steps = [m for m in UPLOAD_METHODS if m in methods]
    if steps and not scoring_missing():
        steps.append("score")
    job: dict[str, Any] = {
        "id": uuid.uuid4().hex[:12],
        "name": base,
        "state": "queued",
        "steps": [{"label": s, "state": "pending"} for s in steps],
    }
    with jobs_lock:
        jobs[job["id"]] = job
    worker.submit(run_job, job, noisy)
    return job


@app.get("/jobs/{job_id}")
async def job_status(job_id: str):
    with jobs_lock:
        if job_id not in jobs:
            raise HTTPException(status_code=404, detail="Unknown job")
        return json.loads(json.dumps(jobs[job_id]))  # a copy, taken under the lock


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description="Audio Denoiser Explorer")
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind address (default 127.0.0.1; 0.0.0.0 exposes it on the network)",
    )
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)
