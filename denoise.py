"""Run several denoisers on a recording, a folder or a list of files, then score the folder.

Each method is its script in src/, run in its own env, as the web app does.
Results go next to each recording: {name}_noisy_{method}.wav and scores.json.

Usage:
    uv run python denoise.py --list                   # methods that can run on this machine
    uv run python denoise.py folder/                  # all of them on every {name}_noisy file
    uv run python denoise.py folder/ --methods wiener deepfilternet
    uv run python denoise.py a_noisy.wav --methods wiener_specsub    # specsub on the wiener output
    uv run python denoise.py files.lst --force        # redo outputs that already exist
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from app import (
    AUDIO_EXTS,
    BASE_DIR,
    CLEARVOICE_PY,
    SCORES,
    UPLOAD_METHODS,
    method_missing,
    scoring_missing,
)


def find_recordings(source: Path) -> list[Path]:
    """The {name}_noisy files of a folder, the lines of a .lst file, or the file itself."""
    if source.is_dir():
        files = sorted(
            f
            for f in source.iterdir()
            if f.stem.endswith("_noisy") and f.suffix.lower() in AUDIO_EXTS
        )
        if not files:
            raise SystemExit(f"[FAIL] no {{name}}_noisy recording in {source}")
    elif source.suffix.lower() == ".lst":
        lines = source.read_text(encoding="utf-8").splitlines() if source.is_file() else []
        files = [Path(line.strip()) for line in lines if line.strip()]
    else:
        files = [source]
    missing = [str(f) for f in files if not f.is_file()]
    if missing or not files:
        raise SystemExit(f"[FAIL] not found: {', '.join(missing) or source}")
    return [f.resolve() for f in files]


def run(script: str, *args: str, python: str = sys.executable) -> bool:
    """Run a script of src/, its output shown as it goes. True if it succeeded."""
    cmd = [python, "-W", "ignore", str(BASE_DIR / "src" / script), *args]
    return subprocess.run(cmd, check=False).returncode == 0


def run_method(method: str, recordings: list[Path], force: bool) -> tuple[list[Path], bool]:
    """Run a method, or a chain such as wiener_specsub, on every recording.

    The files go to the script as one .lst, so the model is loaded once.
    Returns the files written and whether every step succeeded.
    """
    written: list[Path] = []
    sources = recordings
    for step in method.split("_"):
        outputs = [f.with_name(f"{f.stem}_{step}.wav") for f in sources]
        todo = [(f, out) for f, out in zip(sources, outputs) if force or not out.exists()]
        if todo:
            python = str(CLEARVOICE_PY) if step == "clearvoice" else sys.executable
            with tempfile.TemporaryDirectory() as tmp:
                lst = Path(tmp) / "todo.lst"
                lst.write_text("\n".join(str(f) for f, _ in todo), encoding="utf-8")
                ok = run(f"denoise_{step}.py", str(lst), python=python)
            if not ok:
                return written, False
            written += [out for _, out in todo]
        sources = outputs
    return written, True


def score(folder: Path, redone: list[Path]) -> bool:
    """Score the new files of a folder. Scores of files just written again are dropped first."""
    path = folder / SCORES
    if path.exists():
        scores = json.loads(path.read_text(encoding="utf-8"))
        for out in redone:
            scores.pop(out.name, None)
            scores.pop(f"{out.stem}-native.wav", None)
        path.write_text(json.dumps(scores, indent=1, sort_keys=True), encoding="utf-8")
    return run("score.py", str(folder), "--only-missing")


def main():
    parser = argparse.ArgumentParser(description="Run several denoisers, then score the results")
    parser.add_argument("source", nargs="?", type=Path, help="Recording, folder, or .lst file")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=UPLOAD_METHODS,
        metavar="METHOD",
        help="default: all that can run here (see --list)",
    )
    parser.add_argument("--list", action="store_true", help="Show the methods and exit")
    parser.add_argument("--force", action="store_true", help="Redo outputs that already exist")
    parser.add_argument("--no-score", action="store_true", help="Do not score the folder")
    args = parser.parse_args()

    unavailable = {m: why for m in UPLOAD_METHODS if (why := method_missing(m))}
    if args.list:
        for method in UPLOAD_METHODS:
            print(f"{method:16s} {unavailable.get(method, 'ready')}")
        return
    if args.source is None:
        parser.error("a recording, a folder or a .lst file is needed")
    refused = [f"{m}: {unavailable[m]}" for m in args.methods or [] if m in unavailable]
    if refused:
        raise SystemExit(f"[FAIL] cannot run here: {'; '.join(refused)}")

    methods = args.methods or [m for m in UPLOAD_METHODS if m not in unavailable]
    recordings = find_recordings(args.source)
    print(f"{len(recordings)} recording(s), methods: {', '.join(methods)}", flush=True)

    written: list[Path] = []
    results: dict[str, bool] = {}
    for method in methods:
        print(f"\n== {method}", flush=True)
        outputs, results[method] = run_method(method, recordings, args.force)
        written += outputs
        if results[method] and not outputs:
            print("already done (--force to redo)")

    if not args.no_score:
        if not args.source.is_dir():
            print("\nNo scores: they are computed per folder, with src/score.py <folder>")
        elif why := scoring_missing():
            print(f"\nNo scores: {why}")
        else:
            print("\n== scores", flush=True)
            results["scores"] = score(args.source, written)

    print()
    for name, ok in results.items():
        print(f"{'[OK]  ' if ok else '[FAIL]'} {name}")
    if not all(results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
