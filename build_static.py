"""Build the static version of the explorer: results only, no server needed.

Renders the same page as app.py for the recordings in examples/ and copies the
audio next to it. The folder can be put on any static host. It only shows
results: uploading and running the denoisers need the server (app.py).

Usage:
    uv run python build_static.py                # writes dist/
    uv run python build_static.py --out public
    python -m http.server -d dist 8001           # to look at it
"""

import argparse
import shutil
from pathlib import Path

from app import BASE_DIR, EXAMPLES_DIR, page_context, templates

MARKER = ".denoiser-static"  # marks a folder this script wrote, so it may replace it


def build(out: Path) -> int:
    """Write index.html and its audio to out, replacing a previous build. Returns the count."""
    if out.exists():
        if not (out / MARKER).is_file():
            raise SystemExit(f"[FAIL] {out} exists and is not a previous build, not touched")
        shutil.rmtree(out)

    # Relative URLs, so that the page also works under a sub-path
    context = page_context("examples", "examples", static_page=True)
    audio = out / "examples"
    audio.mkdir(parents=True)
    (out / MARKER).touch()
    (out / "index.html").write_text(
        templates.get_template("index.html").render(context), encoding="utf-8"
    )

    urls = []
    for group in context["audio_groups"].values():
        urls += [group["noisy"], *group["external"].values(), *group["methods"].values()]
        urls += [native["url"] for native in group["native"].values()]
    for url in urls:
        shutil.copy2(EXAMPLES_DIR / Path(url).name, audio)
    shutil.copy2(EXAMPLES_DIR / "README.md", audio)  # sources and licences travel with the audio
    return len(urls)


def main():
    parser = argparse.ArgumentParser(description="Build the static version of the explorer")
    parser.add_argument("--out", type=Path, default=BASE_DIR / "dist", help="default: dist/")
    args = parser.parse_args()
    count = build(args.out)
    print(f"[OK] {args.out / 'index.html'} and {count} audio files")


if __name__ == "__main__":
    main()
