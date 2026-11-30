"""Write one image per Plotly and Bokeh face of the sample gallery.

No test looks at a picture of a Plotly or Bokeh figure: those backends draw
in a browser.  This script draws the gallery of the bundled sample for one
backend at a time, then takes a screenshot of each panel with a headless
Chrome or Chromium, so a person can look at every face:

    uv run python scripts/render_face_images.py --output /tmp/faces
    uv run python scripts/render_face_images.py --output /tmp/faces \\
        --backend plotly --size 1100x650 --size 700x500

The images land in ``<output>/<backend>/<size>/<face>.png``, next to the
panel HTML files in ``<output>/<backend>/``.  The panels load plotly.js and
BokehJS from their CDNs, so the browser needs a network connection.  Without
a browser the script writes the HTML files only and says so.

The Plotly gallery takes about 40 s and 1.5 GB of memory.  The script draws
the backends one after the other, never both at once, each in a child
process whose address space is capped (``--memory-limit``, 8 GB by default;
POSIX only).  Do not run the whole script under ``prlimit``: the browser
reserves more address space than that and fails to start under the cap.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

BACKENDS = ("plotly", "bokeh")
BROWSERS = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser")


def _size(text: str) -> tuple[int, int]:
    width, _, height = text.partition("x")
    try:
        return int(width), int(height)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"size {text!r} is not WIDTHxHEIGHT, such as 1100x650"
        ) from None


def _find_browser(name: str | None) -> str | None:
    if name:
        return shutil.which(name) or name
    return next((path for b in BROWSERS if (path := shutil.which(b))), None)


def _screenshot(browser: str, page: Path, image: Path, size: tuple[int, int]) -> bool:
    """Take a screenshot of *page* into *image*; return whether it worked."""
    width, height = size
    command = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        f"--window-size={width},{height}",
        "--virtual-time-budget=10000",
        f"--screenshot={image}",
        page.resolve().as_uri(),
    ]
    try:
        subprocess.run(command, capture_output=True, timeout=120, check=False)
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"  {page.name}: the browser failed: {e}", file=sys.stderr)
        return False
    return image.exists()


def _draw_gallery(backend: str, folder: Path) -> None:
    """Draw the sample gallery for *backend* into *folder* (run in a child)."""
    import matplotlib

    matplotlib.use("Agg")

    from ob_analytics import Pipeline, sample_csv_path
    from ob_analytics.visualization.gallery import generate_gallery

    result = Pipeline().run(sample_csv_path())
    generate_gallery(result, folder, backends=[backend])


def _cap_memory(limit: int) -> None:
    """Cap this process's address space at *limit* bytes, where POSIX allows it."""
    try:
        import resource
    except ImportError:  # Windows has no address-space limit
        return
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True, help="output folder")
    parser.add_argument(
        "--backend",
        action="append",
        choices=BACKENDS,
        help="a backend to draw (repeat for more; default: plotly and bokeh)",
    )
    parser.add_argument(
        "--size",
        action="append",
        type=_size,
        help="a window size WIDTHxHEIGHT (repeat for more; default: 1100x650)",
    )
    parser.add_argument(
        "--browser", help="the Chrome or Chromium command (default: found on PATH)"
    )
    parser.add_argument(
        "--only",
        action="append",
        help="draw images only for faces whose file name holds this text "
        "(repeat for more; the gallery is still drawn in full)",
    )
    parser.add_argument(
        "--memory-limit",
        type=float,
        default=8.0,
        help="address-space cap of each gallery process, in GB (default: 8)",
    )
    parser.add_argument(
        "--skip-gallery",
        action="store_true",
        help="take images of the HTML files already in --output",
    )
    parser.add_argument("--draw-one", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.draw_one:  # the child process of one backend
        _cap_memory(int(args.memory_limit * 1e9))
        _draw_gallery(args.draw_one[0], Path(args.draw_one[1]))
        return 0
    backends = args.backend or list(BACKENDS)
    sizes = args.size or [(1100, 650)]

    browser = _find_browser(args.browser)
    if browser is None:
        print("No Chrome or Chromium found: writing the HTML files only.")

    for backend in backends:
        folder = args.output / backend
        if not args.skip_gallery:
            print(f"Drawing the {backend} gallery into {folder}")
            command = [sys.executable, __file__, "--draw-one", backend, str(folder)]
            command += [
                "--output",
                str(folder),
                "--memory-limit",
                str(args.memory_limit),
            ]
            if subprocess.run(command, check=False).returncode:
                print(f"The {backend} gallery failed", file=sys.stderr)
                return 1
        pages = sorted((folder / backend).glob("*.html"))
        if browser is None:
            continue
        for width, height in sizes:
            shots = folder / f"{width}x{height}"
            shots.mkdir(parents=True, exist_ok=True)
            for page in pages:
                if args.only and not any(text in page.stem for text in args.only):
                    continue
                image = shots / f"{page.stem}.png"
                image.unlink(missing_ok=True)
                if _screenshot(browser, page, image, (width, height)):
                    print(f"  {image}")
                else:
                    print(f"  {page.name}: no image", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
