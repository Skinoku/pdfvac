"""Command line: python -m pdfedit clearscan scan.pdf [-o out.pdf]"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pymupdf

from .arrange import parse_pages
from .clearscan import Options, convert


def _jobs(value: str) -> int:
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("can't be negative")
    return n


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="pdfedit", description="Editable PDFs from scans")
    sub = p.add_subparsers(dest="cmd", required=True)
    cs = sub.add_parser("clearscan", help="scanned PDF/image -> PDF with real, editable text and images")
    cs.add_argument("input", type=Path)
    cs.add_argument("-o", "--output", type=Path)
    cs.add_argument("-l", "--lang", default="ita+eng", help="Tesseract languages (default: ita+eng)")
    cs.add_argument("-j", "--jobs", type=_jobs, help="parallel pages (default: all cores, fewer when memory is short)")
    cs.add_argument("--pages", help="e.g. 1-3,7 (default: all)")
    cs.add_argument("--background", choices=["auto", "keep", "none"], default="auto",
                    help="auto: plain paper is dropped, textured/coloured paper kept as an image")
    cs.add_argument("--handwriting", choices=["image", "text"], default="image",
                    help="image: words no font matches (handwriting) stay as scanned; text: OCR them too")
    cs.add_argument("--fonts", choices=["match", "recreate"], default="match",
                    help="match: use the installed fonts, recreating only the missing ones; "
                         "recreate: always build the fonts from the scan")
    cs.add_argument("--no-deskew", action="store_true")
    cs.add_argument("--no-rotate", action="store_true")
    cs.add_argument("--force", action="store_true", help="also convert pages that already contain text")
    ed = sub.add_parser("edit", help="open the PDF editor")
    ed.add_argument("input", type=Path, nargs="?")
    args = p.parse_args(argv)
    if args.cmd == "edit":
        from .editor.app import main as editor
        return editor([str(args.input)] if args.input else [])

    dst = args.output or args.input.with_name(f"{args.input.stem}_editable.pdf")
    if dst.resolve() == args.input.resolve():
        p.error("output would overwrite the input")
    opts = Options(lang=args.lang, background=args.background, handwriting=args.handwriting, fonts=args.fonts,
                   deskew=not args.no_deskew, rotate=not args.no_rotate, force=args.force, jobs=args.jobs)
    try:
        with pymupdf.open(args.input) as doc:
            locked, count = doc.needs_pass, len(doc)
    except RuntimeError as e:  # missing or damaged
        print(f"error: {e}", file=sys.stderr)
        return 1
    if locked:
        print(f"error: {args.input} is password protected", file=sys.stderr)
        return 1
    pages = None
    if args.pages:
        try:
            pages = parse_pages(args.pages, count)
        except ValueError:
            p.error(f"--pages {args.pages}: use numbers from 1 to {count}, e.g. 1-3,7")
    t0 = time.monotonic()

    def progress(done: int, total: int) -> None:
        print(f"\r{done}/{total} pages", end="", file=sys.stderr, flush=True)

    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        stats = convert(args.input, dst, opts, pages, progress)
    except (RuntimeError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"\n{dst}: {stats['converted']} pages converted, {stats['copied']} copied unchanged, "
          f"{stats['recreated']} fonts recreated from the scan ({time.monotonic() - t0:.1f}s)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
