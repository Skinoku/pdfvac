"""Command line: python -m pdfedit clearscan scan.pdf [-o out.pdf]"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .clearscan import Options, convert
from .ocr import OcrError


def _pages(spec: str | None) -> list[int] | None:
    if not spec:
        return None
    out: list[int] = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += range(int(a) - 1, int(b or a))
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="pdfedit", description="Editable PDFs from scans")
    sub = p.add_subparsers(dest="cmd", required=True)
    cs = sub.add_parser("clearscan", help="scanned PDF/image -> PDF with real, editable text and images")
    cs.add_argument("input", type=Path)
    cs.add_argument("-o", "--output", type=Path)
    cs.add_argument("-l", "--lang", default="ita+eng", help="Tesseract languages (default: ita+eng)")
    cs.add_argument("-j", "--jobs", type=int, help="parallel pages (default: all cores, fewer when memory is short)")
    cs.add_argument("--pages", help="e.g. 1-3,7 (default: all)")
    cs.add_argument("--background", choices=["auto", "keep", "none"], default="auto",
                    help="auto: plain paper is dropped, textured/coloured paper kept as an image")
    cs.add_argument("--handwriting", choices=["image", "text"], default="image",
                    help="image: words no font matches (handwriting) stay as scanned; text: OCR them too")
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
    opts = Options(lang=args.lang, background=args.background, handwriting=args.handwriting,
                   deskew=not args.no_deskew, rotate=not args.no_rotate, force=args.force, jobs=args.jobs)
    t0 = time.monotonic()

    def progress(done: int, total: int) -> None:
        print(f"\r{done}/{total} pages", end="", file=sys.stderr, flush=True)

    try:
        stats = convert(args.input, dst, opts, _pages(args.pages), progress)
    except OcrError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"\n{dst}: {stats['converted']} pages converted, {stats['copied']} copied unchanged, "
          f"{stats['recreated']} fonts recreated from the scan ({time.monotonic() - t0:.1f}s)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
