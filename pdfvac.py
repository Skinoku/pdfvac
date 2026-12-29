#!/usr/bin/env python3
"""
pdfvac.py - OCR, cleanup and compression of PDFs (Linux).

Two modes:
  1) OCR (default): for scanned PDFs. Deskews, cleans, recognizes the text
     (Tesseract) and optimizes. Output: <name>_ocr.pdf
  2) --compress-only: for PDFs that already have text (e.g. made by a program).
     No OCR: rewrites the PDF with Ghostscript and, on request, merges/shrinks
     the fonts. Output: <name>_compressed.pdf (only created if smaller).

INSTALLATION (Manjaro / Arch)
    # system programs
    sudo pacman -S tesseract tesseract-data-ita tesseract-data-eng unpaper \
                   ghostscript pngquant poppler
    yay -S jbig2enc        # optional (AUR): JBIG2 compression of scans

    # Python environment
    python -m venv ~/venvs/pdfocr && source ~/venvs/pdfocr/bin/activate
    pip install ocrmypdf fonttools pillow      # pikepdf comes with ocrmypdf

    With pipx: pipx install ocrmypdf && pipx inject ocrmypdf fonttools pillow
    and run the script with pipx's Python:
    ~/.local/share/pipx/venvs/ocrmypdf/bin/python pdfvac.py scan.pdf

    What each mode needs:
      OCR                      ocrmypdf, tesseract (+ unpaper for --clean, ghostscript for --gs and --pdfa,
                               and always with ocrmypdf 16)
      --compress-only          ghostscript
      --dedup-font             + pikepdf
      --shrink-fonts           + pikepdf, fonttools, pillow, poppler (verification)

USAGE - OCR (scans)
    python pdfvac.py scan.pdf                        # -> scan_ocr.pdf
    python pdfvac.py scan.pdf -o out.pdf -l ita+eng  # output name and languages
    python pdfvac.py scan.pdf --clean                # + cleanup with unpaper
    python pdfvac.py scan.pdf --clean --remove-background   # colour scans
    python pdfvac.py scan.pdf --max-compress         # aggressive image compression
    python pdfvac.py scan.pdf --gs                   # + Ghostscript pass
    python pdfvac.py scan.pdf --pdfa                 # PDF/A output
    python pdfvac.py scan.pdf --redo-ocr             # PDF with text: redo only the OCR
    python pdfvac.py scan.pdf --force-ocr            # rasterize everything and redo the OCR
    python pdfvac.py folder/ -d output/ --clean      # every PDF in a folder
    Other options: -j N (processes), --no-deskew, --no-rotate.

USAGE - PDFs that already have text (no OCR)
    python pdfvac.py scan.pdf --compress-only        # -> scan_compressed.pdf
    python pdfvac.py scan.pdf --compress-only --preset printer   # image quality
    python pdfvac.py scan.pdf --dedup-font           # + merges identical fonts (safe)
    python pdfvac.py scan.pdf --shrink-fonts         # + shrinks the fonts (see notes)
    --dedup-font and --shrink-fonts turn on --compress-only by themselves;
    --shrink-fonts includes --dedup-font. --preset: screen, ebook (default),
    printer, prepress.

NOTES
    - --shrink-fonts strips hinting and unneeded tables from simple TrueType fonts
      and keeps only the glyphs in use: fine for reading and printing, but the text
      can no longer be edited with those fonts. The result replaces the file only
      if it is smaller and passes a verification (same text, no rendering errors,
      similar ink in every part of the page); otherwise the script falls back to
      --dedup-font. Look over the final PDF anyway.
    - --output is for a single file; with a folder use --outdir.
    - If the PDF is already optimized, --compress-only creates no file and says so.
    - The former names --solo-compressione and --font-aggressivo still work.
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import ocrmypdf
except ImportError:
    ocrmypdf = None  # only needed for OCR, not for --compress-only


# outputs of earlier runs; _compresso is the suffix that older versions used
OWN_SUFFIXES = ("_ocr", "_compressed", "_compresso")
OCR_OPTIONS = ("lang", "jobs", "clean", "remove_background", "no_deskew", "no_rotate", "max_compress", "gs", "pdfa",
               "force_ocr", "redo_ocr")


def warn_ignored(args, defaults: argparse.ArgumentParser) -> None:
    """Names the options that have no effect together with the others."""
    def given(*names: str) -> str:
        return ", ".join("--" + n.replace("_", "-") for n in names if getattr(args, n) != defaults.get_default(n))

    if args.output and args.outdir:
        print("[warning] --output already says where to write: ignoring --outdir.", file=sys.stderr)
    if args.compress_only:
        if names := given(*OCR_OPTIONS):
            print(f"[warning] no OCR in this mode: ignoring {names}.", file=sys.stderr)
        return
    if names := given("preset"):
        print(f"[warning] only for --compress-only: ignoring {names}.", file=sys.stderr)
    if args.redo_ocr and (names := given("clean", "remove_background")):
        print(f"[warning] --redo-ocr leaves the page images as they are: ignoring {names}.", file=sys.stderr)


def check_tools(clean: bool, ghostscript: bool) -> None:
    required = {"tesseract": "tesseract-ocr"}
    if ghostscript or getattr(ocrmypdf, "__version__", "").startswith("16."):  # 17 made it optional
        required["gs"] = "ghostscript"
    if clean:
        required["unpaper"] = "unpaper"
    missing = [pkg for tool, pkg in required.items() if not shutil.which(tool)]
    if missing:
        sys.exit("Missing packages: " + ", ".join(missing))
    if not shutil.which("jbig2"):
        print("[warning] jbig2enc not found: no JBIG2 compression, the file will be larger.", file=sys.stderr)
    if not shutil.which("pngquant"):
        print("[warning] pngquant not found: PNG optimization is limited.", file=sys.stderr)


def _staging(dst: Path) -> tempfile.TemporaryDirectory:
    """A private folder on the same file system as `dst`, so finished files can be moved into place."""
    return tempfile.TemporaryDirectory(prefix=".pdfvac-", dir=dst.resolve().parent)


def _publish(done: Path, dst: Path) -> None:
    """Moves a finished file to its place, keeping the permissions of the one it replaces."""
    dst = dst.resolve()
    if dst.exists():
        shutil.copymode(dst, done)
    done.replace(dst)


def warn_skipped(src: Path) -> None:
    """Says which pages ocrmypdf is going to leave alone because they have text."""
    try:
        from ocrmypdf.pdfinfo import PdfInfo
        pages = [page.has_text for page in PdfInfo(src).pages]
    except Exception:  # an unreadable file: the OCR reports it
        return
    if any(pages):
        print(f"    [warning] {sum(pages)} of {len(pages)} pages already have text and are left as they are: "
              "use --redo-ocr or --force-ocr to process them.", file=sys.stderr)


def process(src: Path, dst: Path, args) -> bool:
    mode = {"skip_text": True}
    if args.force_ocr:
        mode = {"force_ocr": True}
    elif args.redo_ocr:
        mode = {"redo_ocr": True}

    opts = dict(
        language=args.lang,
        deskew=not args.no_deskew,
        rotate_pages=not args.no_rotate,
        clean=args.clean,
        clean_final=args.clean,
        remove_background=args.remove_background,
        optimize=3 if args.max_compress else 1,
        output_type="pdfa" if args.pdfa else "pdf",
        progress_bar=True,
        **mode,
    )
    if args.jobs:
        opts["jobs"] = args.jobs
    # ocrmypdf refuses to alter the page image when it only replaces the text
    if args.redo_ocr:
        for k in ("clean", "clean_final", "deskew", "remove_background"):
            opts[k] = False

    print(f"\n>>> {src.name}", flush=True)
    if "skip_text" in mode:
        warn_skipped(src)
    # under its final name only once complete: the editor delivers what it finds, even after a crash
    try:
        with _staging(dst) as folder:
            partial = Path(folder, "ocr.pdf")
            ocrmypdf.ocr(src, partial, **opts)
            if args.gs:
                gs_pass(partial)
            _publish(partial, dst)
    except ocrmypdf.exceptions.ExitCodeException as e:
        print(f"    OCR error: {e}", file=sys.stderr)
        return False
    except NotImplementedError as e:  # --remove-background, in several ocrmypdf releases
        print(f"    Not supported by the installed ocrmypdf: {e}", file=sys.stderr)
        return False

    before, after = src.stat().st_size, dst.stat().st_size
    print(f"    {before/1e6:.2f} MB -> {after/1e6:.2f} MB ({(1 - after/before)*100:+.0f}% saved)")
    return True


FONT_KEYS = ("/FontFile", "/FontFile2", "/FontFile3")


def dedup_fonts(pdf) -> int:
    """Points embedded fonts that are byte for byte identical to the same stream."""
    import hashlib
    seen, n = {}, 0
    for obj in pdf.objects:
        if not isinstance(obj, __import__("pikepdf").Dictionary):
            continue
        for key in FONT_KEYS:
            if key in obj:
                stream = obj[key]
                h = (key, hashlib.sha256(stream.read_bytes()).hexdigest())
                if h in seen and seen[h].objgen != stream.objgen:
                    obj[key] = seen[h]
                    n += 1
                else:
                    seen.setdefault(h, stream)
    return n


def shrink_fonts(pdf) -> int:
    """Strips *simple* TrueType fonts of hinting, GSUB, names and the glyphs their cmap doesn't reach.
    Glyph IDs are kept. CID fonts are left alone: they refer to glyphs by ID, past the cmap."""
    import io
    import zlib
    import pikepdf
    from fontTools import subset
    from fontTools.ttLib import TTFont

    simple, others = set(), set()  # a deduplicated file can serve fonts of both kinds
    for obj in pdf.objects:
        if isinstance(obj, pikepdf.Dictionary) and "/FontDescriptor" in obj and "/FontFile2" in obj.FontDescriptor:
            kind = simple if obj.get("/Subtype") == "/TrueType" else others
            kind.add(obj.FontDescriptor.FontFile2.objgen)
    safe = simple - others

    done, n = set(), 0
    for obj in pdf.objects:
        if not (isinstance(obj, pikepdf.Dictionary) and "/FontFile2" in obj):
            continue
        stream = obj.FontFile2
        if stream.objgen in done or stream.objgen not in safe:
            continue
        done.add(stream.objgen)
        try:
            data = stream.read_bytes()
            font = TTFont(io.BytesIO(data))
            names = {font.getGlyphOrder()[0]}
            for t in font["cmap"].tables:
                names |= set(t.cmap.values())
            o = subset.Options()
            o.hinting = False
            o.layout_features = []
            o.name_IDs = []
            o.retain_gids = True
            o.legacy_cmap = True   # cmap (1,0) Mac: symbolic fonts lose their glyphs without it
            o.symbol_cmap = True   # cmap (3,0): same
            o.cmap_format_14 = False
            o.notdef_outline = True
            o.drop_tables += ["GSUB", "GPOS", "GDEF", "DSIG", "name", "cvt ", "fpgm", "prep", "gasp", "kern"]
            sub = subset.Subsetter(o)
            sub.populate(glyphs=list(names))
            sub.subset(font)
            out = io.BytesIO()
            font.save(out)
            new = out.getvalue()
            if len(new) < len(data):
                stream.write(zlib.compress(new, 9), filter=pikepdf.Name.FlateDecode)
                stream["/Length1"] = len(new)
                n += 1
        except Exception as e:  # an odd font stays as it is
            print(f"    [warning] font not shrunk: {e}", file=sys.stderr)
    return n


def render_pages(pdf: Path, outdir: Path, dpi: int = 100):
    """Renders the pages to PNG; returns (files, poppler's error messages)."""
    r = subprocess.run(["pdftoppm", "-r", str(dpi), "-png", str(pdf), str(outdir / "p")],
                       capture_output=True, text=True)
    return sorted(outdir.glob("p*.png")), r.stderr.strip()


def _tiles_match(ia, ib, ImageStat, grid: int = 24, rel: float = 0.30, floor: float = 0.4) -> bool:
    """Compares the ink tile by tile: text missing from one spot (e.g. the headings) fails the check
    even when the difference is small over the whole page. Hinting only moves the edges a little."""
    w, h = ia.size
    for gy in range(grid):
        for gx in range(grid):
            box = (gx * w // grid, gy * h // grid, (gx + 1) * w // grid, (gy + 1) * h // grid)
            a = 255 - ImageStat.Stat(ia.crop(box)).mean[0]
            b = 255 - ImageStat.Stat(ib.crop(box)).mean[0]
            if abs(a - b) > max(floor, rel * max(a, b)):
                return False
    return True


def verify_same(a: Path, b: Path) -> bool:
    """Whether the shrunk file has the same text, renders without poppler errors and looks the same.
    A pixel by pixel comparison would be too strict: without hinting, antialiasing changes slightly.
    False also when the tools to check it are missing."""
    if not (shutil.which("pdftotext") and shutil.which("pdftoppm")):
        print("    [warning] poppler not found: the shrunk fonts can't be verified.", file=sys.stderr)
        return False
    try:
        from PIL import Image, ImageStat
    except ImportError:
        print("    [warning] Pillow not found: the shrunk fonts can't be verified.", file=sys.stderr)
        return False
    ta = subprocess.run(["pdftotext", str(a), "-"], capture_output=True, text=True).stdout.split()
    tb = subprocess.run(["pdftotext", str(b), "-"], capture_output=True, text=True).stdout.split()
    if ta != tb:
        print("    Verification: the extracted text has changed.", file=sys.stderr)
        return False
    with tempfile.TemporaryDirectory() as ta_, tempfile.TemporaryDirectory() as tb_:
        (pa, _), (pb, err) = render_pages(a, Path(ta_)), render_pages(b, Path(tb_))
        if err:
            print(f"    Verification: poppler reports errors in the new file ({err.splitlines()[0]}).",
                  file=sys.stderr)
            return False
        if len(pa) != len(pb):
            return False
        for x, y in zip(pa, pb):
            ia, ib = Image.open(x).convert("L"), Image.open(y).convert("L")
            if ia.size != ib.size:
                return False
            if not _tiles_match(ia, ib, ImageStat):
                print("    Verification: the pages look different (text missing or altered).",
                      file=sys.stderr)
                return False
    return True


def font_pass(path: Path, aggressive: bool) -> None:
    """Merges (and optionally shrinks) the fonts; replaces the file only if the result is smaller
    and, when shrunk, passes the verification."""
    try:
        import pikepdf
    except ImportError:
        print("    [warning] pikepdf is missing (pip install pikepdf fonttools pillow): font pass skipped.",
              file=sys.stderr)
        return
    tmp = path.with_suffix(".font.pdf")
    with pikepdf.open(path) as pdf:
        d = dedup_fonts(pdf)
        r = shrink_fonts(pdf) if aggressive else 0
        pdf.remove_unreferenced_resources()
        pdf.save(tmp, object_stream_mode=pikepdf.ObjectStreamMode.generate,
                 compress_streams=True, recompress_flate=True)
    if tmp.stat().st_size >= path.stat().st_size:
        tmp.unlink()
        return
    if r and not verify_same(path, tmp):
        print("    Font shrinking discarded (not verified): deduplicating only.", file=sys.stderr)
        tmp.unlink()
        font_pass(path, aggressive=False)
        return
    print(f"    Fonts: {d} duplicates merged" + (f", {r} shrunk" if aggressive else ""))
    tmp.replace(path)


def _run_gs(src: Path, dst: Path, preset: str) -> None:
    # a bare name, from its folder: Ghostscript reads a % in the output path as a page number
    subprocess.run(["gs", "-sDEVICE=pdfwrite", "-dCompatibilityLevel=1.6", f"-dPDFSETTINGS=/{preset}",
                    "-dNOPAUSE", "-dQUIET", "-dBATCH", f"-sOutputFile={dst.name}", str(src.resolve())],
                   check=True, cwd=dst.parent)


def compress_only(src: Path, dst: Path, preset: str, dedup: bool = False, aggressive: bool = False) -> bool:
    """Ghostscript only (rewrites PDF and fonts). Keeps the result only if smaller."""
    print(f"\n>>> {src.name}")
    with _staging(dst) as folder:
        tmp = Path(folder, "gs.pdf")
        try:
            _run_gs(src, tmp, preset)
        except subprocess.CalledProcessError as e:
            print(f"    Ghostscript error: {e}", file=sys.stderr)
            return False
        if dedup or aggressive:
            font_pass(tmp, aggressive)
        before, after = src.stat().st_size, tmp.stat().st_size
        if after >= before:
            print(f"    Nothing gained ({before/1e3:.0f} KB): no file created.")
            return True
        _publish(tmp, dst)
    print(f"    {before/1e3:.0f} KB -> {after/1e3:.0f} KB ({(1 - after/before)*100:.0f}% smaller)")
    return True


def gs_pass(pdf: Path) -> None:
    """Extra Ghostscript pass; replaces the file only if it gets smaller."""
    with _staging(pdf) as folder:
        tmp = Path(folder, "gs.pdf")
        try:
            _run_gs(pdf, tmp, "printer")
        except subprocess.CalledProcessError as e:
            print(f"    [warning] Ghostscript pass skipped: {e}", file=sys.stderr)
            return
        if tmp.stat().st_size < pdf.stat().st_size:
            tmp.replace(pdf)


def main() -> None:
    p = argparse.ArgumentParser(description="OCR, cleanup and compression of PDFs")
    p.add_argument("input", type=Path, help="PDF or folder of PDFs")
    p.add_argument("-o", "--output", type=Path, help="output file (single input only)")
    p.add_argument("-d", "--outdir", type=Path, help="output folder (default: next to the original)")
    p.add_argument("-l", "--lang", default="ita+eng", help="Tesseract languages (default: ita+eng)")
    p.add_argument("-j", "--jobs", type=int, default=None, help="parallel processes (default: automatic)")
    p.add_argument("--clean", action="store_true", help="cleanup with unpaper (noise, black borders)")
    p.add_argument("--remove-background", action="store_true",
                   help="whiten the background (colour scans; not supported by every ocrmypdf release)")
    p.add_argument("--no-deskew", action="store_true", help="don't straighten the pages")
    p.add_argument("--no-rotate", action="store_true", help="don't correct the orientation")
    p.add_argument("--max-compress", action="store_true",
                   help="aggressive image compression (ocrmypdf optimize 3, loses quality)")
    p.add_argument("--gs", action="store_true", help="extra Ghostscript pass")
    p.add_argument("--compress-only", action="store_true",
                   help="no OCR: only Ghostscript (for PDFs that already have text)")
    p.add_argument("--dedup-font", action="store_true", help="with --compress-only: merge identical fonts (safe)")
    p.add_argument("--shrink-fonts", action="store_true",
                   help="with --compress-only: shrink the fonts (includes --dedup-font, with verification)")
    p.add_argument("--preset", default="ebook", choices=["screen", "ebook", "printer", "prepress"],
                   help="image quality with --compress-only (default: ebook)")
    p.add_argument("--pdfa", action="store_true", help="PDF/A output (archiving)")
    # former names, kept for existing scripts
    p.add_argument("--solo-compressione", dest="compress_only", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--font-aggressivo", dest="shrink_fonts", action="store_true", help=argparse.SUPPRESS)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--force-ocr", action="store_true", help="rasterize everything and redo the OCR")
    g.add_argument("--redo-ocr", action="store_true", help="replace the old text layer")
    args = p.parse_args()
    if args.jobs is not None and args.jobs < 0:
        p.error("--jobs can't be negative")
    if args.dedup_font or args.shrink_fonts:
        args.compress_only = True

    warn_ignored(args, p)
    if args.compress_only:
        if not shutil.which("gs"):
            sys.exit("Ghostscript is missing: sudo pacman -S ghostscript")
    else:
        if args.pdfa and args.gs:
            print("[warning] --gs can strip PDF/A conformance: the output may no longer be PDF/A. "
                  "Drop --gs if you need PDF/A.", file=sys.stderr)
        if ocrmypdf is None:
            sys.exit("ocrmypdf is missing: pip install ocrmypdf (in the venv)")
        check_tools(args.clean and not args.redo_ocr, args.gs or args.pdfa)

    if args.input.is_dir():
        files = sorted(f for f in args.input.iterdir() if f.suffix.lower() == ".pdf" and f.is_file()
                       and not f.stem.endswith(OWN_SUFFIXES))
    elif args.input.is_file():
        files = [args.input]
    else:
        sys.exit(f"Invalid path: {args.input}")
    if not files:
        sys.exit("No PDF found.")
    if args.output and len(files) > 1:
        sys.exit("--output is for a single file: use --outdir.")

    if folder := args.output.parent if args.output else args.outdir:
        folder.mkdir(parents=True, exist_ok=True)

    ok = 0
    taken: dict[Path, Path] = {}
    for f in files:
        if args.output:
            dst = args.output
        else:
            suffix = "_compressed" if args.compress_only else "_ocr"
            dst = (args.outdir or f.parent) / f"{f.stem}{suffix}.pdf"
        if dst.resolve() == f.resolve():
            print(f"Skipping {f.name}: the output is the input.", file=sys.stderr)
            continue
        if dst in taken:  # a.pdf and a.PDF
            print(f"Skipping {f.name}: it would overwrite {dst.name}, made from {taken[dst].name}.", file=sys.stderr)
            continue
        taken[dst] = f
        if args.compress_only:
            ok += compress_only(f, dst, args.preset, args.dedup_font or args.shrink_fonts, args.shrink_fonts)
        else:
            ok += process(f, dst, args)

    print(f"\nCompleted {ok}/{len(files)} files.")
    sys.exit(0 if ok == len(files) else 1)


if __name__ == "__main__":
    main()
