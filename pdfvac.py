#!/usr/bin/env python3
"""
pdfvac.py - OCR, pulizia e compressione di PDF (Linux).

Due modalita':
  1) OCR (default): per PDF scansionati. Raddrizza, pulisce, riconosce il testo
     (Tesseract) e ottimizza. Output: <nome>_ocr.pdf
  2) --solo-compressione: per PDF che hanno gia' il testo (es. generati da un
     programma). Niente OCR: riscrive il PDF con Ghostscript e, a richiesta,
     unisce/riduce i font. Output: <nome>_compresso.pdf (creato solo se piu' piccolo).

INSTALLAZIONE (Manjaro / Arch)
    # programmi di sistema
    sudo pacman -S tesseract tesseract-data-ita tesseract-data-eng unpaper \
                   ghostscript pngquant poppler
    yay -S jbig2enc        # opzionale (AUR): compressione JBIG2 delle scansioni

    # ambiente Python
    python -m venv ~/venvs/pdfocr && source ~/venvs/pdfocr/bin/activate
    pip install ocrmypdf fonttools pillow      # pikepdf arriva con ocrmypdf

    Con pipx: pipx install ocrmypdf && pipx inject ocrmypdf fonttools pillow
    e lancia lo script con il Python di pipx:
    ~/.local/share/pipx/venvs/ocrmypdf/bin/python pdfvac.py scan.pdf

    Cosa serve per ogni modalita':
      OCR                      ocrmypdf, tesseract (+ unpaper per --clean)
      --solo-compressione      ghostscript
      --dedup-font             + pikepdf
      --font-aggressivo        + pikepdf, fonttools, pillow, poppler (verifica)

USO - OCR (scansioni)
    python pdfvac.py scan.pdf                        # -> scan_ocr.pdf
    python pdfvac.py scan.pdf -o out.pdf -l ita+eng  # nome output e lingue
    python pdfvac.py scan.pdf --clean                # + pulizia con unpaper
    python pdfvac.py scan.pdf --clean --remove-background   # scansioni a colori
    python pdfvac.py scan.pdf --max-compress         # compressione aggressiva delle immagini
    python pdfvac.py scan.pdf --gs                   # + passata Ghostscript
    python pdfvac.py scan.pdf --pdfa                 # output PDF/A
    python pdfvac.py scan.pdf --redo-ocr             # PDF con testo: rifa solo l'OCR
    python pdfvac.py scan.pdf --force-ocr            # rasterizza tutto e rifa l'OCR
    python pdfvac.py cartella/ -d output/ --clean    # tutti i PDF di una cartella
    Altre opzioni: -j N (processi), --no-deskew, --no-rotate.

USO - PDF gia' testuali (niente OCR)
    python pdfvac.py scan.pdf --solo-compressione    # -> scan_compresso.pdf
    python pdfvac.py scan.pdf --solo-compressione --preset printer   # qualita' immagini
    python pdfvac.py scan.pdf --dedup-font           # + unisce i font identici (sicuro)
    python pdfvac.py scan.pdf --font-aggressivo      # + riduce i font (vedi note)
    I flag --dedup-font e --font-aggressivo attivano da soli --solo-compressione;
    --font-aggressivo include --dedup-font. --preset: screen, ebook (default),
    printer, prepress.

NOTE
    - --font-aggressivo toglie hinting e tabelle inutili dai font TrueType semplici
      e mantiene solo i glifi usati: va bene per leggere e stampare, ma il testo
      non e' piu' modificabile con quei font. Il risultato sostituisce il file solo
      se e' piu' piccolo e supera una verifica (testo identico, nessun errore di
      rendering, inchiostro simile in ogni zona della pagina); altrimenti si
      ripiega su --dedup-font. Controlla comunque a occhio il PDF finale.
    - --output vale per un singolo file; con una cartella usa --outdir.
    - Se il PDF e' gia' ottimizzato, in modalita' --solo-compressione non viene
      creato alcun file e lo script lo segnala.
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
    ocrmypdf = None  # serve solo per l'OCR, non per --solo-compressione


def check_tools(clean: bool, lossy: bool) -> None:
    required = {"tesseract": "tesseract-ocr", "gs": "ghostscript"}
    if clean:
        required["unpaper"] = "unpaper"
    missing = [pkg for tool, pkg in required.items() if not shutil.which(tool)]
    if missing:
        sys.exit("Pacchetti mancanti: " + ", ".join(missing))
    if not shutil.which("jbig2"):
        print("[avviso] jbig2enc non trovato: compressione JBIG2 non disponibile, "
              "il file risultera' piu' grande.", file=sys.stderr)
    if not shutil.which("pngquant"):
        print("[avviso] pngquant non trovato: ottimizzazione PNG ridotta.", file=sys.stderr)


def _staging(dst: Path) -> tempfile.TemporaryDirectory:
    """A private folder on the same file system as `dst`, so finished files can be moved into place."""
    return tempfile.TemporaryDirectory(prefix=".pdfvac-", dir=dst.resolve().parent)


def _publish(done: Path, dst: Path) -> None:
    """Moves a finished file to its place, keeping the permissions of the one it replaces."""
    dst = dst.resolve()
    if dst.exists():
        shutil.copymode(dst, done)
    done.replace(dst)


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
        clean_final=args.clean,           # applica la pulizia anche all'immagine finale
        remove_background=args.remove_background,
        optimize=3 if args.max_compress else 1,
        output_type="pdfa" if args.pdfa else "pdf",
        progress_bar=True,
        **mode,
    )
    if args.jobs:  # se omesso, ocrmypdf sceglie da solo
        opts["jobs"] = args.jobs
    # redo_ocr non e' compatibile con clean_final / deskew / remove_background
    if args.redo_ocr:
        for k in ("clean", "clean_final", "deskew", "remove_background"):
            opts[k] = False

    print(f"\n>>> {src.name}")
    # under its final name only once complete: the editor delivers what it finds, even after a crash
    try:
        with _staging(dst) as folder:
            partial = Path(folder, "ocr.pdf")
            ocrmypdf.ocr(src, partial, **opts)
            if args.gs:
                gs_pass(partial)
            _publish(partial, dst)
    except ocrmypdf.exceptions.PriorOcrFoundError:
        print("    Testo gia' presente: usa --redo-ocr o --force-ocr.", file=sys.stderr)
        return False
    except ocrmypdf.exceptions.ExitCodeException as e:
        print(f"    Errore OCR: {e}", file=sys.stderr)
        return False

    before, after = src.stat().st_size, dst.stat().st_size
    print(f"    {before/1e6:.2f} MB -> {after/1e6:.2f} MB ({(1 - after/before)*100:+.0f}% spazio)")
    return True


FONT_KEYS = ("/FontFile", "/FontFile2", "/FontFile3")


def dedup_fonts(pdf) -> int:
    """Fa puntare allo stesso stream i font incorporati byte per byte identici."""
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
    """Subsetting aggressivo dei font TrueType *semplici*: toglie hinting, GSUB, name, ecc.
    Mantiene gli ID dei glifi (retain_gids) e solo i glifi raggiungibili dalla cmap.
    I font CID (Identity-H) non vengono toccati, perche' li' i glifi si indicano per ID."""
    import io
    import zlib
    import pikepdf
    from fontTools import subset
    from fontTools.ttLib import TTFont

    safe = set()
    for obj in pdf.objects:
        if isinstance(obj, pikepdf.Dictionary) and obj.get("/Subtype") == "/TrueType" \
                and "/FontDescriptor" in obj and "/FontFile2" in obj.FontDescriptor:
            safe.add(obj.FontDescriptor.FontFile2.objgen)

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
            o.legacy_cmap = True   # cmap (1,0) Mac: altrimenti i font 'symbolic' perdono i glifi
            o.symbol_cmap = True   # cmap (3,0): idem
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
        except Exception as e:  # font strano: lo lasciamo com'e'
            print(f"    [avviso] font non ridotto: {e}", file=sys.stderr)
    return n


def render_pages(pdf: Path, outdir: Path, dpi: int = 100):
    """Rende le pagine in PNG; ritorna (file, messaggi di errore di poppler)."""
    r = subprocess.run(["pdftoppm", "-r", str(dpi), "-png", str(pdf), str(outdir / "p")],
                       capture_output=True, text=True)
    return sorted(outdir.glob("p*.png")), r.stderr.strip()


def _tiles_match(ia, ib, ImageStat, grid: int = 24, rel: float = 0.30, floor: float = 0.4) -> bool:
    """Divide la pagina in riquadri e confronta l'inchiostro di ciascuno: un testo sparito
    in una zona (es. le intestazioni) fa fallire il controllo anche se, sull'intera pagina,
    la differenza sembrerebbe piccola. L'hinting sposta solo di poco i bordi."""
    w, h = ia.size
    for gy in range(grid):
        for gx in range(grid):
            box = (gx * w // grid, gy * h // grid, (gx + 1) * w // grid, (gy + 1) * h // grid)
            a = 255 - ImageStat.Stat(ia.crop(box)).mean[0]
            b = 255 - ImageStat.Stat(ib.crop(box)).mean[0]
            if abs(a - b) > max(floor, rel * max(a, b)):
                return False
    return True


def verify_same(a: Path, b: Path, tol: float = 0.10) -> bool:
    """Controlli di sicurezza sul file ridotto: testo estratto identico, nessun errore di poppler
    nel rendering e quantita' d'inchiostro per pagina simile (tol = 10%). Togliere l'hinting
    cambia leggermente l'antialiasing, quindi un confronto pixel per pixel sarebbe troppo severo."""
    if shutil.which("pdftotext"):
        ta = subprocess.run(["pdftotext", str(a), "-"], capture_output=True, text=True).stdout.split()
        tb = subprocess.run(["pdftotext", str(b), "-"], capture_output=True, text=True).stdout.split()
        if ta != tb:
            print("    Verifica: il testo estratto e' cambiato.", file=sys.stderr)
            return False
    if not shutil.which("pdftoppm"):
        print("    [avviso] poppler non trovato: verifica visiva non eseguita.", file=sys.stderr)
        return True
    try:
        from PIL import Image, ImageStat
    except ImportError:
        print("    [avviso] Pillow non trovato: verifica visiva non eseguita.", file=sys.stderr)
        return True
    with tempfile.TemporaryDirectory() as ta_, tempfile.TemporaryDirectory() as tb_:
        (pa, _), (pb, err) = render_pages(a, Path(ta_)), render_pages(b, Path(tb_))
        if err:
            print(f"    Verifica: poppler segnala errori nel nuovo file ({err.splitlines()[0]}).",
                  file=sys.stderr)
            return False
        if len(pa) != len(pb):
            return False
        for x, y in zip(pa, pb):
            ia, ib = Image.open(x).convert("L"), Image.open(y).convert("L")
            if ia.size != ib.size:
                return False
            if not _tiles_match(ia, ib, ImageStat):
                print("    Verifica: l'aspetto delle pagine e' cambiato (testo mancante o alterato).",
                      file=sys.stderr)
                return False
    return True


def font_pass(path: Path, aggressive: bool) -> None:
    """Applica dedup (e, se richiesto, riduzione) dei font; sostituisce il file solo se
    il risultato e' piu' piccolo e supera la verifica."""
    try:
        import pikepdf
    except ImportError:
        print("    [avviso] manca pikepdf (pip install pikepdf fonttools pillow): passo font saltato.",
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
    if aggressive and not verify_same(path, tmp):
        print("    Riduzione font scartata (verifica fallita): provo solo la deduplicazione.", file=sys.stderr)
        tmp.unlink()
        if r:
            font_pass(path, aggressive=False)
        return
    print(f"    Font: {d} duplicati uniti" + (f", {r} ridotti" if aggressive else ""))
    tmp.replace(path)


def _run_gs(src: Path, dst: Path, preset: str) -> None:
    # a bare name, from its folder: Ghostscript reads a % in the output path as a page number
    subprocess.run(["gs", "-sDEVICE=pdfwrite", "-dCompatibilityLevel=1.6", f"-dPDFSETTINGS=/{preset}",
                    "-dNOPAUSE", "-dQUIET", "-dBATCH", f"-sOutputFile={dst.name}", str(src.resolve())],
                   check=True, cwd=dst.parent)


def compress_only(src: Path, dst: Path, preset: str, dedup: bool = False, aggressive: bool = False) -> bool:
    """Solo Ghostscript (riscrive PDF e font). Tiene il risultato solo se e' piu' piccolo."""
    print(f"\n>>> {src.name}")
    with _staging(dst) as folder:
        tmp = Path(folder, "gs.pdf")
        try:
            _run_gs(src, tmp, preset)
        except subprocess.CalledProcessError as e:
            print(f"    Errore Ghostscript: {e}", file=sys.stderr)
            return False
        if dedup or aggressive:
            font_pass(tmp, aggressive)
        before, after = src.stat().st_size, tmp.stat().st_size
        if after >= before:
            print(f"    Nessun guadagno ({before/1e3:.0f} KB): file non creato.")
            return True
        _publish(tmp, dst)
    print(f"    {before/1e3:.0f} KB -> {after/1e3:.0f} KB ({(1 - after/before)*100:.0f}% in meno)")
    return True


def gs_pass(pdf: Path) -> None:
    """Passata aggiuntiva Ghostscript; sostituisce il file solo se diventa piu' piccolo."""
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
    p = argparse.ArgumentParser(description="OCR, pulizia e ottimizzazione di PDF scansionati")
    p.add_argument("input", type=Path, help="PDF oppure cartella di PDF")
    p.add_argument("-o", "--output", type=Path, help="file di output (solo con input singolo)")
    p.add_argument("-d", "--outdir", type=Path, help="cartella di output (default: accanto all'originale)")
    p.add_argument("-l", "--lang", default="ita+eng", help="lingue Tesseract (default: ita+eng)")
    p.add_argument("-j", "--jobs", type=int, default=None, help="processi paralleli (default: automatico)")
    p.add_argument("--clean", action="store_true", help="pulizia con unpaper (rumore, bordi neri)")
    p.add_argument("--remove-background", action="store_true", help="sbianca lo sfondo (solo scansioni a colori)")
    p.add_argument("--no-deskew", action="store_true", help="non raddrizzare le pagine")
    p.add_argument("--no-rotate", action="store_true", help="non correggere l'orientamento")
    p.add_argument("--max-compress", action="store_true", help="compressione aggressiva delle immagini (ocrmypdf optimize 3, con perdita di qualita')")
    p.add_argument("--gs", action="store_true", help="passata extra Ghostscript")
    p.add_argument("--solo-compressione", action="store_true",
                   help="nessun OCR: solo Ghostscript (per PDF gia' testuali)")
    p.add_argument("--dedup-font", action="store_true",
                   help="con --solo-compressione: unisce i font identici (sicuro)")
    p.add_argument("--font-aggressivo", action="store_true",
                   help="con --solo-compressione: riduce i font (include --dedup-font, con verifica)")
    p.add_argument("--preset", default="ebook", choices=["screen", "ebook", "printer", "prepress"],
                   help="qualita' immagini con --solo-compressione (default: ebook)")
    p.add_argument("--pdfa", action="store_true", help="output PDF/A (archiviazione)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--force-ocr", action="store_true", help="rasterizza tutto e rifa l'OCR")
    g.add_argument("--redo-ocr", action="store_true", help="sostituisce il vecchio livello di testo")
    args = p.parse_args()
    if args.dedup_font or args.font_aggressivo:
        args.solo_compressione = True  # i flag sui font valgono solo in questa modalita'

    if args.solo_compressione:
        if not shutil.which("gs"):
            sys.exit("Manca Ghostscript: sudo pacman -S ghostscript")
    else:
        if args.pdfa and args.gs:
            print("[warning] --gs can strip PDF/A conformance: the output may no longer be PDF/A. "
                  "Drop --gs if you need PDF/A.", file=sys.stderr)
        if ocrmypdf is None:
            sys.exit("Manca ocrmypdf: pip install ocrmypdf (nel venv)")
        check_tools(args.clean, args.max_compress)

    if args.input.is_dir():
        files = sorted(args.input.glob("*.pdf")) + sorted(args.input.glob("*.PDF"))
        files = [f for f in files if not f.stem.endswith(("_ocr", "_compresso"))]
    elif args.input.is_file():
        files = [args.input]
    else:
        sys.exit(f"Percorso non valido: {args.input}")
    if not files:
        sys.exit("Nessun PDF trovato.")
    if args.output and len(files) > 1:
        sys.exit("--output vale solo per un singolo file: usa --outdir.")

    if args.outdir:
        args.outdir.mkdir(parents=True, exist_ok=True)

    ok = 0
    for f in files:
        if args.output:
            dst = args.output
        else:
            suffix = "_compresso" if args.solo_compressione else "_ocr"
            dst = (args.outdir or f.parent) / f"{f.stem}{suffix}.pdf"
        if dst.resolve() == f.resolve():
            print(f"Salto {f.name}: output coincide con input.", file=sys.stderr)
            continue
        if args.solo_compressione:
            ok += compress_only(f, dst, args.preset, args.dedup_font or args.font_aggressivo, args.font_aggressivo)
        else:
            ok += process(f, dst, args)

    print(f"\nCompletati {ok}/{len(files)} file.")
    sys.exit(0 if ok == len(files) else 1)


if __name__ == "__main__":
    main()
