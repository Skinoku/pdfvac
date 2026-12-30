# pdfvac

**pdfvac** is a command-line Python script for **OCR, cleanup and compression of PDFs** on Linux.

It has two modes:

| Mode | What for | Output |
|---|---|---|
| **OCR** (default) | Scanned PDFs: deskews, cleans, recognizes the text and optimizes the size | `name_ocr.pdf` |
| **`--compress-only`** | PDFs that already have text (e.g. made by a program): no OCR, rewrites the PDF and, on request, merges and shrinks the fonts | `name_compressed.pdf` |

OCR relies on [OCRmyPDF](https://github.com/ocrmypdf/OCRmyPDF) and [Tesseract](https://github.com/tesseract-ocr/tesseract); compression on [Ghostscript](https://ghostscript.com/), [pikepdf](https://github.com/pikepdf/pikepdf) and [fontTools](https://github.com/fonttools/fonttools).

> **What it does not do:** it produces searchable, selectable text *under* the page image. To edit a PDF, or to turn a scan into real, editable text, use [pdfedit](#pdfedit-the-editor), in this same repository.

| A scan… | …turned into real, editable text by pdfedit |
|---|---|
| ![Tilted scan of a newsletter on yellowed paper](docs/images/clearscan-before.jpg) | ![The same page, straight and clean, with real text](docs/images/clearscan-after.jpg) |

## Features

- OCR with Tesseract (default `ita+eng`), automatic correction of skew and orientation
- Scan cleanup with `unpaper` (`--clean`) and background removal (`--remove-background`)
- JBIG2 (lossless) compression of scans, and aggressive image optimization with `--max-compress`
- Processes a single file or a whole folder
- Compression of PDFs that already have text with Ghostscript, keeping the result **only if smaller**
- `--dedup-font`: merges identical embedded fonts (lossless)
- `--shrink-fonts`: shrinks TrueType fonts, with automatic verification of the result

## Requirements

- Linux, Python 3.10 or later
- System programs: `tesseract` (with its language data), `ghostscript`, `unpaper`, `pngquant`, `poppler`
- Optional: `jbig2enc` for JBIG2 compression of scans (files are larger without it)

What each mode needs:

| Mode | Requirements |
|---|---|
| OCR | `ocrmypdf`, `tesseract` (+ `unpaper` for `--clean`, `ghostscript` for `--gs` and `--pdfa`, and always with `ocrmypdf` 16) |
| `--compress-only` | `ghostscript` |
| `--dedup-font` | + `pikepdf` |
| `--shrink-fonts` | + `pikepdf`, `fonttools`, `pillow`, `poppler` (for the verification) |

## Installation

### Manjaro / Arch

```bash
sudo pacman -S tesseract tesseract-data-ita tesseract-data-eng unpaper ghostscript pngquant poppler
yay -S jbig2enc        # optional (AUR)

python -m venv ~/venvs/pdfocr
source ~/venvs/pdfocr/bin/activate
pip install ocrmypdf fonttools pillow
```

`pikepdf` is installed along with `ocrmypdf`.

### Debian / Ubuntu

```bash
sudo apt install tesseract-ocr tesseract-ocr-ita tesseract-ocr-eng unpaper ghostscript pngquant poppler-utils
sudo apt install jbig2     # optional

python3 -m venv ~/venvs/pdfocr
source ~/venvs/pdfocr/bin/activate
pip install ocrmypdf fonttools pillow
```

### With pipx

```bash
pipx install ocrmypdf
pipx inject ocrmypdf fonttools pillow
~/.local/share/pipx/venvs/ocrmypdf/bin/python pdfvac.py scan.pdf
```

Run the script with the Python of the pipx environment, otherwise it can't find `ocrmypdf`.

## Usage

### OCR on scans

```bash
python pdfvac.py scan.pdf                         # -> scan_ocr.pdf
python pdfvac.py scan.pdf -o out.pdf -l ita+eng   # output name and languages
python pdfvac.py scan.pdf --clean                 # + cleanup with unpaper
python pdfvac.py scan.pdf --clean --remove-background   # colour scans
python pdfvac.py scan.pdf --max-compress          # aggressive image compression
python pdfvac.py scan.pdf --gs                    # + Ghostscript pass
python pdfvac.py scan.pdf --pdfa                  # PDF/A output
python pdfvac.py scan.pdf --redo-ocr              # PDF with text: redo only the OCR
python pdfvac.py scan.pdf --force-ocr             # rasterize everything and redo the OCR
python pdfvac.py folder/ -d output/ --clean       # every PDF in a folder
```

### PDFs that already have text (no OCR)

```bash
python pdfvac.py scan.pdf --compress-only                  # -> scan_compressed.pdf
python pdfvac.py scan.pdf --compress-only --preset printer # image quality
python pdfvac.py scan.pdf --dedup-font                     # + merges identical fonts
python pdfvac.py scan.pdf --shrink-fonts                   # + shrinks the fonts
```

`--dedup-font` and `--shrink-fonts` turn on `--compress-only` by themselves; `--shrink-fonts` includes `--dedup-font`.

## Options

| Option | Description |
|---|---|
| `-o, --output` | Output file (single input file only) |
| `-d, --outdir` | Output folder (default: next to the original) |
| `-l, --lang` | Tesseract languages (default `ita+eng`) |
| `-j, --jobs` | Parallel processes (default: automatic) |
| `--clean` | Cleanup with `unpaper` (noise, black borders) |
| `--remove-background` | Whitens the background (colour scans). Several `ocrmypdf` releases don't support it: the script then reports an error |
| `--no-deskew` | Don't straighten the pages |
| `--no-rotate` | Don't correct the orientation |
| `--max-compress` | Aggressive image compression (ocrmypdf's `optimize 3`, loses quality). Lossy JBIG2 was removed from ocrmypdf |
| `--gs` | Extra Ghostscript pass after the OCR |
| `--pdfa` | PDF/A output |
| `--force-ocr` / `--redo-ocr` | Redo the OCR on PDFs that already have text (mutually exclusive) |
| `--compress-only` | No OCR: only Ghostscript |
| `--preset` | Image quality with `--compress-only`: `screen`, `ebook` (default), `printer`, `prepress` |
| `--dedup-font` | Merges identical embedded fonts |
| `--shrink-fonts` | Shrinks TrueType fonts (includes `--dedup-font`) |

The former names `--solo-compressione` and `--font-aggressivo` still work.

With a folder as input, the `*_ocr.pdf` and `*_compressed.pdf` files of earlier runs are skipped (as are `*_compresso.pdf`, from older versions). If two names differ only in the case of the extension, such as `a.pdf` and `a.PDF`, only the first is processed and the other is reported.

## How `--shrink-fonts` works

Many PDFs made by programs embed the same fonts several times (for example, one copy per page), and every copy contains hinting, glyph substitution tables and other data that are useless for viewing.

The script:

1. merges identical fonts;
2. strips hinting and superfluous tables from *simple* TrueType fonts and keeps only the glyphs in use, along with the `cmap` tables that link codes to glyphs.

CID fonts (Identity-H) are left alone, and so are font files they share with simple fonts.

The shrunk file replaces the previous one only if it is smaller **and** passes a verification:

- the extracted text is identical;
- poppler reports no rendering errors;
- the ink is similar in every tile of a 24×24 grid over the page, so text missing from one spot (for example the headings) is caught.

If the verification fails, or can't run because `poppler` or `pillow` is missing, the script falls back to deduplication only.

### Indicative example

A 2-page PDF made by iTextSharp with embedded Calibri fonts:

| Step | Size |
|---|---|
| Original | 253 KB |
| Ghostscript (`--compress-only`) | 91 KB |
| + `--dedup-font` | 62 KB |
| + `--shrink-fonts` | 39 KB |

Results depend heavily on the file: if the fonts take up little space, the gain is smaller.

## Limitations

- With `--shrink-fonts` the text can no longer be edited with the embedded fonts: it is fine for reading and printing. Look over the final PDF anyway.
- The automatic verification reduces the risk of errors but does not eliminate it.
- `--compress-only` creates no file if the result is not smaller than the original.
- Developed and tested on Linux; Windows and macOS have not been tested.

## Troubleshooting

| Message | Cause and remedy |
|---|---|
| `ocrmypdf is missing` | Install `ocrmypdf` in the environment you run the script with (with pipx, use its Python) |
| `Ghostscript is missing` | Install `ghostscript` from your package manager |
| `jbig2enc not found` | Only a warning: it works, but scans come out larger |
| `pages already have text and are left as they are` | Only pages without text are recognized: use `--redo-ocr` or `--force-ocr` to process the others too |
| `ignoring --…` | Those options have no effect in the chosen mode, or together with the others |
| `Not supported by the installed ocrmypdf` | Your `ocrmypdf` release lacks `--remove-background`: leave the option out |
| `Font shrinking discarded` | `--shrink-fonts` failed the verification, or `poppler` or `pillow` is missing: the file was only deduplicated |

## pdfedit, the editor

The repository also contains **pdfedit**, a PDF editor with a graphical interface, in English and Italian:

- **ClearScan**: turns scans (PDFs or images) into PDFs with real, editable text
  - uses the installed fonts that match and rebuilds the missing ones from the scan, or always rebuilds them (`--fonts recreate`)
  - keeps handwriting and other ambiguous text as an image, or converts it too (`--handwriting text`)
  - converts the whole document, or only parts of it: selected pages from the command line, areas drawn on the pages in the editor
- **Text**: edits text in place with its own font, size, colour and alignment, adds new text, and cuts, copies, pastes and deletes whole text boxes
- **Images**: adds, moves, resizes and deletes them
- **Retouching**: selects, moves, copies or erases any part of a page, scans included (not suitable for redaction)
- **Organize Pages**: reorders, rotates, duplicates, deletes, inserts and exports pages, also from and to other PDFs
- **Classic OCR** and **Optimize PDF**: run `pdfvac.py` from the Tools menu, with its options in a dialog

Editing the text of a converted scan:

![A paragraph being edited in pdfedit, with a word selected and made bold](docs/images/editor.jpg)

| Converting only some areas of a page | Organizing pages |
|---|---|
| ![Two green areas drawn over the columns of a scan](docs/images/clearscan-areas.jpg) | ![Thumbnails of the pages of a document](docs/images/organize-pages.jpg) |

```bash
./pdfedit.sh file.pdf             # open the editor (installs the Python packages on first use)
./pdfedit.sh clearscan scan.pdf   # -> scan_editable.pdf
./pdfedit.sh install              # add it to the application menu
```

pdfedit needs `fontconfig` to find the installed fonts, and ClearScan needs `tesseract` with its language data; `pdfedit.sh` installs the Python packages in `venv/`. See [docs/pdfedit.md](docs/pdfedit.md) for all the options, the shortcuts and the limitations.

## Privacy

The script processes files locally and sends nothing over the network. If you open an issue, don't attach PDFs with personal data: use a test document.

## License

GNU General Public License v3.0. The dependencies have their own licenses: check them before redistributing.

## Contributing

Bug reports and pull requests are welcome. For a bug, give the command you used, the versions of Python and `ocrmypdf`, and the complete error message.

To run the tests:

```bash
pip install -r requirements-dev.txt
python -m pytest
```
