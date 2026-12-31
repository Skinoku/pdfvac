# pdfedit — editable PDFs from scans (ClearScan)

`pdfedit` turns scanned pages into PDFs with **real, editable text**: no page
image with invisible text behind it, but text drawn in embedded fonts matched
to the scan, figures as separate image objects and rules as vector lines.

```bash
python -m pdfedit clearscan scan.pdf                 # -> scan_editable.pdf
python -m pdfedit clearscan scan.pdf -o out.pdf -l ita+eng --pages 1-3,7
python -m pdfedit clearscan photo.png                # images work too
python -m pdfedit clearscan scan.pdf --background keep   # keep paper texture
```

| Option | Meaning |
|---|---|
| `-l, --lang` | Tesseract languages (default `ita+eng`). With more than one, the PDF is tagged with the one most of the text is in, if that is clear (Italian and English only) |
| `-j, --jobs` | pages processed in parallel (default: one per core, fewer when free memory is short) |
| `--pages` | page selection, e.g. `1-3,7` |
| `--background` | `auto` (default): plain paper is dropped, textured/coloured paper is kept as a low-resolution image; `keep`; `none` |
| `--handwriting` | `image` (default): words no font matches, such as handwriting, stay as the scanned image with invisible text on top; `text`: they are OCR'd into real text too |
| `--fonts` | `match` (default): use the installed fonts, recreating only those that are missing; `recreate`: build every font from the scan, when the wrong installed font gets picked |
| `--force` | also convert pages that already contain visible text (they are copied unchanged otherwise) |
| `--no-deskew`, `--no-rotate` | skip deskew / orientation detection |

## Requirements

- `tesseract` with the language data you use (`tesseract-data-ita`, `tesseract-data-eng`)
- Python packages: those in `requirements-pdfedit.txt`, which `pdfedit.sh` installs
- Fonts: matching uses every installed TrueType/OpenType font with Latin
  letters, including light, black and condensed cuts and the named instances of
  variable fonts. Between look-alikes the common document families win
  (`DEFAULT_FAMILIES` in `pdfedit/fonts.py`). Type 1 and bitmap fonts are not
  used: they cannot be embedded this way.

## How it works

1. **Raster**: each page is rendered at its native resolution (300–400 dpi),
   white-balanced, illumination-flattened, deskewed and, when the text reads
   badly, turned to the orientation that reads best.
2. **Rules**: long thin lines on plain paper are detected first and removed
   before OCR; they become vector strokes. Faint lines that scanned broken are
   joined, and letters crossing an underline are kept whole. Light text on dark
   filled boxes, such as white headings on grey bands, is read as if it were dark
   on white; it is written in its own colour, over the box, which stays an image.
3. **OCR**: Tesseract hOCR; doubtful words, and digits or letters standing alone,
   are re-read on a separate sheet in a single extra call. Lines are split at column gutters and regrouped into
   blocks and paragraphs, ordered by a widest-gap XY-cut.
4. **Font matching**: every candidate face renders the OCR'd words (composed
   from a per-glyph cache) and is compared with the scanned ink: shape distance
   plus width agreement. Family per paragraph, style (bold/italic) per line,
   changed for single words only on evidence above the scan's noise,
   size from word widths (cross-checked against ink height), snapped to the
   page's dominant sizes and to half points.
5. **Font verification**: all occurrences of each letter are averaged, which
   cancels the scan's noise, and the outlines are compared with every installed
   font. This corrects the word-by-word choice, including text squeezed or
   stretched by a word processor, and tells when no installed font fits.
6. **Font recreation**: a font that is not installed is rebuilt from those
   averages as a TrueType font (outlines, spacing), shared by all pages.
   Characters the scan does not contain come from the closest installed font,
   except accented letters, which reuse the scanned letter. With
   `--fonts recreate` this is done for all printed text, however well an
   installed font fits.
7. **Background**: the recognized text is painted out; what remains is either
   nothing (plain paper), separate figure images (JPEG for photos, lossless for
   line art) or a single low-resolution background image. Pale print, pencil and
   tinted boxes count as content; shadows on the paper do not.
8. **PDF**: text is written per line with exact word positions (`TJ`), fonts
   are embedded as CID subsets with `ToUnicode` (recreated fonts whole, so later
   edits can use every character), paragraphs and figures are
   tagged (`/P`, `/Figure`) so editors and screen readers see the structure.

Words that cannot be trusted (low OCR confidence or no plausible font match)
stay in the image and get invisible text on top, as Acrobat does with its
"suspects".

## Limitations

- Light text on a dark background is converted only on roughly rectangular boxes of
  an even colour; over photos, gradients and other shapes it stays in the image.
- A font is recreated only when the page shows at least 8 different letters of
  it (on rough scans, each at least 3 times); shorter texts use the closest
  installed font. `--fonts recreate` has no such minimum, but needs letters
  that do not touch each other and that the OCR reads with confidence.
- On rough scans (fax, 1-bit) look-alike fonts cannot always be told apart, and
  ink spread can make regular text look bold.
- Files from scanners that compress aggressively (JBIG2 layers) can grow.
- Vertical and rotated text lines inside an upright page are not reconstructed.

## Editor

```
./pdfedit.sh [file.pdf]                 # editor
./pdfedit.sh clearscan file.pdf [...]   # ClearScan from the command line
./pdfedit.sh install                    # add to the application menu
```

`install` writes a desktop entry and the icons under `~/.local/share` for the
current user; the entry points at this checkout, so run it again after moving
the folder.

The launcher installs missing Python packages (`requirements-pdfedit.txt`)
into `venv/`, created on first run (`PDFEDIT_VENV` overrides). It warns,
without installing, when Tesseract or fontconfig is missing.
`python -m pdfedit edit [file.pdf]` works too inside a prepared venv.

A PySide6 editor for born-digital PDFs and ClearScan output. Images
(PNG, JPEG, TIFF) open as one-page PDFs. A file can also be opened by dropping
it from the file manager onto the window.

### Editing

- **Text.** Hover shows the editable blocks. Click one to edit it in place.
  The inline editor uses the block's own font, size, colour, leading and
  alignment, so text wraps the way it will in the PDF. Drag the border to move
  the block and the right handle to change its width. Esc or a click outside
  applies the change: the old glyphs are redacted and the new text is
  typeset with HarfBuzz into fresh subset fonts.
  Editing a wrapped paragraph reflows it; short stacked lines (labels,
  addresses) and the blank lines between paragraphs stay as they are.
  What the editor writes is tagged as one box, so it never joins the text
  next to it when the file is opened again.
- **Whole text boxes.** Right-click a box to select it and cut, copy or delete
  it; right-click anywhere else on a page to paste it there. `Ctrl+X/C` and
  `Delete` work on the selected box, and `Ctrl+V` pastes under the pointer.
  While a box is being edited, `Ctrl+C` copies all of it unless some of its
  text is selected. The text also goes to the system clipboard.
- **Recreated fonts.** Fonts ClearScan rebuilt from the scan (`ScanFont …`) are
  read back from the PDF, so edited text keeps them even on another computer.
- **Formatting.** Font family (any installed font), size, bold, italic,
  colour and alignment, on the selection or on the word under the cursor.
- **Add text** (`T`): click where the first line should start.
- **Add image** (`I`): the chosen PNG, JPEG or TIFF lands in the middle of the
  visible page, selected, at its natural size but at most half the page.
- **Images.** Click to select, drag to move, drag the corner handle to
  resize (Shift frees the aspect ratio), and Delete removes the image. An image
  covering most of the page, such as a scan, must be selected before it can be
  dragged.
- **Undo/Redo** works on whole operations: page snapshots, not the MuPDF journal.
  Inside an open text block it first undoes the typing.
- **ClearScan** (`Ctrl+Shift+R`) makes a scan editable: it runs on the open
  document in the background and opens the result as an unsaved document. It can
  be cancelled at any time.
  If there are unsaved changes or an undo history, it first asks to continue:
  neither can be undone in the new document.
  The dialog chooses whether ambiguous text, such as handwriting, is kept as
  image or converted to text. Words kept as image are not part of the editable
  text, so editing the text around them leaves them in place.
  It also chooses whether to use the installed fonts that match or to always
  recreate the fonts from the scan, which avoids wrong guesses.
  The dialog can also limit it to parts of the document: *Everything except the
  areas I draw* or *Only the areas I draw*. See [Areas](#areas).
- **Classic OCR** and **Optimize PDF** (Tools menu) run `pdfvac.py` with the
  options chosen in a dialog, on the open document (unsaved edits included), a
  file or a folder. Options that exclude each other are radio buttons. PDF/A
  and the extra Ghostscript pass are exclusive because the pass strips PDF/A
  conformance. Options the installed tools cannot perform are greyed out.
  Before starting, a message names any missing program, and OCR asks to
  continue when pages that already contain text would be left as they are.
  At the end the window shows the size of each file before and after; after
  *Optimize PDF* it stays open until the result is opened or the window closed.
  Nothing is written to the destination if the run is cancelled.

- **Organize Pages** (Tools menu, `Ctrl+Shift+O`): thumbnails to reorder by
  dragging one or more selected pages (a bar shows where they will go, the
  mouse wheel scrolls meanwhile, `Esc` cancels), rotate, duplicate, reverse, delete, cut and paste. Blank pages can
  be added, and pages can be inserted from other PDFs or images (all or a range,
  also by dropping files on the window) and exported to a new file, to one file
  per page, or to the end of an existing PDF. Nothing changes until *Apply*, which is a single undo
  step; the outline and the links between pages follow the pages. The feature
  is modelled on [PDF Arranger](https://github.com/pdfarranger/pdfarranger)
  (GPL-3.0), rewritten for Qt and PyMuPDF.

### Retouching

Two tools change any part of any page, whether ClearScan converted it, missed it
or left it untouched: pixels of scans, vector lines and text alike.

- **Select** (`S`): drag to select an area, or click a mark (a speck, a rule, a
  frame) to select its exact shape. Drag the selection to move it, or use the
  arrow keys (1 pt, 10 with Shift). Cut, copy, paste (`Ctrl+X/C/V`) and `Delete`
  work on it, across pages too. What was just moved or pasted floats: moving it
  again does not take along what is under it, and all its moves are one undo step.
- **Eraser** (`R`): rubs out what the stroke covers. `[` and `]`, or the box in
  the toolbar, change its size.

Letters are taken whole, when their middle is in the area, and stay editable
text. Erased pixels take the colour of the paper around them, or white where little
of what surrounds them is light. Content nested in form XObjects, as OCR tools and
scanners write it, is first unpacked into the page, except optional content (layers)
and groups that are blended with the page as one. Those are erased, moved and copied by
area, like drawings; on a page that has text in one, selecting text may fail to cut,
copy or move it.
Moving and cutting leave fills that extend beyond the area on every side, such as
the shading of a table.

Lines and form XObjects left nested (layers, blended groups) that are only partly inside
the area, and images in unusual formats, are clipped, not erased, so the hidden part stays
in the file: do not use this to redact. Annotations and form fields are not affected.

The UI follows the system language (English or Italian). `PDFEDIT_LANG=en`
overrides it. Strings live in `pdfedit/editor/locale.yml`.

### Areas

After choosing one of the two area scopes, drag on the pages to draw masks and
press *Start*. A mask always means the opposite of its page: red excludes, green
includes. Overlapping masks count as one area. Right-click a mask to delete it,
or the page to invert it. Masks can be moved, resized, deleted (`Delete`) and
undone; Esc stops the current drag.

Words are never cut: each goes, whole, to the area holding its centre. What
happens outside ClearScan is chosen in the dialog:

- **Leave untouched**: the original page content stays in the excluded areas
  only. The converted areas are erased from the page's images, so moving the
  original image leaves nothing of them behind, and so are the words of an old
  OCR layer. A JPEG that is partly erased is recompressed at high quality; images
  outside the converted areas are not touched. Pages without included areas are
  copied. Vector drawings, and images placed several times or nested in other
  objects, are clipped, not erased: do not use this to redact.
- **Classic OCR + optimization**: the scanned text is kept as an image in 16
  shades with invisible text on top. Paper, ink and straightening come from the
  same pass as the converted areas, so the two match.

Pages, or included areas, that already contain visible text are left as they
are. On a tilted scan the converted text is straightened and the untouched area
is not, so lines crossing a mask edge can be off by a few points.

### Limits

- Text blocks come from MuPDF's text extraction. Only horizontal text is
  editable.
- Editing a block rewrites it as plain text runs, so per-glyph tricks
  in the original (manual kerning, character spacing) are not kept.
- *Edit text and images* only moves images placed directly in the page content.
  Images nested in form XObjects need the *Select* tool.
