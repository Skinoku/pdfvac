# pdfvac

**pdfvac** è uno script Python da riga di comando per **OCR, pulizia e compressione di PDF** su Linux.

Ha due modalità:

| Modalità | Per cosa | Output |
|---|---|---|
| **OCR** (default) | PDF scansionati: raddrizza, pulisce, riconosce il testo e ottimizza lo spazio | `nome_ocr.pdf` |
| **`--solo-compressione`** | PDF che hanno già il testo (es. generati da un programma): niente OCR, riscrive il PDF e, a richiesta, unisce e riduce i font | `nome_compresso.pdf` |

L'OCR si appoggia a [OCRmyPDF](https://github.com/ocrmypdf/OCRmyPDF) e [Tesseract](https://github.com/tesseract-ocr/tesseract); la compressione a [Ghostscript](https://ghostscript.com/), [pikepdf](https://github.com/pikepdf/pikepdf) e [fontTools](https://github.com/fonttools/fonttools).

> **Cosa non fa:** produce testo ricercabile e selezionabile *sotto* l'immagine della pagina. Non è un editor di PDF e non ricostruisce layout e font come la funzione "Modifica PDF" di Acrobat Pro.

## Funzioni

- OCR con Tesseract (default `ita+eng`), correzione automatica di inclinazione e orientamento
- Pulizia della scansione con `unpaper` (`--clean`) e rimozione dello sfondo (`--remove-background`)
- Compressione JBIG2 (senza perdite) delle scansioni e ottimizzazione aggressiva delle immagini con `--max-compress`
- Elaborazione di un singolo file o di un'intera cartella
- Compressione di PDF già testuali con Ghostscript, tenendo il risultato **solo se più piccolo**
- `--dedup-font`: unisce i font incorporati identici (senza perdite)
- `--font-aggressivo`: riduce i font TrueType, con verifica automatica del risultato

## Requisiti

- Linux, Python 3.10 o superiore
- Programmi di sistema: `tesseract` (con i dati delle lingue), `ghostscript`, `unpaper`, `pngquant`, `poppler`
- Opzionale: `jbig2enc` per la compressione JBIG2 delle scansioni (senza, i file risultano più grandi)

Cosa serve per ogni modalità:

| Modalità | Requisiti |
|---|---|
| OCR | `ocrmypdf`, `tesseract` (+ `unpaper` per `--clean`) |
| `--solo-compressione` | `ghostscript` |
| `--dedup-font` | + `pikepdf` |
| `--font-aggressivo` | + `pikepdf`, `fonttools`, `pillow`, `poppler` (per la verifica) |

## Installazione

### Manjaro / Arch

```bash
sudo pacman -S tesseract tesseract-data-ita tesseract-data-eng unpaper ghostscript pngquant poppler
yay -S jbig2enc        # opzionale (AUR)

python -m venv ~/venvs/pdfocr
source ~/venvs/pdfocr/bin/activate
pip install ocrmypdf fonttools pillow
```

`pikepdf` viene installato insieme a `ocrmypdf`.

### Debian / Ubuntu

```bash
sudo apt install tesseract-ocr tesseract-ocr-ita tesseract-ocr-eng unpaper ghostscript pngquant poppler-utils
sudo apt install jbig2     # opzionale

python3 -m venv ~/venvs/pdfocr
source ~/venvs/pdfocr/bin/activate
pip install ocrmypdf fonttools pillow
```

### Con pipx

```bash
pipx install ocrmypdf
pipx inject ocrmypdf fonttools pillow
~/.local/share/pipx/venvs/ocrmypdf/bin/python pdfvac.py scan.pdf
```

Lo script va lanciato con il Python dell'ambiente pipx, altrimenti non trova `ocrmypdf`.

## Uso

### OCR su scansioni

```bash
python pdfvac.py scan.pdf                         # -> scan_ocr.pdf
python pdfvac.py scan.pdf -o out.pdf -l ita+eng   # nome dell'output e lingue
python pdfvac.py scan.pdf --clean                 # + pulizia con unpaper
python pdfvac.py scan.pdf --clean --remove-background   # scansioni a colori
python pdfvac.py scan.pdf --max-compress          # compressione aggressiva delle immagini
python pdfvac.py scan.pdf --gs                    # + passata Ghostscript
python pdfvac.py scan.pdf --pdfa                  # output PDF/A
python pdfvac.py scan.pdf --redo-ocr              # PDF con testo: rifa solo l'OCR
python pdfvac.py scan.pdf --force-ocr             # rasterizza tutto e rifa l'OCR
python pdfvac.py cartella/ -d output/ --clean     # tutti i PDF di una cartella
```

### PDF già testuali (senza OCR)

```bash
python pdfvac.py scan.pdf --solo-compressione                  # -> scan_compresso.pdf
python pdfvac.py scan.pdf --solo-compressione --preset printer # qualità delle immagini
python pdfvac.py scan.pdf --dedup-font                         # + unisce i font identici
python pdfvac.py scan.pdf --font-aggressivo                    # + riduce i font
```

`--dedup-font` e `--font-aggressivo` attivano da soli `--solo-compressione`; `--font-aggressivo` include `--dedup-font`.

## Opzioni

| Opzione | Descrizione |
|---|---|
| `-o, --output` | File di output (solo con un file singolo) |
| `-d, --outdir` | Cartella di output (default: accanto all'originale) |
| `-l, --lang` | Lingue Tesseract (default `ita+eng`) |
| `-j, --jobs` | Processi paralleli (default: automatico) |
| `--clean` | Pulizia con `unpaper` (rumore, bordi neri) |
| `--remove-background` | Sbianca lo sfondo (scansioni a colori) |
| `--no-deskew` | Non raddrizzare le pagine |
| `--no-rotate` | Non correggere l'orientamento |
| `--max-compress` | Compressione aggressiva delle immagini (`optimize 3` di ocrmypdf, con perdita di qualità). Il JBIG2 lossy è stato rimosso da ocrmypdf |
| `--gs` | Passata extra Ghostscript dopo l'OCR |
| `--pdfa` | Output PDF/A |
| `--force-ocr` / `--redo-ocr` | Rifare l'OCR su PDF che hanno già del testo (si escludono a vicenda) |
| `--solo-compressione` | Nessun OCR: solo Ghostscript |
| `--preset` | Qualità delle immagini con `--solo-compressione`: `screen`, `ebook` (default), `printer`, `prepress` |
| `--dedup-font` | Unisce i font incorporati identici |
| `--font-aggressivo` | Riduce i font TrueType (include `--dedup-font`) |

Con una cartella in ingresso, i file `*_ocr.pdf` e `*_compresso.pdf` già prodotti vengono saltati.

## Come funziona `--font-aggressivo`

Molti PDF generati da programmi incorporano gli stessi font più volte (per esempio una copia per pagina), e ogni copia contiene hinting, tabelle di sostituzione dei glifi e altri dati inutili per la sola visualizzazione.

Lo script:

1. unisce i font identici;
2. nei font TrueType *semplici* toglie hinting e tabelle superflue e tiene solo i glifi usati, mantenendo le tabelle `cmap` da cui dipende il collegamento codice-glifo.

I font CID (Identity-H) non vengono toccati.

Il file ridotto sostituisce quello precedente solo se è più piccolo **e** supera una verifica:

- il testo estratto è identico;
- poppler non segnala errori nel rendering;
- l'inchiostro è simile in ciascun riquadro di una griglia 24×24 sulla pagina, così un testo sparito in una zona (per esempio le intestazioni) viene intercettato.

Se la verifica fallisce, si ripiega sulla sola deduplicazione.

### Esempio indicativo

PDF di 2 pagine, generato da iTextSharp con font Calibri incorporati:

| Passaggio | Dimensione |
|---|---|
| Originale | 253 KB |
| Ghostscript (`--solo-compressione`) | 91 KB |
| + `--dedup-font` | 62 KB |
| + `--font-aggressivo` | 39 KB |

I risultati dipendono molto dal file: se i font pesano poco, il guadagno sarà minore.

## Limiti

- Con `--font-aggressivo` il testo non è più modificabile con i font incorporati: va bene per leggere e stampare. Controlla comunque a occhio il PDF finale.
- La verifica automatica riduce il rischio di errori ma non lo azzera.
- Il comando di `--solo-compressione` non crea alcun file se il risultato non è più piccolo dell'originale.
- Sviluppato e provato su Linux; Windows e macOS non sono stati testati.

## Risoluzione dei problemi

| Messaggio | Causa e rimedio |
|---|---|
| `Manca ocrmypdf` | Installa `ocrmypdf` nell'ambiente che usi per lanciare lo script (con pipx, usa il suo Python) |
| `Manca Ghostscript` | Installa `ghostscript` dal gestore di pacchetti |
| `jbig2enc non trovato` | Solo un avviso: funziona, ma le scansioni risultano più grandi |
| `Testo gia' presente` | Il PDF ha già un livello di testo: usa `--redo-ocr` o `--force-ocr` |
| `Riduzione font scartata` | La verifica ha bocciato `--font-aggressivo`: il file è stato lasciato con la sola deduplicazione |

## Note sulla privacy

Lo script elabora i file in locale e non invia nulla in rete. Se apri una issue, non allegare PDF con dati personali: usa un documento di prova.

## Licenza

GNU General Public License v3.0. Le dipendenze hanno le proprie licenze: verificale prima di ridistribuire.

## Contribuire

Segnalazioni e pull request sono benvenute. Per un bug, indica il comando usato, la versione di Python e di `ocrmypdf`, e il messaggio di errore completo.
