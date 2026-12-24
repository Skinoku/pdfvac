#!/usr/bin/env bash
# Launches pdfedit, installing missing Python dependencies first.
#   ./pdfedit.sh [file.pdf]             open the editor
#   ./pdfedit.sh clearscan file.pdf ... run ClearScan from the command line
#   ./pdfedit.sh install                add pdfedit and its icons to the application menu
# PDFEDIT_VENV selects the virtualenv (default: ./ocrmypdf if present, else ./.venv).
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${PDFEDIT_VENV:-}" ]]; then
    venv="$PDFEDIT_VENV"
elif [[ -x "$root/ocrmypdf/bin/python" ]]; then
    venv="$root/ocrmypdf"  # the venv pdfvac already uses
else
    venv="$root/.venv"
fi
py="$venv/bin/python"

if [[ ! -x "$py" ]]; then
    base="$(command -v python3 || command -v python || true)"
    if [[ -z "$base" ]] || ! "$base" -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
        echo "pdfedit needs Python 3.10 or newer." >&2
        exit 1
    fi
    echo "Creating virtualenv in $venv"
    "$base" -m venv "$venv"
fi

dependencies_ok() {
    "$py" - "$root/requirements-pdfedit.txt" 2>/dev/null <<'EOF'
import sys
from importlib.metadata import version

import pymupdf, PySide6.QtWidgets, numpy, cv2, fontTools, uharfbuzz, yaml, PIL, ocrmypdf, pikepdf
from packaging.requirements import Requirement

with open(sys.argv[1]) as f:
    wanted = [Requirement(line.strip()) for line in f if line.strip()]
sys.exit(not all(r.specifier.contains(version(r.name), prereleases=True) for r in wanted))
EOF
}
if ! dependencies_ok; then
    echo "Installing Python dependencies into $venv"
    "$py" -m pip install --upgrade pip >/dev/null
    "$py" -m pip install -r "$root/requirements-pdfedit.txt"
fi

hint() {
    if command -v pacman >/dev/null; then echo "sudo pacman -S $1"
    elif command -v apt-get >/dev/null; then echo "sudo apt install $2"
    elif command -v dnf >/dev/null; then echo "sudo dnf install $3"
    elif command -v brew >/dev/null; then echo "brew install $4"
    fi
}
if ! command -v tesseract >/dev/null; then
    echo "warning: tesseract not found, ClearScan will not work. Install it with:" >&2
    echo "  $(hint 'tesseract tesseract-data-eng tesseract-data-ita tesseract-data-osd' \
        'tesseract-ocr tesseract-ocr-eng tesseract-ocr-ita' \
        'tesseract tesseract-langpack-eng tesseract-langpack-ita tesseract-osd' 'tesseract tesseract-lang')" >&2
fi
if ! command -v fc-list >/dev/null; then
    echo "warning: fc-list not found, pdfedit cannot find any font. Install fontconfig." >&2
fi

install_desktop() {
    local data="${XDG_DATA_HOME:-$HOME/.local/share}" exec_path icon size
    # Desktop entries need quoted-argument escaping, then string escaping of the backslashes.
    exec_path="$(printf '%s' "$root/pdfedit.sh" | sed -e 's/[\\"`$]/\\&/g' -e 's/\\/\\\\/g' -e 's/%/%%/g')"
    for icon in "$root"/pdfvac-logo/hicolor/*/apps/pdfvac.*; do
        size="$(basename "$(dirname "$(dirname "$icon")")")"
        install -Dm644 "$icon" "$data/icons/hicolor/$size/apps/${icon##*/}"
    done
    mkdir -p "$data/applications"
    cat > "$data/applications/pdfedit.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=pdfedit
GenericName=PDF Editor
GenericName[it]=Editor PDF
Exec="$exec_path" %f
Icon=pdfvac
Terminal=false
Categories=Office;
MimeType=application/pdf;
StartupWMClass=pdfedit
EOF
    if command -v update-desktop-database >/dev/null; then
        update-desktop-database "$data/applications" || true
    fi
    echo "Installed $data/applications/pdfedit.desktop"
}

case "${1:-}" in
    install) install_desktop; exit ;;
    clearscan|edit|-h|--help) ;;
    *) set -- edit "$@" ;;
esac
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
exec "$py" -m pdfedit "$@"
