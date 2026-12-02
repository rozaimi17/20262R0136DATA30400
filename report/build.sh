#!/usr/bin/env bash
set -euo pipefail
REPORT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$REPORT_DIR"
mkdir -p build
if [[ -n "${TECTONIC:-}" ]]; then
    "$TECTONIC" --untrusted --keep-logs --outdir build report.tex
elif command -v tectonic >/dev/null 2>&1; then
    tectonic --untrusted --keep-logs --outdir build report.tex
elif command -v latexmk >/dev/null 2>&1; then
    latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build report.tex
else
    echo "Install Tectonic or a TeX Live/MacTeX distribution, or upload the LaTeX sources to Overleaf." >&2
    exit 1
fi
cp build/report.pdf 2024320312_report.pdf
echo "Created $REPORT_DIR/2024320312_report.pdf"
