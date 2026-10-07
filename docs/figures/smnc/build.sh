#!/usr/bin/env bash
# Run from any directory. Output PDFs are written next to the source files.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
command -v pdflatex >/dev/null 2>&1 || {
  printf 'ERROR: pdfLaTeX is required (TeX Live or MiKTeX).\n' >&2
  exit 1
}
mkdir -p build
for name in smnc_01_motivation_pipeline smnc_02_full_model_integration; do
  pdflatex -interaction=nonstopmode -halt-on-error -file-line-error \
    -output-directory=build "${name}.tex"
  cp -- "build/${name}.pdf" "${name}.pdf"
  printf 'Built: %s.pdf\n' "$name"
done
