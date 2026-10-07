#!/usr/bin/env bash
# Build from any current directory. All source paths are relative to this project.
set -euo pipefail
cd "$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

for tool in latexmk pdflatex; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    printf 'Missing %s. Install a TeX Live/MacTeX distribution with latexmk and BibTeX.\n' "$tool" >&2
    exit 1
  fi
done

# Most systems provide bibtex. The .original fallback supports a distribution
# with a broken bibtex alternatives link; it does not change the bibliography.
extra=()
if ! command -v bibtex >/dev/null 2>&1; then
  if command -v bibtex.original >/dev/null 2>&1; then
    extra=(-e '$bibtex = "bibtex.original %O %B";')
  else
    printf 'Missing BibTeX. Install it before building this manuscript.\n' >&2
    exit 1
  fi
fi

exec latexmk "${extra[@]}" -pdf \
  -pdflatex='pdflatex -no-shell-escape %O %S' \
  -interaction=nonstopmode -halt-on-error -file-line-error \
  -recorder -outdir=build nips2026_merge_revised.tex
