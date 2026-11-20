#!/usr/bin/env bash
# Build main.pdf (and supplement.pdf if present) with pdflatex + bibtex.
# Usage: bash paper/build.sh      (works without GNU make, e.g. Git Bash on Windows)
set -e
cd "$(dirname "$0")"
for doc in main supplement; do
  [ -f "$doc.tex" ] || continue
  rm -f "$doc.aux" "$doc.bbl" "$doc.blg"
  pdflatex -interaction=nonstopmode -halt-on-error "$doc.tex" >/dev/null 2>&1 || { echo "$doc: LaTeX error, see $doc.log"; exit 1; }
  if grep -q '\\bibdata' "$doc.aux"; then bibtex "$doc" >/dev/null 2>&1 || true; fi
  pdflatex -interaction=nonstopmode -halt-on-error "$doc.tex" >/dev/null 2>&1
  pdflatex -interaction=nonstopmode -halt-on-error "$doc.tex" >/dev/null 2>&1
  echo "$doc.pdf built"
done
