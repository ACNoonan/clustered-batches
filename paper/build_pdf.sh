#!/bin/bash
# Build paper/note.pdf from note.md (figures as PNG; LaTeX numbers the figures itself).
set -euo pipefail
cd "$(dirname "$0")"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
sed -e 's#(fig/\([a-z-]*\)\.svg)#(fig/\1.png)#' -e 's#^!\[\*\*Figure [0-9]*\.\*\* #![#' note.md > "$T/note.md"
cp -r fig "$T/"
(cd "$T" && pandoc note.md -o note.pdf --pdf-engine=lualatex \
  -V mainfont="STIX Two Text" -V mainfontfallback="STIX Two Math:" -V mathfont="STIX Two Math" \
  -V monofont="Menlo" -V monofontoptions="Scale=0.82" -V monofontfallback="STIX Two Math:" \
  -V geometry:margin=1in -V fontsize=11pt -V colorlinks=true -V linkcolor=black -V urlcolor=NavyBlue \
  --metadata pdftitle="How many examples is a batch of correlated text worth?")
cp "$T/note.pdf" note.pdf
echo "built $(pwd)/note.pdf"
