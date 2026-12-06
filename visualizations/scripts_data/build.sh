#!/bin/sh
# Build the A4 GlowNetwork visualisations: render style (light/dark), technical node sheet, rendered node sheet (light/dark).
# Needs: python with rhino3dm + numpy + pillow, and rsvg-convert (librsvg).
# Usage: ./build.sh [python] [extra render_glow.py args, e.g. --node 5 --color blue]
set -e
cd "$(dirname "$0")"
PY=${1:-python3}; [ $# -gt 0 ] && shift
DPI=450
for v in light dark; do
  flag=""; [ $v = dark ] && flag="--dark"
  "$PY" render_glow.py ../../LBI_GlowNetwork.3dm GlowNetwork_A4_$v.svg $flag "$@"
  # PDF from a high-res raster: transparent gradients/blur render identically in every viewer & printer
  rsvg-convert -w $((297 * DPI * 10 / 254)) -h $((210 * DPI * 10 / 254)) GlowNetwork_A4_$v.svg -o ${TMPDIR:-/tmp}/glow_$v.png
  "$PY" -c "from PIL import Image; Image.open('${TMPDIR:-/tmp}/glow_$v.png').convert('RGB').save('GlowNetwork_A4_$v.pdf', resolution=$DPI, quality=95, subsampling=0, title='LBI GlowNetwork')"
  rm -f ${TMPDIR:-/tmp}/glow_$v.png
done

# Technical drawing (opaque linework -> true vector PDF; -d/-p 72 keeps the page exactly A4)
"$PY" render_tech.py ../../LBI_GlowNetwork.3dm GlowNetwork_A4_technical.svg
rsvg-convert -f pdf -d 72 -p 72 GlowNetwork_A4_technical.svg -o GlowNetwork_A4_technical.pdf

# Rendered node sheet (same camera + names as the technical sheet), light and dark -> 450 dpi raster PDF
for v in light dark; do
  flag=""; [ $v = dark ] && flag="--dark"
  "$PY" render_node.py ../../LBI_GlowNetwork.3dm GlowNetwork_A4_node_$v.svg $flag
  rsvg-convert -w $((297 * DPI * 10 / 254)) -h $((210 * DPI * 10 / 254)) GlowNetwork_A4_node_$v.svg -o ${TMPDIR:-/tmp}/node_$v.png
  "$PY" -c "from PIL import Image; Image.open('${TMPDIR:-/tmp}/node_$v.png').convert('RGB').save('GlowNetwork_A4_node_$v.pdf', resolution=$DPI, quality=95, subsampling=0, title='LBI GlowNetwork - node sheet')"
  rm -f ${TMPDIR:-/tmp}/node_$v.png
done

# Certificates for every person-node (people.json: person=true) -> certificates/*.pdf (450 dpi)
"$PY" render_cert.py ../../LBI_GlowNetwork.3dm ../certificates --all --light --skip "Stefan Thurner"
gs -q -dNOPAUSE -dBATCH -sDEVICE=pdfwrite -dPassThroughJPEGImages=true -sOutputFile=../GlowNetwork_certificates_all.pdf ../certificates/*.pdf
