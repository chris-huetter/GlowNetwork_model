#!/bin/sh
# Build the A4 GlowNetwork visualisation (SVG vector master + print PDF).
# Needs: python with rhino3dm + numpy + pillow, and rsvg-convert (librsvg).
# Usage: ./build.sh [python] [extra render_glow.py args, e.g. --node 5 --color blue]
set -e
cd "$(dirname "$0")"
PY=${1:-python3}; [ $# -gt 0 ] && shift
DPI=450
for v in light dark; do
  flag=""; [ $v = dark ] && flag="--dark"
  "$PY" render_glow.py ../LBI_GlowNetwork.3dm GlowNetwork_A4_$v.svg $flag "$@"
  # PDF from a high-res raster: transparent gradients/blur render identically in every viewer & printer
  rsvg-convert -w $((297 * DPI * 10 / 254)) -h $((210 * DPI * 10 / 254)) GlowNetwork_A4_$v.svg -o ${TMPDIR:-/tmp}/glow_$v.png
  "$PY" -c "from PIL import Image; Image.open('${TMPDIR:-/tmp}/glow_$v.png').convert('RGB').save('GlowNetwork_A4_$v.pdf', resolution=$DPI, quality=95, subsampling=0, title='LBI GlowNetwork')"
  rm -f ${TMPDIR:-/tmp}/glow_$v.png
done
