"""Print-quality PDF from a certificate SVG: artwork as a lossless 600 dpi image, all text as real vector type.

A fully vector PDF (rsvg-convert -f pdf) keeps the blur/glow filters in a form some renderers draw wrongly
(macOS Preview shows the glows as solid discs), so the page is split into two layers:
  art  = the SVG with every <text> hidden, rasterised at --dpi and embedded without JPEG compression
  type = the same SVG with everything but <text> hidden (and filters removed), laid over the art as vectors
The result is exactly A4 landscape (297 x 210 mm), fonts embedded.

    python print_pdf.py certificate.svg certificate_print.pdf [--dpi 600]
render_cert.py --all uses make_print_pdf() for every certificate.
"""
import argparse, os, re, subprocess, tempfile
from PIL import Image

W_MM, H_MM = 297, 210

def make_print_pdf(svg_path, pdf_path, dpi=600):
    src = open(svg_path, encoding="utf-8").read()
    m = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', src); VW, VH = float(m.group(1)), float(m.group(2))
    with tempfile.TemporaryDirectory() as tmp:
        art_svg, art_png = os.path.join(tmp, "art.svg"), os.path.join(tmp, "art.png")
        open(art_svg, "w", encoding="utf-8").write(src.replace("<text ", '<text display="none" '))
        subprocess.run(["rsvg-convert", "-w", str(round(W_MM / 25.4 * dpi)), "-h", str(round(H_MM / 25.4 * dpi)),
                        art_svg, "-o", art_png], check=True)
        Image.open(art_png).convert("RGB").save(art_png)                      # opaque: no soft mask in the PDF

        typ = re.sub(r"<(rect|circle|ellipse|line|polyline|polygon|path|image|use)\b", r'<\1 visibility="hidden"', src)  # only the type
        typ = re.sub(r'\s(filter|mask|clip-path)="url\(#[^)]*\)"', "", typ)    # nothing left to filter
        typ = re.sub(r"(</defs>)", rf'\1<rect x="-20" y="-20" width="{VW + 40:g}" height="{VH + 40:g}" fill="#ffffff"/><image x="0" y="0" width="{VW:g}" height="{VH:g}" preserveAspectRatio="none" visibility="visible" href="art.png"/>', typ, count=1)
        typ_svg = os.path.join(tmp, "print.svg")
        open(typ_svg, "w", encoding="utf-8").write(typ)
        # 72 dpi: 1 px = 1 pt, so the mm page size becomes A4 in the PDF (rsvg rounds it to 842 x 595 pt;
        # the white backing fills the hair of page the art does not cover)
        subprocess.run(["rsvg-convert", "-f", "pdf", "-d", "72", "-p", "72", typ_svg, "-o", pdf_path], check=True)
    return pdf_path

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("svg"); ap.add_argument("pdf")
    ap.add_argument("--dpi", type=int, default=600)
    a = ap.parse_args()
    print(make_print_pdf(a.svg, a.pdf, a.dpi))
