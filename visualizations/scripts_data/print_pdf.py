"""Print-quality PDF from a certificate SVG: everything that can be a vector stays a vector, and only what
needs pixels becomes one lossless image. No transparency and no bitmap fonts are left in the PDF.

Image layer (rasterised at --dpi, opaque, no JPEG):
  - elements marked data-print="art" (the white page and the rendered 3D view, see render_cert.py)
  - anything with a filter (blur, glow), a gradient, or a translucent fill
  - any vector shape one of those is drawn over, and any clearly translucent shape lying over them
    (so the stacking order and the blending stay as designed)
Vector layer (on top of the image):
  - all text, as real type with embedded outline fonts
  - lines, frames, rings, leader lines, legend symbols, the top/side view drawings ...
    with their opacity baked into a solid colour (as printed on white paper)

Two print problems this avoids:
  - Transparency: printer drivers "flatten" it by rasterising the area, often at low resolution, text included.
  - Bitmap glyphs: librsvg's macOS font backend (CoreText) writes some glyphs as tiny Type3 bitmaps;
    the fontconfig backend (PANGOCAIRO_BACKEND=fc) embeds every glyph as an outline.
Fonts are mapped to the faces the certificates have always been rendered with (librsvg could not load
Hoefler Text or Big Caslon: their stacks fell back to Baskerville and Times), so the look does not change.

    python print_pdf.py certificate.svg certificate.pdf [--dpi 600]
render_cert.py --all uses make_print_pdf() for every certificate.
"""
import argparse, copy, os, re, subprocess, tempfile
import xml.etree.ElementTree as ET
from PIL import Image

W_MM, H_MM = 297, 210
NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", NS)
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
SHAPES = {"rect", "circle", "ellipse", "line", "polyline", "polygon", "path", "image", "use"}
FONT_MAP = [(re.compile(r"^\s*'?Hoefler Text\b"), "Baskerville, Symbol"),     # what librsvg/CoreText has always
            (re.compile(r"^\s*'?Big Caslon\b"), "Times, Symbol")]            # rendered these stacks with
INF = (-1e9, -1e9, 1e9, 1e9)


def local(tag): return tag.split("}")[-1]

def fnum(x, d=0.0):
    try: return float(x)
    except (TypeError, ValueError): return d

def hex_rgb(c):
    c = (c or "").strip().lower()
    if c == "white": return (255, 255, 255)
    if c == "black": return (0, 0, 0)
    m = re.fullmatch(r"#([0-9a-f]{3}|[0-9a-f]{6})", c)
    if not m: return None
    h = m.group(1)
    if len(h) == 3: h = "".join(ch * 2 for ch in h)
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))

def on_bg(c, a, bg="#ffffff"):
    rgb, b = hex_rgb(c), hex_rgb(bg) or (255, 255, 255)
    if rgb is None: return None
    return "#%02x%02x%02x" % tuple(round(bb + a * (v - bb)) for v, bb in zip(rgb, b))

def solid_fill(el, anc):
    """Colour of a plain opaque filled rect (page, panel), else None: what lies under it is just that colour."""
    if local(el.tag) != "rect" or el.get("filter"): return None
    f = fill_of(el, anc)
    return f if hex_rgb(f) and fill_alpha(el, anc) >= 0.999 and inherited(el, anc, "stroke", "none") == "none" else None


def units(root):
    """Drawable units in paint order: (element, ancestors, (dx, dy), or None if transformed otherwise)."""
    out = []
    def walk(el, anc, off):
        for ch in el:
            t = local(ch.tag)
            if t in ("defs", "title", "style", "metadata"): continue
            o = off
            tr = ch.get("transform")
            if tr is not None and o is not None:
                m = re.fullmatch(r"\s*translate\(\s*([-\d.e]+)[\s,]*([-\d.e]*)\s*\)\s*", tr)
                o = (o[0] + fnum(m.group(1)), o[1] + fnum(m.group(2))) if m else None
            if t == "g" and not (ch.get("filter") or ch.get("data-print") == "art"):
                walk(ch, anc + [ch], o)
            else:
                out.append((ch, anc, o))
    walk(root, [], (0.0, 0.0))
    return out

def bbox(el, off):
    """Rough bounding box incl. stroke (and blur, for filtered groups); INF when unknown."""
    if off is None: return INF
    t = local(el.tag); sw = fnum(el.get("stroke-width"), 1.0) / 2 + 1
    g = lambda k: fnum(el.get(k))
    if t == "rect": b = (g("x"), g("y"), g("x") + g("width"), g("y") + g("height"))
    elif t == "circle": b = (g("cx") - g("r"), g("cy") - g("r"), g("cx") + g("r"), g("cy") + g("r"))
    elif t == "ellipse": b = (g("cx") - g("rx"), g("cy") - g("ry"), g("cx") + g("rx"), g("cy") + g("ry"))
    elif t == "line": b = (min(g("x1"), g("x2")), min(g("y1"), g("y2")), max(g("x1"), g("x2")), max(g("y1"), g("y2")))
    elif t in ("polyline", "polygon", "path"):
        d = el.get("points") or el.get("d") or ""
        if t == "path" and re.search(r"[a-df-ln-y]", d): return INF        # relative / curved commands: unknown
        v = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", d)]
        if len(v) < 2: return INF
        xs, ys = v[0::2], v[1::2]; b = (min(xs), min(ys), max(xs), max(ys))
    elif t == "image": b = (g("x"), g("y"), g("x") + g("width"), g("y") + g("height"))
    elif t == "g":
        bs = [bbox(c, off) for c in el.iter() if c is not el and local(c.tag) in SHAPES]
        if not bs: return (0, 0, 0, 0)
        b = (min(x[0] for x in bs), min(x[1] for x in bs), max(x[2] for x in bs), max(x[3] for x in bs))
        if any(x == INF for x in bs): return INF
        sw = 70 if el.get("filter") else 0                                # blur spreads beyond the shapes
        return (b[0] - sw, b[1] - sw, b[2] + sw, b[3] + sw)              # children already carry the offset
    else: return INF
    return (b[0] + off[0] - sw, b[1] + off[1] - sw, b[2] + off[0] + sw, b[3] + off[1] + sw)

def overlap(a, b): return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

def outline_hits(el, b, art_b):
    """For an unfilled rect (a frame), only its outline band can be covered."""
    if local(el.tag) != "rect": return overlap(b, art_b)
    sw = fnum(el.get("stroke-width"), 1.0) + 2
    inner = (b[0] + sw, b[1] + sw, b[2] - sw, b[3] - sw)
    inside = art_b[0] >= inner[0] and art_b[1] >= inner[1] and art_b[2] <= inner[2] and art_b[3] <= inner[3]
    return overlap(b, art_b) and not inside

def inherited(el, anc, key, default):
    for e in [el] + anc[::-1]:
        if e.get(key) is not None: return e.get(key)
    return default

def group_alpha(anc):
    a = 1.0
    for e in anc: a *= fnum(e.get("opacity"), 1.0)
    return a

def fill_of(el, anc):
    return "none" if local(el.tag) in ("line", "image") else inherited(el, anc, "fill", "#000000")

def fill_alpha(el, anc):
    return group_alpha(anc) * fnum(el.get("opacity"), 1.0) * fnum(inherited(el, anc, "fill-opacity", "1"), 1.0)


def classify(us):
    """'text', 'vec' or 'art' per unit, plus whether an art unit hides what lies under it."""
    kind, covers = [], []
    for el, anc, off in us:
        t = local(el.tag)
        if t == "text":
            kind.append("text"); covers.append(False); continue
        fill, stroke, fa = fill_of(el, anc), inherited(el, anc, "stroke", "none"), fill_alpha(el, anc)
        filled = fill != "none" and fa > 0
        art = bool(t == "g" or el.get("filter") or el.get("data-print") == "art" or t in ("image", "use")
                   or "url(" in fill or "url(" in stroke or (filled and fa < 0.999)
                   or (filled and hex_rgb(fill) is None) or (stroke != "none" and hex_rgb(stroke) is None))
        kind.append("art" if art else "vec")
        covers.append(bool(art and (el.get("data-print") == "art" or "url(" in fill or (filled and fa >= 0.95))))
    return kind, covers

def alpha_of(el, anc):
    """Lowest effective alpha of the element's visible fill / stroke."""
    ga = group_alpha(anc) * fnum(el.get("opacity"), 1.0)
    a = [1.0]
    if fill_of(el, anc) != "none": a.append(ga * fnum(inherited(el, anc, "fill-opacity", "1"), 1.0))
    if inherited(el, anc, "stroke", "none") != "none": a.append(ga * fnum(inherited(el, anc, "stroke-opacity", "1"), 1.0))
    return min(a) if len(a) > 1 else ga

def resolve_order(us, kind, covers, see_through=0.8):
    """The vector layer lies above the image, so stacking is kept by moving shapes into the image until stable:
      - a vector shape that any image element was painted over (later in the SVG) becomes image;
      - a clearly translucent vector shape (alpha < see_through) over image content becomes image, so it
        still blends with what is under it, unless all that is under it is a plain solid fill (the page, a panel):
        then it stays vector, with its colour mixed against that fill.
    Returns the kinds and, per vector shape, the colour to bake its opacity against."""
    B = [bbox(el, off) for el, _, off in us]
    A = [alpha_of(el, anc) if k == "vec" else 1.0 for (el, anc, _), k in zip(us, kind)]
    changed = True
    while changed:
        changed = False
        later = []
        for i in range(len(us) - 1, -1, -1):
            if kind[i] == "vec":
                el = us[i][0]
                hit = any((outline_hits(el, B[i], h) if local(el.tag) == "rect" and fill_of(el, us[i][1]) == "none"
                           else overlap(B[i], h)) for h in later)
                if hit: kind[i] = "art"; changed = True
            if kind[i] == "art": later.append(B[i])
        earlier, bg = [], {}
        for i in range(len(us)):
            if kind[i] == "vec":
                under = [(h, c) for h, c in earlier if overlap(B[i], h)]
                solid = [c for _, c in under if c]
                if A[i] < see_through and any(c is None for _, c in under):
                    kind[i] = "art"; changed = True
                else:
                    bg[i] = solid[-1] if solid else "#ffffff"
            if kind[i] == "art": earlier.append((B[i], solid_fill(*us[i][:2])))
    return kind, bg

def bake(el, anc, bg="#ffffff", black_text=False):
    """Solid colours instead of opacity (mixed against what lies under it), fonts mapped.
    black_text: small type (< 40 units, ~11 pt) in pure black, printed with black toner only."""
    ga = group_alpha(anc) * fnum(el.get("opacity"), 1.0)
    is_text = local(el.tag) == "text"
    for e in [el] + ([c for c in el.iter() if c is not el] if is_text else []):
        chain = anc + ([el] if e is not el else [])
        for key in ("fill", "stroke"):
            if e is el: col = inherited(el, anc, key, "#000000" if key == "fill" else "none")
            else: col = e.get(key)
            if key == "fill" and local(e.tag) == "line": continue
            if col is None or col == "none": continue
            a = ga * fnum(inherited(e, chain, key + "-opacity", "1"), 1.0)
            if a < 0.999:
                c2 = on_bg(col, a, bg)
                if c2: col = c2
            e.set(key, col)
            e.set(key + "-opacity", "1")
        if "opacity" in e.attrib: e.set("opacity", "1")
        if black_text and local(e.tag) in ("text", "tspan"):
            size = fnum(e.get("font-size") or el.get("font-size"), 22)
            if size < 40 and (e.get("fill") or "").lower() not in ("", "none", "#ffffff", "white"): e.set("fill", "#000000")
        if local(e.tag) in ("text", "tspan") and e.get("font-family"):
            for pat, rep in FONT_MAP:
                if pat.search(e.get("font-family")): e.set("font-family", rep)


def split(svg_text, black_text=False):
    root = ET.fromstring(svg_text)
    us = units(root)
    kind, covers = classify(us)
    kind, bg = resolve_order(us, kind, covers)
    for i, (el, _, _) in enumerate(us): el.set("data-u", str(i))
    art, vec = copy.deepcopy(root), copy.deepcopy(root)
    for el, _, _ in us: del el.attrib["data-u"]
    for tree, want in ((art, "art"), (vec, "not-art")):
        parent = {c: p for p in tree.iter() for c in p}
        for el in list(tree.iter()):
            u = el.get("data-u")
            if u is None: continue
            is_art = kind[int(u)] == "art"
            if (want == "art") != is_art: parent[el].remove(el)
            elif want == "art": del el.attrib["data-u"]
    for el, anc, _ in units(vec):
        u = el.attrib.pop("data-u", None)
        bake(el, anc, bg.get(int(u), "#ffffff") if u is not None else "#ffffff", black_text)
    for g_ in vec.iter():                                            # group opacity is baked into the children
        if local(g_.tag) == "g" and "opacity" in g_.attrib: del g_.attrib["opacity"]
    return art, vec, {k: kind.count(k) for k in ("text", "vec", "art")}


def make_print_pdf(svg_path, pdf_path, dpi=600, verbose=False, black_text=False):
    src = open(svg_path, encoding="utf-8").read()
    m = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', src); VW, VH = float(m.group(1)), float(m.group(2))
    art, vec, stats = split(src, black_text)
    with tempfile.TemporaryDirectory() as tmp:
        art_svg, art_png = os.path.join(tmp, "art.svg"), os.path.join(tmp, "art.png")
        ET.ElementTree(art).write(art_svg, encoding="utf-8", xml_declaration=True)
        subprocess.run(["rsvg-convert", "-b", "#ffffff", "-w", str(round(W_MM / 25.4 * dpi)), "-h", str(round(H_MM / 25.4 * dpi)),
                        art_svg, "-o", art_png], check=True)
        Image.open(art_png).convert("RGB").save(art_png)                      # opaque: no soft mask in the PDF

        at = next((i for i, c in enumerate(vec) if local(c.tag) == "defs"), -1) + 1
        vec.insert(at, ET.Element(f"{{{NS}}}image", {"x": "0", "y": "0", "width": f"{VW:g}", "height": f"{VH:g}",
                                                    "preserveAspectRatio": "none", "href": "art.png"}))
        # the page is rounded to 842 x 595 pt; a white backing fills the hair the art does not cover
        vec.insert(at, ET.Element(f"{{{NS}}}rect", {"x": "-20", "y": "-20", "width": f"{VW + 40:g}",
                                                   "height": f"{VH + 40:g}", "fill": "#ffffff"}))
        vec_svg = os.path.join(tmp, "print.svg")
        ET.ElementTree(vec).write(vec_svg, encoding="utf-8", xml_declaration=True)
        env = dict(os.environ, PANGOCAIRO_BACKEND="fc", LC_ALL="en_US.UTF-8")  # outline fonts, no Type3 bitmaps
        # 72 dpi: 1 px = 1 pt, so the mm page size becomes A4 in the PDF
        subprocess.run(["rsvg-convert", "-f", "pdf", "-d", "72", "-p", "72", vec_svg, "-o", pdf_path], check=True, env=env)
    if verbose: print(pdf_path, stats)
    return pdf_path

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("svg"); ap.add_argument("pdf")
    ap.add_argument("--dpi", type=int, default=600)
    ap.add_argument("--black-text", action="store_true", help="small type in pure black (black toner only)")
    a = ap.parse_args()
    make_print_pdf(a.svg, a.pdf, a.dpi, verbose=True, black_text=a.black_text)
