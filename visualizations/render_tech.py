"""Technical / architectural node sheet of the LBI GlowNetwork (A4 landscape SVG).

One node is highlighted. The sheet shows
  (1) a perspective view (fixed camera, identical on every sheet),
  (2) a top view (plan) and (3) a side view (elevation) at a true scale, arranged in
      third-angle projection (plan above elevation, sharing the horizontal axis),
plus a connection schedule, legend and title block. Only the highlighted node and its
direct neighbours are named. Wherever the highlighted node or one of its bars is hidden
behind other parts it is drawn as a dashed hidden line, so it can be found in every view.

usage: python render_tech.py model.3dm out.svg [--node NAME] [--color pink|orange|blue]
       [--lengths hl|all|none] [--az A --el E --dist D] [--side-from -x|+x|-y|+y] [--scale 25]
"""
import argparse, json, math, os, datetime
import numpy as np
import rhino3dm

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("out")
ap.add_argument("--names", default=os.path.join(HERE, "node_names.json"))
ap.add_argument("--node", default="Scientific Advisory Board", help="name of the highlighted node")
ap.add_argument("--color", default="blue")
ap.add_argument("--lengths", default="hl", choices=["hl", "all", "none"],
                help="bar-length labels in the perspective: highlighted node's bars only, all, none")
# camera chosen once for ALL sheets: minimises node occlusion over the whole network
ap.add_argument("--az", type=float, default=130); ap.add_argument("--el", type=float, default=35)
ap.add_argument("--dist", type=float, default=3400)
ap.add_argument("--side-from", default="-x", choices=["-x", "+x", "-y", "+y"], help="viewer position of the side view")
ap.add_argument("--scale", type=float, default=25, help="1:N scale of top and side view")
ap.add_argument("--node-scale", type=float, default=1.6); ap.add_argument("--bar-scale", type=float, default=1.3)
a = ap.parse_args()

NEON = {"pink": ("#ff2d95", "#ffc2e0", "#b0005e"), "orange": ("#ff6a00", "#ffd0a8", "#b84000"),
        "blue": ("#00a8f0", "#bfeaff", "#005fa8")}
neon, neon_lt, neon_dk = NEON[a.color]
FONT = "Helvetica, Arial, sans-serif"
INK, INK2, INK3 = "#111111", "#444444", "#8a8a8a"
unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)

# ---------------------------------------------------------------- model
m = rhino3dm.File3dm.Read(a.model)
layer = {i: l.FullPath for i, l in enumerate(m.Layers)}
P, ids, segs, breps = [], [], [], []
for o in m.Objects:
    g, L = o.Geometry, layer[o.Attributes.LayerIndex]
    if L == "V04.1_points":
        P.append([g.Location.X, g.Location.Y, g.Location.Z]); ids.append(str(o.Attributes.Id))
    elif L == "V04.1_lines":
        s, e = g.PointAtStart, g.PointAtEnd; segs.append(([s.X, s.Y, s.Z], [e.X, e.Y, e.Z]))
    elif L == "V04.1_nodes" and isinstance(g, rhino3dm.Brep):
        breps.append(g)
P = np.array(P)
names_by_id = json.load(open(a.names, encoding="utf-8"))
NAME = [names_by_id.get(i, f"#{k}") for k, i in enumerate(ids)]
snap = lambda x: int(np.linalg.norm(P - np.array(x), axis=1).argmin())
E = sorted({tuple(sorted((snap(s), snap(e)))) for s, e in segs})
E = [e for e in E if e[0] != e[1]]
deg = np.zeros(len(P), int)
for i, j in E: deg[i] += 1; deg[j] += 1
hl = NAME.index(a.node)
NB = sorted({j for e in E if hl in e for j in e if j != hl}, key=lambda k: NAME[k].lower())
blen = lambda i, j: float(np.linalg.norm(P[i] - P[j]))

# ---------------------------------------------------------------- icosahedra (size from the model's node solids)
PHI = (1 + 5 ** 0.5) / 2
def ico_normals():
    v = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            v += [(0, s1 / PHI, s2 * PHI), (s1 / PHI, s2 * PHI, 0), (s2 * PHI, 0, s1 / PHI)]
    v = np.array(v, float); return v / np.linalg.norm(v, axis=1)[:, None]

def planes_from_brep(B, centre):
    out = []
    for f in B.Faces:
        if not f.IsPlanar(): continue
        du, dv = f.Domain(0), f.Domain(1); u, v = (du.T0 + du.T1) / 2, (dv.T0 + dv.T1) / 2
        n, p = f.NormalAt(u, v), f.PointAt(u, v)
        n = np.array([n.X, n.Y, n.Z]); n /= np.linalg.norm(n); d = (np.array([p.X, p.Y, p.Z]) - centre) @ n
        if d < 0: n, d = -n, -d
        if d >= 3 and not any(n @ q > 0.999 for q, _ in out): out.append((n, d))
    return out

def polytope(planes):
    N = np.array([n for n, _ in planes]); D = np.array([d for _, d in planes]); V = []
    for i in range(len(N)):
        for j in range(i + 1, len(N)):
            for k in range(j + 1, len(N)):
                A = N[[i, j, k]]
                if abs(np.linalg.det(A)) < 1e-6: continue
                x = np.linalg.solve(A, D[[i, j, k]])
                if np.all(N @ x <= D + 1e-6) and not any(np.linalg.norm(x - y) < 1e-4 for y in V): V.append(x)
    V = np.array(V); faces = []
    for n, d in zip(N, D):
        idx = [t for t in range(len(V)) if abs(V[t] @ n - d) < 1e-4]
        c = V[idx].mean(0); e1 = V[idx[0]] - c; e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
        idx.sort(key=lambda t: math.atan2((V[t] - c) @ e2, (V[t] - c) @ e1)); faces.append((n, idx))
    return V, faces

node_planes = {}
for B in breps:
    Vb = np.array([[v.Location.X, v.Location.Y, v.Location.Z] for v in B.Vertices])
    if not len(Vb): continue
    c = Vb.mean(0); k = int(np.linalg.norm(P - c, axis=1).argmin())
    if np.linalg.norm(P[k] - c) < 20 and k not in node_planes:
        pl = planes_from_brep(B, P[k])
        if len(pl) >= 12: node_planes[k] = pl
POLY = []
for k in range(len(P)):
    pl = node_planes.get(k)
    if pl is None: pl = [(n, 14.3) for n in ico_normals()]
    elif len(pl) != 20: pl = [(n, max(d for _, d in pl)) for n in ico_normals()]   # hub -> same-size icosahedron
    V, faces = polytope([(n, d * a.node_scale) for n, d in pl]); POLY.append((V + P[k], faces))
NODE_R = np.array([np.linalg.norm(V - P[k], axis=1).max() for k, (V, _) in enumerate(POLY)])
NODE_IN = NODE_R / 1.2584
H_BAR = 12.0 * a.bar_scale / 2

# ---------------------------------------------------------------- page layout (0.1 mm units)
W, H = 2970, 2100
FR = (200, 100, 2870, 2000)                       # drawing frame (ISO: 20 mm filing margin left)
XV, YV, YB = 1960, 870, 1640                      # column split, top/side split, bottom strip
PNL_P = (FR[0], FR[1], XV, YB)                    # (1) perspective
PNL_T = (XV, FR[1], FR[2], YV)                    # (2) top view
PNL_S = (XV, YV, FR[2], YB)                       # (3) side view
PNL_L = (FR[0], YB, 1000, FR[3])                  # legend
PNL_C = (1000, YB, XV, FR[3])                     # connection schedule
TB = (XV, YB, FR[2], FR[3])                       # title block

bmin, bmax = P.min(0), P.max(0); c = (bmin + bmax) / 2
corners = np.array([[x, y, z] for x in (bmin[0], bmax[0]) for y in (bmin[1], bmax[1]) for z in (bmin[2], bmax[2])])

class View:
    def __init__(s, fwd, rgt=None, eye=None):
        s.fwd = unit(fwd); s.eye = eye; s.persp = eye is not None
        s.rgt = unit(np.cross(s.fwd, [0, 0, 1]) if rgt is None else rgt); s.up = np.cross(s.rgt, s.fwd)
        s.LW = unit(-0.55 * s.rgt + 0.75 * s.up - 0.45 * s.fwd)     # light from upper left, in view space
        s.F, s.off = 1.0, np.zeros(2)
    def raw(s, X):
        X = np.atleast_2d(X)
        if s.persp:
            Q = X - s.eye; z = Q @ s.fwd
            return np.stack([(Q @ s.rgt) / z, -(Q @ s.up) / z], 1), z
        return np.stack([X @ s.rgt, -(X @ s.up)], 1), X @ s.fwd
    def proj(s, X):
        r, z = s.raw(X); return r * s.F + s.off, z
    def k(s, z):                                   # page units per mm at depth z
        return s.F / z if s.persp else s.F + 0 * z
    def vd(s, p):                                  # unit vector from p towards the viewer
        return unit(s.eye - p) if s.persp else -s.fwd

azr, elr = math.radians(a.az), math.radians(a.el)
VP = View(-np.array([math.cos(elr) * math.cos(azr), math.cos(elr) * math.sin(azr), math.sin(elr)]),
          eye=c + a.dist * np.array([math.cos(elr) * math.cos(azr), math.cos(elr) * math.sin(azr), math.sin(elr)]))
SIDE_FROM = {"-x": [-1, 0, 0], "+x": [1, 0, 0], "-y": [0, -1, 0], "+y": [0, 1, 0]}[a.side_from]
VS = View(-np.array(SIDE_FROM, float))
VT = View([0, 0, -1], rgt=VS.rgt)                  # plan shares the elevation's horizontal axis (third angle)

# ---------------------------------------------------------------- svg helpers
defs, body = [], []
f2 = lambda v: f"{v:.1f}"
pts = lambda arr: " ".join(f"{x:.1f},{y:.1f}" for x, y in arr)
def hexmix(c1, c2, t):
    t = min(max(t, 0), 1); x_ = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]; y_ = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(p + (q - p) * t):02x}" for p, q in zip(x_, y_))
def hull(p2):
    p = sorted(map(tuple, p2))
    cr = lambda o, a_, b_: (a_[0]-o[0])*(b_[1]-o[1]) - (a_[1]-o[1])*(b_[0]-o[0])
    lo_, hi_ = [], []
    for q in p:
        while len(lo_) >= 2 and cr(lo_[-2], lo_[-1], q) <= 0: lo_.pop()
        lo_.append(q)
    for q in reversed(p):
        while len(hi_) >= 2 and cr(hi_[-2], hi_[-1], q) <= 0: hi_.pop()
        hi_.append(q)
    return np.array(lo_[:-1] + hi_[:-1])
def line(p, q, col=INK, w=1.0, extra=""):
    return f'<line x1="{f2(p[0])}" y1="{f2(p[1])}" x2="{f2(q[0])}" y2="{f2(q[1])}" stroke="{col}" stroke-width="{w}" stroke-linecap="round"{extra}/>'
def text(x, y, s, size=22, anchor="start", col=INK, weight="normal", rot=None, halo=0, extra=""):
    """Text; halo>0 first draws a white outlined copy underneath (works in every SVG renderer)."""
    tr = f' transform="rotate({rot:.1f} {f2(x)} {f2(y)})"' if rot is not None else ""
    s = s.replace("&", "&amp;").replace("<", "&lt;")
    t = (f'<text x="{f2(x)}" y="{f2(y)}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
         f'text-anchor="{anchor}"{tr}{extra}')
    out = f'{t} fill="#ffffff" stroke="#ffffff" stroke-width="{halo}" stroke-linejoin="round">{s}</text>' if halo else ""
    return out + f'{t} fill="{col}">{s}</text>'
def tw(s, size, bold=False):                       # rough text width
    return size * (0.57 if bold else 0.52) * len(s)
def ov(r, s):
    return max(0, min(r[2], s[2]) - max(r[0], s[0])) * max(0, min(r[3], s[3]) - max(r[1], s[1]))
def seg_rect(p, q, r):
    x0, y0, x1, y1 = r
    if max(p[0], q[0]) < x0 or min(p[0], q[0]) > x1 or max(p[1], q[1]) < y0 or min(p[1], q[1]) > y1: return False
    for t in np.linspace(0, 1, 24):
        x, y = p + (q - p) * t
        if x0 <= x <= x1 and y0 <= y <= y1: return True
    return False
def seg_x(p1, p2, p3, p4):
    d = lambda a_, b_, c_: (c_[0]-a_[0])*(b_[1]-a_[1]) - (c_[1]-a_[1])*(b_[0]-a_[0])
    return (d(p3, p4, p1) * d(p3, p4, p2) < 0) and (d(p1, p2, p3) * d(p1, p2, p4) < 0)
def upright(ang):
    if ang > 90: ang -= 180
    if ang <= -90: ang += 180
    return ang
_cid = [0]
def clip_id():
    _cid[0] += 1; return f"hid{_cid[0]}"

# ---------------------------------------------------------------- solids
def bar_geom(i, j):
    A, B = P[i], P[j]; ax_ = (B - A) / np.linalg.norm(B - A)
    A = A + ax_ * NODE_IN[i]; B = B - ax_ * NODE_IN[j]          # bars end at the node surface
    u = np.array([0., 0, 1]) - ax_[2] * ax_
    if np.linalg.norm(u) < 0.3: u = np.array([1., 0, 0]) - ax_[0] * ax_
    u /= np.linalg.norm(u); v = np.cross(ax_, u)
    o4 = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
    CA = np.array([A + H_BAR * (s * u + t * v) for s, t in o4]); CB = np.array([B + H_BAR * (s * u + t * v) for s, t in o4])
    return A, B, ax_, CA, CB, [v, -u, -v, u]

def bar(v, i, j, lw=1.0):
    A, B, ax_, CA, CB, normals = bar_geom(i, j)
    sa, _ = v.proj(CA); sb, _ = v.proj(CB)
    vd = v.vd((A + B) / 2)
    front = [n @ vd > 1e-6 for n in normals]
    hot = hl in (i, j)
    base, dark = (neon_lt, neon_dk) if hot else ("#ffffff", INK)
    out = []
    for f, n in enumerate(normals):
        if not front[f]: continue
        q = [sa[f], sa[(f + 1) % 4], sb[(f + 1) % 4], sb[f]]
        tone = 0.0 if n @ v.LW > 0.2 else (0.10 if n @ v.LW > -0.3 else 0.22)
        col = hexmix(base, "#9aa5b0" if not hot else neon, tone)
        out.append(f'<polygon points="{pts(q)}" fill="{col}" stroke="{col}" stroke-width="0.6"/>')
    for capC, nrm in ((CA, -ax_), (CB, ax_)):                    # visible end caps
        if nrm @ v.vd(capC.mean(0)) > 1e-6:
            out.append(f'<polygon points="{pts(v.proj(capC)[0])}" fill="{hexmix(base, "#9aa5b0", 0.15)}" stroke="{dark}" stroke-width="{1.2 * lw:.2f}" stroke-linejoin="round"/>')
    for e in range(4):
        fa, fb = (e - 1) % 4, e
        if front[fa] and front[fb]: out.append(line(sa[e], sb[e], INK3 if not hot else neon_dk, 0.8 * lw))
        elif front[fa] or front[fb]: out.append(line(sa[e], sb[e], dark, 1.4 * lw))
    return "".join(out), hull(np.vstack([sa, sb]))

def node(v, k, lw=1.0):
    V, faces = POLY[k]; sv, _ = v.proj(V); hot = k == hl
    out = []
    for n, idx in faces:
        if n @ v.vd(V[idx].mean(0)) <= 0: continue
        dif = max(0.0, n @ v.LW)
        if hot:
            col = hexmix(neon_dk, neon_lt, 0.15 + 0.85 * dif); edge = hexmix(neon_lt, "#ffffff", 0.5)
        else:
            col = hexmix("#b9c1c9", "#ffffff", 0.25 + 0.75 * dif); edge = INK3
        out.append(f'<polygon points="{pts(sv[idx])}" fill="{col}" stroke="{edge}" stroke-width="{0.8 * lw:.2f}" stroke-linejoin="round"/>')
    h = hull(sv)
    out.append(f'<polygon points="{pts(h)}" fill="none" stroke="{neon_dk if hot else INK}" stroke-width="{2.4 * lw:.2f}" stroke-linejoin="round"/>')
    return "".join(out), h

def scene(v, lw=1.0):
    """Depth-sorted solids + hidden-line overlay for the highlighted node, its bars and its neighbours."""
    S, Z = v.proj(P)
    items = []
    for i, j in E:
        svg, h = bar(v, i, j, lw); items.append(((Z[i] + Z[j]) / 2, svg, h, ("bar", i, j)))
    for k in range(len(P)):
        svg, h = node(v, k, lw); items.append((Z[k] - NODE_R[k] * 0.5 * (1 if not v.persp else 1), svg, h, ("node", k)))
    items.sort(key=lambda t: -t[0])
    out = [it[1] for it in items]
    box = lambda h: (h[:, 0].min(), h[:, 1].min(), h[:, 0].max(), h[:, 1].max())
    for n, (_, _, h, tag) in enumerate(items):
        if tag[0] == "node" and tag[1] == hl: style = "hl"
        elif tag[0] == "bar" and hl in tag[1:]: style = "hl"
        elif tag[0] == "node" and tag[1] in NB: style = "nb"
        else: continue
        mine = set(tag[1:])
        occ = []
        for _, _, h2, t2 in items[n + 1:]:
            if tag[0] == "node" and t2[0] == "bar" and tag[1] in t2[1:]: continue      # own bars
            if tag[0] == "bar" and mine & set(t2[1:]): continue                          # end nodes, sibling bars
            if ov(box(h), box(h2)) > 0: occ.append(h2)
        if not occ: continue
        cid = clip_id()
        defs.append(f'<clipPath id="{cid}">' + "".join(f'<polygon points="{pts(q)}"/>' for q in occ) + "</clipPath>")
        if style == "hl":
            sty = f'fill="{neon_lt}" fill-opacity="0.45" stroke="{neon_dk}" stroke-width="{2.2 * lw:.2f}" stroke-dasharray="{9 * lw:.1f} {5 * lw:.1f}"'
        else:
            sty = f'fill="#ffffff" fill-opacity="0.55" stroke="{INK2}" stroke-width="{1.4 * lw:.2f}" stroke-dasharray="{7 * lw:.1f} {4 * lw:.1f}"'
        out.append(f'<g clip-path="url(#{cid})"><polygon points="{pts(h)}" {sty} stroke-linejoin="round"/></g>')
    return out, S, Z

# ---------------------------------------------------------------- dimensioning (architectural ticks)
def tick(p, d, col=INK, L_=11, w=2.6):
    d = unit(d); n = np.array([-d[1], d[0]]); t = unit(d + n) * L_
    return line(p - t, p + t, col, w)

def dim_line(pa, pb, qa, qb, label, col=INK2, tcol=INK, size=22, placed=None):
    """Extension lines pa->qa, pb->qb (with gap), dimension line qa-qb with ticks, text above the line."""
    out = []
    for p, q in ((pa, qa), (pb, qb)):
        d = q - p; Ld = np.linalg.norm(d)
        if Ld > 1: out.append(line(p + d * min(10 / Ld, 0.3), q + unit(d) * 14, col, 0.9))
    out += [line(qa, qb, col, 1.1), tick(qa, qb - qa, col), tick(qb, qb - qa, col)]
    d = qb - qa; ang = upright(math.degrees(math.atan2(d[1], d[0])))
    n = np.array([math.sin(math.radians(ang)), -math.cos(math.radians(ang))])         # "above" the text baseline
    Ls = np.linalg.norm(d); wdt = tw(label, size)
    mid = (qa + qb) / 2
    if Ls < wdt + 30:                                # short segment: text outside, beyond the end that points away
        mid = qb + unit(d) * (wdt / 2 + 22)
    tp = mid + n * 8
    out.append(text(tp[0], tp[1], label, size, "middle", tcol, "normal", ang, halo=7))
    if placed is not None:
        hw = wdt / 2 + 6
        placed.append((mid[0] - hw, mid[1] - hw * abs(d[1]) / Ls - size, mid[0] + hw, mid[1] + hw * abs(d[1]) / Ls + size))
    return "".join(out)

# ---------------------------------------------------------------- labels (highlighted node + neighbours)
def place_labels(v, S, Rn, bounds, avoid, segs2d, big, small, placed):
    ks = [hl] + sorted(NB, key=lambda k: -deg[k])
    node_rects = [(S[k][0] - Rn[k], S[k][1] - Rn[k], S[k][0] + Rn[k], S[k][1] + Rn[k]) for k in range(len(P))]
    labels = []
    for k in ks:
        s = NAME[k]; bold = deg[k] >= 5 or k == hl; size = big if bold else small
        if k == hl: size = big + 2
        wdt, hgt = tw(s, size, bold) + 10, size * 1.15
        best = None
        for rad in (18, 50, 90, 140, 200, 270, 350, 440):
            rad = Rn[k] + rad
            for angd in range(0, 360, 20):
                d = np.array([math.cos(math.radians(angd)), math.sin(math.radians(angd))])
                ax, ay = S[k] + d * rad
                x0 = ax if d[0] > 0.35 else (ax - wdt if d[0] < -0.35 else ax - wdt / 2)
                y0 = ay - hgt / 2 + d[1] * hgt * 0.5
                r = (x0, y0, x0 + wdt, y0 + hgt)
                if r[0] < bounds[0] or r[2] > bounds[2] or r[1] < bounds[1] or r[3] > bounds[3]: continue
                sc_ = rad * 0.5
                sc_ += sum(ov(r, q) for q in avoid) * 10
                sc_ += sum(ov(r, q) for q in placed) * 4
                sc_ += sum(ov(r, q) for kk, q in enumerate(node_rects) if kk != k) * 3
                sc_ += 70 * sum(seg_rect(p, q, r) for p, q in segs2d)
                anchor = np.array([min(max(S[k][0], r[0]), r[2]), min(max(S[k][1], r[1]), r[3])])
                sc_ += 20 * sum(seg_x(S[k], anchor, p, q) for p, q in segs2d
                                if not (np.allclose(p, S[k]) or np.allclose(q, S[k])))
                sc_ += 600 * sum(seg_x(S[k], anchor, L_[4], L_[5]) for L_ in labels)
                if best is None or sc_ < best[0]: best = (sc_, r, anchor)
        _, r, anchor = best
        placed.append(r); labels.append((k, s, r, bold, S[k].copy(), anchor, size))
    out = []
    for k, s, r, bold, p0, anchor, size in labels:
        hot = k == hl
        if np.linalg.norm(anchor - p0) > 1:
            dvec = unit(anchor - p0); start = p0 + dvec * Rn[k] * 0.55
            out.append(line(start, anchor, neon_dk if hot else INK2, 1.3))
            out.append(f'<circle cx="{f2(start[0])}" cy="{f2(start[1])}" r="4.5" fill="{neon_dk if hot else INK}"/>')
        if hot:
            out.append(f'<rect x="{f2(r[0]-4)}" y="{f2(r[1]-4)}" width="{f2(r[2]-r[0]+8)}" height="{f2(r[3]-r[1]+8)}" rx="6" fill="#fff" stroke="{neon_dk}" stroke-width="2"/>')
        out.append(text(r[0] + 5, r[1] + size * 0.88, s, size, "start", neon_dk if hot else INK, "bold" if bold else "normal", halo=6))
    return out

# ---------------------------------------------------------------- view furniture
def view_title(x, y, num, title, sub):
    out = [f'<circle cx="{x + 26}" cy="{y}" r="26" fill="none" stroke="{INK}" stroke-width="2.4"/>',
           text(x + 26, y + 9, str(num), 26, "middle", INK, "bold"),
           text(x + 68, y - 4, title, 26, "start", INK, "bold"),
           line((x + 68, y + 8), (x + 68 + tw(title, 26, True) + 8, y + 8), INK, 2.4),
           text(x + 68, y + 36, sub, 18, "start", INK2)]
    return "".join(out), (x - 6, y - 32, x + 80 + max(tw(title, 26, True), tw(sub, 18)), y + 46)

def triad(v, o2, Lmax=80, size=20):
    out = []
    for vec, nm in (([1, 0, 0], "X"), ([0, 0, 1], "Z"), ([0, 1, 0], "Y")):
        vec = np.array(vec, float)
        d2 = np.array([vec @ v.rgt, -(vec @ v.up)]) if not v.persp else (lambda q: q[1] - q[0])(v.proj(np.array([c, c + vec * 200.0]))[0])
        if np.linalg.norm(d2) < 1e-6 or (not v.persp and np.linalg.norm(d2) < 0.2):     # axis along the view line
            toward = vec @ v.fwd < 0
            out.append(f'<circle cx="{f2(o2[0])}" cy="{f2(o2[1])}" r="13" fill="#fff" stroke="{INK}" stroke-width="1.8"/>')
            if toward: out.append(f'<circle cx="{f2(o2[0])}" cy="{f2(o2[1])}" r="3.5" fill="{INK}"/>')
            else: out += [line(o2 - 8, o2 + 8, INK, 1.8), line(o2 + [-8, 8], o2 + [8, -8], INK, 1.8)]
            out.append(text(o2[0] - 22, o2[1] + 28, nm, size, "middle", INK, "bold"))
            continue
        d = unit(d2); tip = o2 + d * Lmax
        out.append(line(o2 + (d * 13 if not v.persp else 0), tip, INK, 1.8))
        out.append(f'<polygon points="{pts([tip + d * 16, tip + np.array([-d[1], d[0]]) * 6, tip - np.array([-d[1], d[0]]) * 6])}" fill="{INK}"/>')
        lp = o2 + d * (Lmax + 36); out.append(text(lp[0], lp[1] + size * 0.35, nm, size, "middle", INK, "bold"))
    if v.persp: out.append(f'<circle cx="{f2(o2[0])}" cy="{f2(o2[1])}" r="4.5" fill="{INK}"/>')
    return "".join(out)

# =============================================================== (1) PERSPECTIVE
v = VP
DIM_OFF = 100.0
_cx = bmax[0] if v.eye[0] > c[0] else bmin[0]; _cy = bmax[1] if v.eye[1] > c[1] else bmin[1]
_sx, _sy = np.sign(_cx - c[0]), np.sign(_cy - c[1])
_dimpts = [q + np.array([0, _sy * DIM_OFF, -DIM_OFF * 0.4]) * 1.3 for q in corners if q[1] == _cy and q[2] == bmin[2]]
_dimpts += [q + np.array([_sx * DIM_OFF, 0, -DIM_OFF * 0.4]) * 1.3 for q in corners if q[0] == _cx and q[2] == bmin[2]]
_dimpts += [q + np.array([q[0] - c[0], q[1] - c[1], 0]) / np.linalg.norm([q[0] - c[0], q[1] - c[1]]) * DIM_OFF * 1.6
            for q in corners if not (q[0] == _cx and q[1] == _cy)]
AREA = (PNL_P[0] + 110, PNL_P[1] + 70, PNL_P[2] - 70, PNL_P[3] - 130)
s0, _ = v.raw(np.vstack([P, corners, np.array(_dimpts)]))
lo, hi = s0.min(0), s0.max(0)
v.F = min((AREA[2] - AREA[0]) / (hi - lo)[0], (AREA[3] - AREA[1]) / (hi - lo)[1])
v.off = np.array([(AREA[0] + AREA[2]) / 2, (AREA[1] + AREA[3]) / 2]) - v.F * (lo + hi) / 2

ex = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
sc, _ = v.proj(corners)
body.append("".join(line(sc[p], sc[q], INK3, 1.0, ' stroke-dasharray="28 7 4 7"') for p, q in ex))
out, S, Z = scene(v); body += out
Rn = NODE_R * v.k(Z)

placed, dsegs = [], []
def dim3(A3, B3, o3, label):
    (pa, pb), _ = v.proj(np.array([A3, B3])); (qa, qb), _ = v.proj(np.array([A3 + o3, B3 + o3]))
    dsegs.append((qa, qb))
    return dim_line(pa, pb, qa, qb, label, INK2, INK, 24, placed)
dx, dy, dz = bmax - bmin
X0, X1, Y0, Y1, Z0, Z1 = bmin[0], bmax[0], bmin[1], bmax[1], bmin[2], bmax[2]
cx_ = X1 if v.eye[0] > c[0] else X0; cy_ = Y1 if v.eye[1] > c[1] else Y0
fx_ = X0 if cx_ == X1 else X1; fy_ = Y0 if cy_ == Y1 else Y1
sx, sy = np.sign(cx_ - c[0]), np.sign(cy_ - c[1])
body.append(dim3(np.array([X0, cy_, Z0]), np.array([X1, cy_, Z0]), np.array([0, sy * DIM_OFF, -DIM_OFF * 0.4]), f"{dx:.0f}"))
body.append(dim3(np.array([cx_, Y0, Z0]), np.array([cx_, Y1, Z0]), np.array([sx * DIM_OFF, 0, -DIM_OFF * 0.4]), f"{dy:.0f}"))
zc = min([(fx_, cy_), (cx_, fy_)], key=lambda q: v.proj(np.array([[q[0], q[1], Z0]]))[0][0, 0])   # left-most vertical edge
zo = np.array([zc[0] - c[0], zc[1] - c[1], 0]); zo = zo / np.linalg.norm(zo) * DIM_OFF
body.append(dim3(np.array([zc[0], zc[1], Z0]), np.array([zc[0], zc[1], Z1]), zo, f"{dz:.0f}"))

vt_svg, vt_r = view_title(PNL_P[0] + 40, PNL_P[3] - 62, 1, "PERSPECTIVE",
                          f"camera az {a.az:g}° · el {a.el:g}° · not to scale")
tri_o = np.array([PNL_P[0] + 150, PNL_P[3] - 230.0])
avoid = [vt_r, (tri_o[0] - 150, tri_o[1] - 150, tri_o[0] + 150, tri_o[1] + 120)]
bar2d = [(S[i], S[j]) for i, j in E]

len_svg = []
if a.lengths != "none":
    for (i, j) in E:
        hot = hl in (i, j)
        if a.lengths == "hl" and not hot: continue
        pa, pb = S[i], S[j]; Ls = np.linalg.norm(pb - pa)
        if Ls < 120: continue
        s = f"{blen(i, j):.0f}"
        d = (pb - pa) / Ls; ang = upright(math.degrees(math.atan2(d[1], d[0])))
        n = np.array([-math.sin(math.radians(ang)), math.cos(math.radians(ang))])
        size = 20 if hot else 15; wdt = tw(s, size, hot) + 6
        for t in (0.5, 0.42, 0.58, 0.66, 0.34, 0.74, 0.26, 0.8, None):
            force = t is None and hot and deg[hl] <= 4
            if t is None and not hot: break
            mp = pa + (pb - pa) * (0.5 if t is None else t)
            hw = wdt / 2 + 4
            tp_ = mp - n * (11 if hot else 9); hh = size * 0.6          # bbox of the rotated text box
            ex_, ey_ = hw * abs(d[0]) + hh * abs(d[1]), hw * abs(d[1]) + hh * abs(d[0])
            rr = (tp_[0] - ex_, tp_[1] - ey_, tp_[0] + ex_, tp_[1] + ey_)
            nodes_r = [(S[k][0] - Rn[k], S[k][1] - Rn[k], S[k][0] + Rn[k], S[k][1] + Rn[k]) for k in range(len(P))]
            if not force and (any(ov(rr, q) > 0 for q in placed) or any(ov(rr, q) > 0 for q in nodes_r)): continue
            placed.append(rr)
            tp = mp - n * (11 if hot else 9)
            len_svg.append(text(tp[0], tp[1] + size * 0.35, s, size, "middle", neon_dk if hot else INK2,
                                "bold" if hot else "normal", ang, halo=6))
            break
lab = place_labels(v, S, Rn, (PNL_P[0] + 25, PNL_P[1] + 25, PNL_P[2] - 25, PNL_P[3] - 20), avoid,
                   bar2d + dsegs, 25, 22, placed)
body += len_svg + lab
body.append(triad(v, tri_o, 80, 22))
body.append(vt_svg)

# =============================================================== (2) TOP + (3) SIDE  (true scale, third-angle)
FS = 10.0 / a.scale                                   # page units (0.1 mm) per model mm
def ortho_panel(v, pnl, num, title, sub, vdims):
    """vdims: world axis measured vertically on the page (index), horizontal = page x."""
    v.F = FS
    w_ = (pnl[2] - pnl[0]) - 40 - 150                 # right: chain + overall dims
    s0, _ = v.raw(corners); lo, hi = s0.min(0), s0.max(0)
    cx_p = pnl[0] + 40 + w_ / 2
    hgt = (hi - lo)[1] * FS
    top = pnl[1] + 70
    v.off = np.array([cx_p, top + hgt / 2]) - FS * (lo + hi) / 2
    sc, _ = v.proj(corners)
    x0, y0 = sc[:, 0].min(), sc[:, 1].min(); x1, y1 = sc[:, 0].max(), sc[:, 1].max()
    out = [f'<rect x="{f2(x0)}" y="{f2(y0)}" width="{f2(x1 - x0)}" height="{f2(y1 - y0)}" fill="none" stroke="{INK3}" stroke-width="1.0" stroke-dasharray="28 7 4 7"/>']
    cxm, cym = (x0 + x1) / 2, (y0 + y1) / 2          # centre lines
    out += [line((cxm, y0 - 30), (cxm, y1 + 30), INK3, 0.8, ' stroke-dasharray="40 8 6 8"'),
            line((x0 - 30, cym), (x1 + 30, cym), INK3, 0.8, ' stroke-dasharray="40 8 6 8"')]
    sol, S, Z = scene(v, 0.75); out += sol
    Rn = NODE_R * v.k(Z)
    hp = S[hl]
    placed, dsegs = [], []
    # horizontal chain (inner) + overall (outer), below the box
    ya, yb = y1 + 55, y1 + 105
    for xa_, xb_, col in ((x0, hp[0], neon_dk), (hp[0], x1, INK)):
        if min(abs(hp[0] - x0), abs(hp[0] - x1)) < 15 * FS: break       # node on the box edge: overall dim says it all
        out.append(dim_line(np.array([xa_, y1]), np.array([xb_, y1]), np.array([xa_, ya]), np.array([xb_, ya]),
                            f"{abs(xb_ - xa_) / FS:.0f}", INK2, col, 19, placed))
        dsegs.append((np.array([xa_, ya]), np.array([xb_, ya])))
    if min(abs(hp[0] - x0), abs(hp[0] - x1)) >= 15 * FS:
        out.append(line(np.array([hp[0], hp[1] + Rn[hl]]), np.array([hp[0], ya + 14]), neon_dk, 1.0, ' stroke-dasharray="6 4"'))
    out.append(dim_line(np.array([x0, ya]), np.array([x1, ya]), np.array([x0, yb]), np.array([x1, yb]),
                        f"{(x1 - x0) / FS:.0f}", INK2, INK, 19, placed))
    dsegs.append((np.array([x0, yb]), np.array([x1, yb])))
    # vertical chain + overall, right of the box
    xa, xb = x1 + 55, x1 + 105
    for ya_, yb_, col in ((y1, hp[1], neon_dk), (hp[1], y0, INK)):
        if min(abs(hp[1] - y0), abs(hp[1] - y1)) < 15 * FS: break
        out.append(dim_line(np.array([x1, ya_]), np.array([x1, yb_]), np.array([xa, ya_]), np.array([xa, yb_]),
                            f"{abs(yb_ - ya_) / FS:.0f}", INK2, col, 19, placed))
        dsegs.append((np.array([xa, ya_]), np.array([xa, yb_])))
    if min(abs(hp[1] - y0), abs(hp[1] - y1)) >= 15 * FS:
        out.append(line(np.array([hp[0] + Rn[hl], hp[1]]), np.array([xa + 14, hp[1]]), neon_dk, 1.0, ' stroke-dasharray="6 4"'))
    out.append(dim_line(np.array([xa, y1]), np.array([xa, y0]), np.array([xb, y1]), np.array([xb, y0]),
                        f"{(y1 - y0) / FS:.0f}", INK2, INK, 19, placed))
    dsegs.append((np.array([xb, y1]), np.array([xb, y0])))
    vt, vr = view_title(pnl[0] + 40, pnl[3] - 62, num, title, sub)
    tri = np.array([pnl[2] - 95, pnl[3] - 95.0])
    avoid = [vr, (tri[0] - 110, tri[1] - 110, tri[0] + 80, tri[1] + 70)]
    bar2d = [(S[i], S[j]) for i, j in E]
    out += place_labels(v, S, Rn, (pnl[0] + 20, pnl[1] + 20, pnl[2] - 20, pnl[3] - 15), avoid,
                        bar2d + dsegs, 21, 19, placed)
    out.append(triad(v, tri, 50, 19)); out.append(vt)
    return out

axn = lambda vec: ("−" if vec @ np.array([1, 1, 1]) < 0 else "+") + "XYZ"[int(np.abs(vec).argmax())]
body += ortho_panel(VT, PNL_T, 2, "TOP VIEW", f"plan · scale 1:{a.scale:g}", 0)
body += ortho_panel(VS, PNL_S, 3, "SIDE VIEW", f"elevation from {axn(np.array(SIDE_FROM))} · scale 1:{a.scale:g}", 2)

# =============================================================== connection schedule
x0, y0, x1, y1 = PNL_C
xs = x0 + 40
esc = lambda t: t.replace("&", "&amp;").replace("<", "&lt;")
body.append(f'<text x="{xs}" y="{y0 + 50}" font-family="{FONT}" font-size="22" font-weight="bold" fill="{INK}">CONNECTIONS   '
            f'<tspan fill="{neon_dk}">{esc(NAME[hl])}  ·  {len(NB)} link{"s" if len(NB) != 1 else ""}</tspan></text>')
rel = P[hl] - bmin
body.append(text(xs, y0 + 82, f"Node centre from box origin (min X, Y, Z):  X {rel[0]:.0f}   Y {rel[1]:.0f}   Z {rel[2]:.0f} mm", 17, "start", INK2))
rows = sorted(NB, key=lambda k: NAME[k].lower())
per = 8 if len(rows) > 8 else len(rows)
nblk = (len(rows) + per - 1) // per if rows else 1
bw = (x1 - x0 - 80 - (nblk - 1) * 40) / nblk
for b in range(nblk):
    bx = xs + b * (bw + 40); ty = y0 + 118; rh = min(29, (y1 - 25 - ty - 30) / max(per, 1))
    cA, cB = bx + 46, bx + bw - 8
    body.append(text(bx, ty + 20, "#", 14, "start", INK2, "bold"))
    body.append(text(cA, ty + 20, "NODE", 14, "start", INK2, "bold"))
    body.append(text(bx + bw * 0.66, ty + 20, "LINKS", 14, "end", INK2, "bold"))
    body.append(text(cB, ty + 20, "BAR c/c [mm]", 14, "end", INK2, "bold"))
    body.append(line((bx, ty + 30), (bx + bw, ty + 30), INK, 1.6))
    for r_, k in enumerate(rows[b * per:(b + 1) * per]):
        yy = ty + 30 + (r_ + 1) * rh
        n_ = b * per + r_ + 1
        bold = deg[k] >= 5
        body.append(text(bx, yy - 8, f"{n_:02d}", 17, "start", INK2))
        body.append(text(cA, yy - 8, NAME[k], 18, "start", INK, "bold" if bold else "normal"))
        body.append(text(bx + bw * 0.66, yy - 8, f"{deg[k]}", 17, "end", INK2))
        body.append(text(cB, yy - 8, f"{blen(hl, k):.0f}", 18, "end", neon_dk, "bold"))
        body.append(line((bx, yy), (bx + bw, yy), INK3, 0.6))

# =============================================================== legend
lx, ly = PNL_L[0] + 40, PNL_L[1] + 50
body.append(text(lx, ly, "LEGEND", 22, "start", INK, "bold"))
y = ly + 46
def ico_icon(cx, cy, r, hot=False):
    V, faces = polytope([(n, 1.0) for n in ico_normals()]); V = V * r / np.linalg.norm(V[0])
    R_ = np.array([VP.rgt, -VP.up, VP.fwd])
    out = []
    for n, idx in faces:
        if (R_ @ n)[2] >= 0: continue
        q = (V[idx] @ R_.T)[:, :2] + [cx, cy]; dif = max(0, n @ VP.LW)
        col = hexmix(neon_dk, neon_lt, .2 + .8 * dif) if hot else hexmix("#b9c1c9", "#ffffff", .25 + .75 * dif)
        out.append(f'<polygon points="{pts(q)}" fill="{col}" stroke="{neon_lt if hot else INK3}" stroke-width="0.6"/>')
    q = hull((V @ R_.T)[:, :2] + [cx, cy])
    out.append(f'<polygon points="{pts(q)}" fill="none" stroke="{neon_dk if hot else INK}" stroke-width="2"/>')
    return "".join(out)
body.append(ico_icon(lx + 25, y - 8, 19)); body.append(text(lx + 70, y, "Node — icosahedron, 3D-printed (PLA, frosted)", 18, "start", INK2))
y += 44
body.append(f'<polygon points="{pts([(lx, y-18), (lx+52, y-18), (lx+52, y+2), (lx, y+2)])}" fill="#fff" stroke="{INK}" stroke-width="1.8"/>')
body.append(f'<polygon points="{pts([(lx, y-18), (lx+52, y-18), (lx+58, y-24), (lx+6, y-24)])}" fill="#e9edf0" stroke="{INK}" stroke-width="1.2"/>')
body.append(text(lx + 70, y, "Link — acrylic bar, square 12 × 12 mm", 18, "start", INK2))
y += 44
body.append(ico_icon(lx + 25, y - 8, 19, True)); body.append(text(lx + 70, y, f"Highlighted node + its links: {NAME[hl]}", 18, "start", neon_dk, "bold"))
y += 44
body.append(f'<rect x="{lx}" y="{y - 22}" width="52" height="24" fill="{neon_lt}" fill-opacity="0.45" stroke="{neon_dk}" stroke-width="2" stroke-dasharray="9 5"/>')
body.append(text(lx + 70, y, "Hidden behind other parts (dashed)", 18, "start", INK2))
y += 40
body.append(text(lx, y, "Labels: highlighted node + direct neighbours · bold = hub (≥ 5 links)", 16, "start", INK2))
y += 28
body.append(text(lx, y, f"Nodes ×{a.node_scale:g}, bars ×{a.bar_scale:g} for legibility · dimensions to node centres [mm]", 16, "start", INK2))

# =============================================================== frame, panel lines, title block
body.append(line((XV, FR[1]), (XV, YB), INK, 2.0))
body.append(line((XV, YV), (FR[2], YV), INK, 2.0))
body.append(line((FR[0], YB), (FR[2], YB), INK, 3.0))
body.append(line((PNL_C[0], YB), (PNL_C[0], FR[3]), INK, 1.5))
body.append(f'<rect x="{FR[0]}" y="{FR[1]}" width="{FR[2]-FR[0]}" height="{FR[3]-FR[1]}" fill="none" stroke="{INK}" stroke-width="5"/>')
x0, y0, x1, y1 = TB
body.append(f'<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" fill="none" stroke="{INK}" stroke-width="3.5"/>')
rows_y = [y0, y0 + 134, y0 + 247, y1]
for yy in rows_y[1:-1]: body.append(line((x0, yy), (x1, yy), INK, 1.5))
def cell(xa, xb, ya, yb, lab, val, vs=22, bold=False, col=INK):
    out = [text(xa + 12, ya + 24, lab, 13, "start", INK2)]
    out.append(text(xa + 12, yb - 18, val, vs, "start", col, "bold" if bold else "normal"))
    if xa > x0: out.insert(0, line((xa, ya), (xa, yb), INK, 1.5))
    return "".join(out)
body.append(text(x0 + 16, y0 + 56, "LBI GlowNetwork", 44, "start", INK, "bold"))
body.append(f'<text x="{x0 + 16}" y="{y0 + 102}" font-family="{FONT}" font-size="24" fill="{INK2}">Node sheet  —  '
            f'<tspan fill="{neon_dk}" font-weight="bold">{esc(NAME[hl])}</tspan></text>')
cols = [x0, x0 + 170, x0 + 340, x0 + 490, x1]
for (xa, xb), (lab, val) in zip(zip(cols, cols[1:]), [("NODES", f"{len(P)}"), ("LINKS", f"{len(E)}"),
                                                      ("UNITS", "mm"), ("SCALE", f"1:{a.scale:g}  ·  persp. n.t.s.")]):
    body.append(cell(xa, xb, rows_y[1], rows_y[2], lab, val))
cols3 = [x0, x0 + 340, x0 + 560, x1]
for (xa, xb), (lab, val) in zip(zip(cols3, cols3[1:]), [("SOURCE", "LBI_GlowNetwork.3dm  (V04.1)"),
                                                        ("DATE", datetime.date.today().isoformat()),
                                                        ("SHEET", f"{hl + 1:02d} / {len(P)}   ·   A4")]):
    body.append(cell(xa, xb, rows_y[2], rows_y[3], lab, val, 20))

svg = (f'<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" width="297mm" height="210mm" '
       f'viewBox="0 0 {W} {H}">\n<title>LBI GlowNetwork — node sheet {NAME[hl]}</title>\n<defs>{"".join(defs)}</defs>\n'
       f'<rect width="{W}" height="{H}" fill="#ffffff"/>\n' + "\n".join(body) + "\n</svg>\n")
open(a.out, "w", encoding="utf-8").write(svg)
print(f"wrote {a.out}  (highlight: {NAME[hl]}, {len(NB)} neighbours)")
