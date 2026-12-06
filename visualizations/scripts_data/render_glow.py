"""Render the LBI GlowNetwork (from LBI_GlowNetwork.3dm) as a perspective,
render-style vector illustration on an A4 landscape page (SVG).

Matches the physical model (see pictures_photos/):
  * nodes  - milky, frosted 3D-printed polyhedra. Each node's polyhedron is
             rebuilt from the face planes of its solid in the Rhino model
             (icosahedra; the 11 big hubs are dodecahedra there). By default every
             node is drawn as an icosahedron (hubs keep their size from the model);
             --model-shapes keeps the model's dodecahedral hubs.
  * links  - clear acrylic bars with a square cross-section (12 mm).
One node is highlighted in a neon colour; its light bleeds into the acrylic
bars attached to it (edge-glow).

usage: python render_glow.py model.3dm out.svg [--node N] [--color pink|orange|blue]
       [--seed S] [--dark] [--model-shapes] [--az A --el E --dist D]
       [--node-scale K] [--bar MM]
"""
import argparse, random, math
import numpy as np
import rhino3dm

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("out")
ap.add_argument("--node", type=int); ap.add_argument("--color")
ap.add_argument("--seed", type=int); ap.add_argument("--az", type=float, default=-30)
ap.add_argument("--el", type=float, default=25); ap.add_argument("--dist", type=float, default=3400)
ap.add_argument("--dark", action="store_true")
ap.add_argument("--model-shapes", action="store_true", help="keep the model's dodecahedral hubs instead of icosahedra")
ap.add_argument("--node-scale", type=float, default=1.6, help="exaggerate node size for legibility on A4")
ap.add_argument("--bar", type=float, default=12.0, help="bar cross-section in mm (physical: 12)")
ap.add_argument("--bar-scale", type=float, default=1.6, help="exaggerate bar width for legibility on A4")
a = ap.parse_args()

# ---------------------------------------------------------------- model
m = rhino3dm.File3dm.Read(a.model)
layer = {i: l.FullPath for i, l in enumerate(m.Layers)}
P, segs, breps = [], [], []
for o in m.Objects:
    g, L = o.Geometry, layer[o.Attributes.LayerIndex]
    if L == "V04.1_points":
        P.append([g.Location.X, g.Location.Y, g.Location.Z])
    elif L == "V04.1_lines":
        s, e = g.PointAtStart, g.PointAtEnd
        segs.append(([s.X, s.Y, s.Z], [e.X, e.Y, e.Z]))
    elif L == "V04.1_nodes" and isinstance(g, rhino3dm.Brep):
        breps.append(g)
P = np.array(P)
snap = lambda x: int(np.linalg.norm(P - np.array(x), axis=1).argmin())
E = sorted({tuple(sorted((snap(s), snap(e)))) for s, e in segs})
E = [e for e in E if e[0] != e[1]]
deg = np.zeros(len(P), int)
for i, j in E: deg[i] += 1; deg[j] += 1

# ---------------------------------------------------------------- node polyhedra
PHI = (1 + 5 ** 0.5) / 2
def ico_normals():
    """Face normals of an icosahedron = vertex directions of a dodecahedron."""
    v = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            v += [(0, s1 / PHI, s2 * PHI), (s1 / PHI, s2 * PHI, 0), (s2 * PHI, 0, s1 / PHI)]
    v = np.array(v, float)
    return v / np.linalg.norm(v, axis=1)[:, None]

def planes_from_brep(B, centre):
    out = []
    for f in B.Faces:
        if not f.IsPlanar(): continue
        du, dv = f.Domain(0), f.Domain(1)
        u, v = (du.T0 + du.T1) / 2, (dv.T0 + dv.T1) / 2
        n, p = f.NormalAt(u, v), f.PointAt(u, v)
        n = np.array([n.X, n.Y, n.Z]); n /= np.linalg.norm(n)
        p = np.array([p.X, p.Y, p.Z]) - centre
        d = p @ n
        if d < 0: n, d = -n, -d
        if d < 3: continue
        if not any(n @ q > 0.999 for q, _ in out): out.append((n, d))
    return out

def polytope(planes):
    """Vertices + ordered faces of the convex polyhedron {x : n.x <= d}."""
    N = np.array([n for n, _ in planes]); D = np.array([d for _, d in planes])
    V = []
    for i in range(len(N)):
        for j in range(i + 1, len(N)):
            for k in range(j + 1, len(N)):
                A = N[[i, j, k]]
                if abs(np.linalg.det(A)) < 1e-6: continue
                x = np.linalg.solve(A, D[[i, j, k]])
                if np.all(N @ x <= D + 1e-6) and not any(np.linalg.norm(x - y) < 1e-4 for y in V):
                    V.append(x)
    V = np.array(V); faces = []
    for n, d in zip(N, D):
        idx = [t for t in range(len(V)) if abs(V[t] @ n - d) < 1e-4]
        if len(idx) < 3: continue
        c = V[idx].mean(0); e1 = V[idx[0]] - c; e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
        idx.sort(key=lambda t: math.atan2((V[t] - c) @ e2, (V[t] - c) @ e1))
        faces.append((n, idx))
    return V, faces

node_planes = {}
for B in breps:
    Vb = np.array([[v.Location.X, v.Location.Y, v.Location.Z] for v in B.Vertices])
    if not len(Vb): continue
    c = Vb.mean(0); k = int(np.linalg.norm(P - c, axis=1).argmin())
    if np.linalg.norm(P[k] - c) > 20 or k in node_planes: continue
    pl = planes_from_brep(B, P[k])
    if len(pl) >= 12: node_planes[k] = pl

ICO_IN = 14.3                          # inradius of the model's icosahedra (mm)
POLY = []
for k in range(len(P)):
    pl = node_planes.get(k)
    if pl is None:                      # no solid in the model -> standard icosahedron
        pl = [(n, ICO_IN) for n in ico_normals()]
    elif len(pl) != 20 and not a.model_shapes:
        # dodecahedral hub -> icosahedron of the same circumradius
        r_out = max(d for _, d in pl) * 1.2584          # dodecahedron circumradius / inradius
        pl = [(n, r_out / 1.2584) for n in ico_normals()]  # icosahedron has the same ratio
    pl = [(n, d * a.node_scale) for n, d in pl]
    V, faces = polytope(pl)
    POLY.append((V + P[k], faces))
NODE_R = np.array([np.linalg.norm(V - P[k], axis=1).max() for k, (V, _) in enumerate(POLY)])
NODE_IN = np.array([np.linalg.norm(POLY[k][0] - P[k], axis=1).max() / 1.2584 for k in range(len(P))])
n_dodec = sum(1 for V, f in POLY if len(f) == 12)
print(f"nodes: {len(P) - n_dodec} icosahedra, {n_dodec} dodecahedra")

H_BAR = a.bar * a.bar_scale / 2         # half width of the square bar

# ---------------------------------------------------------------- camera
W, H = 2970, 2100                       # 0.1 mm units, A4 landscape
c = (P.min(0) + P.max(0)) / 2
az, el = math.radians(a.az), math.radians(a.el)
eye = c + a.dist * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
fwd = (c - eye) / np.linalg.norm(c - eye)
rgt = np.cross(fwd, [0, 0, 1]); rgt /= np.linalg.norm(rgt)
up = np.cross(rgt, fwd)

def proj_raw(X):
    Q = np.atleast_2d(X) - eye
    z = Q @ fwd
    return np.stack([(Q @ rgt) / z, -(Q @ up) / z], 1), z

zf = P[:, 2].min() - 160                # virtual floor below the network
Ldir = np.array([-0.42, 0.26, -1.0])    # light from above, behind the viewer -> shadow falls back
def floor(X):
    t = (zf - X[..., 2]) / Ldir[2]
    return X + t[..., None] * Ldir

s0, _ = proj_raw(np.vstack([P, floor(P)]))
lo, hi = s0.min(0), s0.max(0)
MX, MY = 230, 170
F = min((W - 2 * MX) / (hi - lo)[0], (H - 2 * MY) / (hi - lo)[1]) * 0.93
off = np.array([W / 2, H / 2]) - F * (lo + hi) / 2

def proj(X):
    s, z = proj_raw(X)
    return s * F + off, z

S, Z = proj(P)
Rn = NODE_R * F / Z
zmin, zmax = Z.min(), Z.max()
fog = lambda z: 1 - 0.35 * (z - zmin) / (zmax - zmin)    # depth cue
px = lambda z: F / z                                     # screen units per mm at depth z

# 3D key light: upper left, slightly in front of the viewer
LW = -0.55 * rgt + 0.75 * up - 0.45 * fwd; LW /= np.linalg.norm(LW)
LIGHT = np.array([-0.55, -0.83])        # same light in screen space (y down)

# ---------------------------------------------------------------- highlight
rng = random.Random(a.seed)
NEON = {"pink": ("#ff2d95", "#ff9fd0", "#c4006a"),
        "orange": ("#ff6a00", "#ffc08a", "#d14800"),
        "blue": ("#00b4ff", "#9fe4ff", "#0070d6")}
cname = a.color or rng.choice(list(NEON))
if a.node is None:
    front = [i for i in range(len(P)) if Z[i] < np.median(Z) and deg[i] >= 2]
    hl = rng.choice(front)
else:
    hl = a.node
neon, neon_lt, neon_dk = NEON[cname]
nbrs = {j for i, j in E if i == hl} | {i for i, j in E if j == hl}
print(f"highlight node #{hl} (degree {deg[hl]}) in {cname} {neon}")

# ---------------------------------------------------------------- svg helpers
defs, body = [], []
f2 = lambda v: f"{v:.2f}"
pts = lambda arr: " ".join(f"{x:.2f},{y:.2f}" for x, y in arr)
gid = [0]
def new_id(p):
    gid[0] += 1; return f"{p}{gid[0]}"

def lin_grad(p1, p2, stops):
    i = new_id("g")
    st = "".join(f'<stop offset="{o}" stop-color="{col}" stop-opacity="{op:.3f}"/>' for o, col, op in stops)
    defs.append(f'<linearGradient id="{i}" gradientUnits="userSpaceOnUse" x1="{f2(p1[0])}" y1="{f2(p1[1])}" x2="{f2(p2[0])}" y2="{f2(p2[1])}">{st}</linearGradient>')
    return i

def hexmix(c1, c2, t):
    t = min(max(t, 0), 1)
    a_, b_ = [int(c1[i:i + 2], 16) for i in (1, 3, 5)], [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a_, b_))

def hull(pts2):
    p = sorted(map(tuple, pts2))
    if len(p) < 3: return p
    cross = lambda o, a_, b_: (a_[0]-o[0])*(b_[1]-o[1]) - (a_[1]-o[1])*(b_[0]-o[0])
    lo_, hi_ = [], []
    for q in p:
        while len(lo_) >= 2 and cross(lo_[-2], lo_[-1], q) <= 0: lo_.pop()
        lo_.append(q)
    for q in reversed(p):
        while len(hi_) >= 2 and cross(hi_[-2], hi_[-1], q) <= 0: hi_.pop()
        hi_.append(q)
    return lo_[:-1] + hi_[:-1]

def line(p, q, col, op, w, extra=""):
    return f'<line x1="{f2(p[0])}" y1="{f2(p[1])}" x2="{f2(q[0])}" y2="{f2(q[1])}" stroke="{col}" stroke-opacity="{op:.3f}" stroke-width="{w:.2f}" stroke-linecap="round"{extra}/>'

# ---------------------------------------------------------------- bars (square acrylic)
def bar_geom(i, j):
    A, B = P[i], P[j]
    ax_ = (B - A) / np.linalg.norm(B - A)
    A = A + ax_ * NODE_IN[i] * 0.8      # bars end in the node's socket
    B = B - ax_ * NODE_IN[j] * 0.8
    u = np.array([0., 0, 1]) - ax_[2] * ax_          # keep the bar level: one face points up
    if np.linalg.norm(u) < 0.3:
        u = np.array([1., 0, 0]) - ax_[0] * ax_
    u /= np.linalg.norm(u); v = np.cross(ax_, u)
    off4 = [(+1, +1), (-1, +1), (-1, -1), (+1, -1)]   # corners, counter-clockwise in (u, v)
    CA = np.array([A + H_BAR * (s * u + t * v) for s, t in off4])
    CB = np.array([B + H_BAR * (s * u + t * v) for s, t in off4])
    normals = [v, -u, -v, u]                          # face k between corner k and k+1
    return A, B, CA, CB, normals

def bar(i, j):
    A, B, CA, CB, normals = bar_geom(i, j)
    (pa, pb), (za, zb) = proj(np.array([A, B]))
    sa, _ = proj(CA); sb, _ = proj(CB)
    k = fog((za + zb) / 2)
    mid = (A + B) / 2
    vdir = eye - mid; vdir /= np.linalg.norm(vdir)
    front = [n @ vdir > 0 for n in normals]
    wl = max(1.0, 0.11 * px((za + zb) / 2) * a.bar_scale)   # edge line width
    tint, rim = ("#d3e9ef", "#7f9ca8") if not a.dark else ("#a8d9e8", "#cdeef8")
    out = []
    # faces: back (seen through the glass) first, then front
    for want in (False, True):
        for f, n in enumerate(normals):
            if front[f] != want: continue
            q = [sa[f], sa[(f + 1) % 4], sb[(f + 1) % 4], sb[f]]
            facing = abs(n @ vdir)
            fres = (1 - facing) ** 2
            sheen = max(0.0, n @ LW)
            op = (0.06 + 0.30 * fres + 0.18 * sheen) * k if want else 0.07 * k
            col = hexmix(tint, "#ffffff", 0.3 + 0.7 * sheen)
            out.append(f'<polygon points="{pts(q)}" fill="{col}" fill-opacity="{op:.3f}"/>')
            if want:   # internal reflection line, characteristic of the acrylic bars
                t = 0.28
                p1 = sa[f] * (1 - t) + sa[(f + 1) % 4] * t; p2 = sb[f] * (1 - t) + sb[(f + 1) % 4] * t
                out.append(line(p1, p2, "#ffffff", 0.55 * k * (0.4 + 0.6 * sheen), wl * 0.8))
    # long edges: silhouette = dark rim, front ridge = white highlight, back = faint
    for e in range(4):
        fa, fb = (e - 1) % 4, e          # faces adjacent to corner e
        if front[fa] and front[fb]:
            out.append(line(sa[e], sb[e], "#ffffff", 0.95 * k, wl * 1.3))
        elif front[fa] or front[fb]:
            out.append(line(sa[e], sb[e], rim, 0.42 * k, wl))
        else:
            out.append(line(sa[e], sb[e], rim, 0.15 * k, wl * 0.8))
    # neon edge-glow along bars attached to the highlighted node
    if hl in (i, j):
        src, dst = (pa, pb) if i == hl else (pb, pa)
        sil = hull(np.vstack([sa, sb]))
        cen = np.mean(sil, 0)
        big = [cen + (np.array(p) - cen) * 1.0 for p in sil]
        gw = lin_grad(src, dst, [(0, neon, 0.55), (0.5, neon, 0.18), (1, neon, 0.0)])
        out.insert(0, f'<polygon points="{pts(big)}" fill="url(#{gw})" stroke="url(#{gw})" stroke-width="{wl*14:.1f}" stroke-linejoin="round" filter="url(#soft)"/>')
        gg = lin_grad(src, dst, [(0, neon, 0.85), (0.35, neon, 0.5), (1, neon, 0.14)])
        out.append(f'<polygon points="{pts(sil)}" fill="url(#{gg})"/>')
        gc = lin_grad(src, dst, [(0, "#ffffff", 0.9), (0.6, neon_lt, 0.45), (1, neon_lt, 0.0)])
        out.append(line(pa, pb, f"url(#{gc})", 1, wl * 1.6))
    return "".join(out)

# ---------------------------------------------------------------- nodes (frosted polyhedra)
def node(kk):
    V, faces = POLY[kk]
    sv, zv = proj(V)
    (x, y), z, r = S[kk], Z[kk], Rn[kk]
    q = fog(z)
    wl = max(0.9, 0.09 * px(z) * a.node_scale)
    out = []
    is_hl = kk == hl
    if is_hl:
        rid = new_id("h")
        defs.append(f'<radialGradient id="{rid}" gradientUnits="userSpaceOnUse" cx="{f2(x)}" cy="{f2(y)}" r="{r*4.2:.2f}">'
                    f'<stop offset="0" stop-color="{neon}" stop-opacity="0.75"/><stop offset="0.25" stop-color="{neon}" stop-opacity="0.38"/>'
                    f'<stop offset="0.55" stop-color="{neon}" stop-opacity="0.10"/><stop offset="1" stop-color="{neon}" stop-opacity="0"/></radialGradient>')
        out.append(f'<circle cx="{f2(x)}" cy="{f2(y)}" r="{r*4.2:.2f}" fill="url(#{rid})"/>')
    vis = []
    for n, idx in faces:
        cf = V[idx].mean(0); vd = eye - cf; vd /= np.linalg.norm(vd)
        vis.append(n @ vd > 0)
    # back faces = inside of the milky shell, seen through the front
    for (n, idx), fr in zip(faces, vis):
        if fr: continue
        col = neon_dk if is_hl else ("#dfe5ea" if not a.dark else "#c9d3db")
        out.append(f'<polygon points="{pts(sv[idx])}" fill="{col}" fill-opacity="{(0.9 if is_hl else 0.30) * q:.3f}"/>')
    # front faces
    for (n, idx), fr in zip(faces, vis):
        if not fr: continue
        cf = V[idx].mean(0); vd = eye - cf; vd /= np.linalg.norm(vd)
        diff = max(0.0, n @ LW)
        hv = (LW + vd) / np.linalg.norm(LW + vd); spec = max(0.0, n @ hv) ** 24
        fres = (1 - n @ vd) ** 2
        if is_hl:
            col = hexmix(neon_dk, neon_lt, 0.25 + 0.75 * diff)
            col = hexmix(col, "#ffffff", spec * 0.8)
            op = 0.96
            edge, eop = neon_lt, 0.9
        else:
            b = 0.35 + 0.55 * diff + 0.10 * fres
            col = hexmix("#aeb9c4" if not a.dark else "#8b98a5", "#ffffff", b)
            col = hexmix(col, "#ffffff", spec)
            if kk in nbrs: col = hexmix(col, neon, 0.22)
            op = (0.66 + 0.2 * fres) * q if not a.dark else (0.45 + 0.25 * fres) * q
            edge, eop = "#ffffff", 0.65 * q
        out.append(f'<polygon points="{pts(sv[idx])}" fill="{col}" fill-opacity="{op:.3f}" '
                   f'stroke="{edge}" stroke-opacity="{eop:.3f}" stroke-width="{wl:.2f}" stroke-linejoin="round"/>')
    # silhouette for definition
    sil = hull(sv)
    out.append(f'<polygon points="{pts(sil)}" fill="none" stroke="{neon_dk if is_hl else ("#7f8d9a" if not a.dark else "#e3ebf1")}" '
               f'stroke-opacity="{0.8 if is_hl else 0.55 * q:.3f}" stroke-width="{wl:.2f}" stroke-linejoin="round"/>')
    if is_hl:   # emissive core
        cid = new_id("c")
        defs.append(f'<radialGradient id="{cid}" gradientUnits="userSpaceOnUse" cx="{f2(x)}" cy="{f2(y)}" r="{r*0.75:.2f}">'
                    f'<stop offset="0" stop-color="#ffffff" stop-opacity="0.75"/><stop offset="1" stop-color="{neon_lt}" stop-opacity="0"/></radialGradient>')
        out.append(f'<circle cx="{f2(x)}" cy="{f2(y)}" r="{r*0.75:.2f}" fill="url(#{cid})"/>')
    return "".join(out)

# ---------------------------------------------------------------- background + floor shadows
if a.dark:
    defs.append('<radialGradient id="bg" cx="0.5" cy="0.42" r="0.75"><stop offset="0" stop-color="#2a3038"/>'
                '<stop offset="1" stop-color="#0d1014"/></radialGradient>')
else:
    defs.append('<radialGradient id="bg" cx="0.5" cy="0.38" r="0.8"><stop offset="0" stop-color="#fbfbfc"/>'
                '<stop offset="0.6" stop-color="#eef0f2"/><stop offset="1" stop-color="#d9dde2"/></radialGradient>')
defs.append('<filter id="soft" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="13"/></filter>')
body.append(f'<rect width="{W}" height="{H}" fill="url(#bg)"/>')

shadow = []
zr = np.ptp(P[:, 2])
for i, j in E:
    _, _, CA, CB, _ = bar_geom(i, j)
    hf = 1 - 0.65 * ((P[i, 2] + P[j, 2]) / 2 - P[:, 2].min()) / zr
    shadow.append(f'<polygon opacity="{hf:.2f}" points="{pts(hull(proj(floor(np.vstack([CA, CB])))[0]))}"/>')
for kk, (V, _) in enumerate(POLY):
    hf = 1 - 0.65 * (P[kk, 2] - P[:, 2].min()) / zr
    shadow.append(f'<polygon opacity="{hf:.2f}" points="{pts(hull(proj(floor(V))[0]))}"/>')
body.append(f'<g filter="url(#soft)" fill="#000000" opacity="{0.10 if not a.dark else 0.45}">{"".join(shadow)}</g>')

# ---------------------------------------------------------------- depth-sorted scene
items = []
for i, j in E:
    items.append(((Z[i] + Z[j]) / 2 + 1e-3, bar(i, j)))
for kk in range(len(P)):
    key = Z[kk] - NODE_R[kk] * 0.5
    if kk == hl:
        key = min([key] + [(Z[i] + Z[j]) / 2 for i, j in E if hl in (i, j)]) - 1
    items.append((key, node(kk)))
items.sort(key=lambda t: -t[0])
body += [s for _, s in items]

svg = (f'<?xml version="1.0" encoding="UTF-8"?>\n'
       f'<svg xmlns="http://www.w3.org/2000/svg" width="297mm" height="210mm" viewBox="0 0 {W} {H}">\n'
       f'<title>LBI GlowNetwork</title>\n<defs>{"".join(defs)}</defs>\n' + "\n".join(body) + "\n</svg>\n")
open(a.out, "w").write(svg)
print("wrote", a.out)
