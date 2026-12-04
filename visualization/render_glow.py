"""Render the LBI GlowNetwork (from LBI_GlowNetwork.3dm) as a perspective,
render-style vector illustration on an A4 landscape page (SVG -> PDF).

Nodes: milky translucent spheres. Links: clear plexiglass rods.
One node is highlighted in a neon colour, with its light bleeding into the
acrylic rods attached to it (edge-glow).

usage: python render_glow.py model.3dm out.svg [--node N] [--color pink|orange|blue] [--seed S] [--dark]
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
a = ap.parse_args()

# ---------------------------------------------------------------- model
m = rhino3dm.File3dm.Read(a.model)
layer = {i: l.FullPath for i, l in enumerate(m.Layers)}
P, segs = [], []
for o in m.Objects:
    g, L = o.Geometry, layer[o.Attributes.LayerIndex]
    if L == "V04.1_points":
        P.append([g.Location.X, g.Location.Y, g.Location.Z])
    elif L == "V04.1_lines":
        s, e = g.PointAtStart, g.PointAtEnd
        segs.append(([s.X, s.Y, s.Z], [e.X, e.Y, e.Z]))
P = np.array(P)
snap = lambda x: int(np.linalg.norm(P - np.array(x), axis=1).argmin())
E = sorted({tuple(sorted((snap(s), snap(e)))) for s, e in segs})
E = [e for e in E if e[0] != e[1]]
deg = np.zeros(len(P), int)
for i, j in E: deg[i] += 1; deg[j] += 1

NODE_R = 22 + 7 * np.sqrt(deg)      # mm, hubs bigger
ROD_R = 9.5                          # mm (approx. 17 mm acrylic rods)

# ---------------------------------------------------------------- camera
W, H = 2970, 2100                    # 0.1 mm units, A4 landscape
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

# fit network (plus node radii) into the page with margins
zf = P[:, 2].min() - 160            # virtual floor below the network
Ldir = np.array([-0.42, 0.26, -1.0])   # light from above, behind the viewer -> shadow falls back
def floor(X):
    t = (zf - X[..., 2]) / Ldir[2]
    return X + t[..., None] * Ldir
s0, z0 = proj_raw(np.vstack([P, floor(P)]))
lo, hi = s0.min(0), s0.max(0)
MX, MY = 230, 170
F = min((W - 2 * MX) / (hi - lo)[0], (H - 2 * MY) / (hi - lo)[1]) * 0.93
off = np.array([W / 2, H / 2]) - F * (lo + hi) / 2

def proj(X):
    s, z = proj_raw(X)
    return s * F + off, z

S, Z = proj(P)
Rn = NODE_R * F / Z                  # projected node radii
zmin, zmax = Z.min(), Z.max()
fog = lambda z: 1 - 0.35 * (z - zmin) / (zmax - zmin)   # depth cue

# ---------------------------------------------------------------- highlight
rng = random.Random(a.seed)
NEON = {"pink": ("#ff2d95", "#ff9fd0", "#c4006a"),
        "orange": ("#ff6a00", "#ffc08a", "#d14800"),
        "blue": ("#00b4ff", "#9fe4ff", "#0070d6")}
cname = a.color or rng.choice(list(NEON))
if a.node is None:
    # random, but from the front half so the highlight actually reads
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

LIGHT = np.array([-0.55, -0.83])     # screen-space light direction (upper left)

# ---------------------------------------------------------------- background + floor shadows
dark = a.dark
if dark:
    bg = ('<radialGradient id="bg" cx="0.5" cy="0.42" r="0.75"><stop offset="0" stop-color="#2a3038"/>'
          '<stop offset="1" stop-color="#0d1014"/></radialGradient>')
else:
    bg = ('<radialGradient id="bg" cx="0.5" cy="0.38" r="0.8"><stop offset="0" stop-color="#fbfbfc"/>'
          '<stop offset="0.6" stop-color="#eef0f2"/><stop offset="1" stop-color="#d9dde2"/></radialGradient>')
defs.append(bg)
defs.append('<filter id="soft" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="13"/></filter>')
defs.append('<filter id="softer" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="22"/></filter>')
body.append(f'<rect width="{W}" height="{H}" fill="url(#bg)"/>')

shadow = []
sh_col = "#000000" if not dark else "#000000"
sh_op = 0.09 if not dark else 0.45
for i, j in E:
    A, B = proj(floor(P[[i, j]]))[0]
    hf = 1 - 0.65 * ((P[i, 2] + P[j, 2]) / 2 - P[:, 2].min()) / np.ptp(P[:, 2])
    shadow.append(f'<line opacity="{hf:.2f}" x1="{f2(A[0])}" y1="{f2(A[1])}" x2="{f2(B[0])}" y2="{f2(B[1])}" stroke="{sh_col}" stroke-width="{2*ROD_R*F/zmax:.2f}" stroke-linecap="round"/>')
for k in range(len(P)):
    ang = np.linspace(0, 2 * np.pi, 28, endpoint=False)
    ring = floor(P[k]) + np.stack([np.cos(ang), np.sin(ang), 0 * ang], 1) * NODE_R[k] * 1.1
    hf = 1 - 0.65 * (P[k, 2] - P[:, 2].min()) / np.ptp(P[:, 2])
    shadow.append(f'<polygon opacity="{hf:.2f}" points="{pts(proj(ring)[0])}" fill="{sh_col}"/>')
body.append(f'<g filter="url(#soft)" opacity="{sh_op}">{"".join(shadow)}</g>')

# ---------------------------------------------------------------- items
items = []   # (depth, svg)

def rod(i, j):
    (a2, b2), (za, zb) = proj(P[[i, j]])
    ra, rb = ROD_R * F / za, ROD_R * F / zb
    d = b2 - a2; L = np.linalg.norm(d)
    if L < 1e-6: return ""
    d /= L; n = np.array([-d[1], d[0]])
    if n @ LIGHT < 0: n = -n                 # n points towards the light
    poly = [a2 + n * ra, b2 + n * rb, b2 - n * rb, a2 - n * ra]
    mid, rm = (a2 + b2) / 2, (ra + rb) / 2
    k = fog((za + zb) / 2)
    tint, rim = ("#cfe6ec", "#5d808f") if not dark else ("#9fd6e6", "#bfe8f5")
    stops = [(0.00, rim, 0.62 * k), (0.07, "#a9cbd6", 0.30 * k), (0.17, "#ffffff", 0.95 * k),
             (0.24, "#ffffff", 0.35 * k), (0.32, tint, 0.14 * k), (0.70, tint, 0.10 * k),
             (0.86, "#b5d3dc", 0.28 * k), (0.93, "#ffffff", 0.55 * k), (1.00, rim, 0.70 * k)]
    g = lin_grad(mid + n * rm, mid - n * rm, stops)
    out = f'<polygon points="{pts(poly)}" fill="url(#{g})"/>'
    # acrylic edge-glow from the neon node
    if hl in (i, j):
        src, dst = (a2, b2) if i == hl else (b2, a2)
        gg = lin_grad(src, dst, [(0, neon, 0.85), (0.35, neon, 0.45), (1, neon, 0.12)])
        inner = [a2 + n * ra * 0.75, b2 + n * rb * 0.75, b2 - n * rb * 0.75, a2 - n * ra * 0.75]
        gw = lin_grad(src, dst, [(0, neon, 0.55), (0.5, neon, 0.15), (1, neon, 0.0)])
        out = (f'<polygon points="{pts([a2 + n*ra*2.6, b2 + n*rb*2.6, b2 - n*rb*2.6, a2 - n*ra*2.6])}" fill="url(#{gw})" filter="url(#soft)"/>'
               + out + f'<polygon points="{pts(inner)}" fill="url(#{gg})"/>'
               + f'<line x1="{f2((a2+n*ra*0.45)[0])}" y1="{f2((a2+n*ra*0.45)[1])}" x2="{f2((b2+n*rb*0.45)[0])}" y2="{f2((b2+n*rb*0.45)[1])}" stroke="url(#{lin_grad(src, dst, [(0,"#ffffff",0.9),(0.6,neon_lt,0.4),(1,neon_lt,0.0)])})" stroke-width="{rm*0.3:.2f}"/>')
    return out

def sphere(k):
    (x, y), z, r = S[k], Z[k], Rn[k]
    q = fog(z)
    rid = new_id("r")
    hx, hy = x + LIGHT[0] * r * 0.45, y + LIGHT[1] * r * 0.45
    out = []
    if k == hl:
        defs.append(f'<radialGradient id="{rid}h" gradientUnits="userSpaceOnUse" cx="{f2(x)}" cy="{f2(y)}" r="{r*4.2:.2f}">'
                    f'<stop offset="0" stop-color="{neon}" stop-opacity="0.75"/><stop offset="0.25" stop-color="{neon}" stop-opacity="0.38"/>'
                    f'<stop offset="0.55" stop-color="{neon}" stop-opacity="0.10"/><stop offset="1" stop-color="{neon}" stop-opacity="0"/></radialGradient>')
        out.append(f'<circle cx="{f2(x)}" cy="{f2(y)}" r="{r*4.2:.2f}" fill="url(#{rid}h)"/>')
        defs.append(f'<radialGradient id="{rid}" gradientUnits="userSpaceOnUse" cx="{f2(x)}" cy="{f2(y)}" r="{r:.2f}" fx="{f2(x+LIGHT[0]*r*.2)}" fy="{f2(y+LIGHT[1]*r*.2)}">'
                    f'<stop offset="0" stop-color="#ffffff"/><stop offset="0.28" stop-color="{neon_lt}"/>'
                    f'<stop offset="0.72" stop-color="{neon}"/><stop offset="1" stop-color="{neon_dk}"/></radialGradient>')
        out.append(f'<circle cx="{f2(x)}" cy="{f2(y)}" r="{r:.2f}" fill="url(#{rid})" fill-opacity="0.96"/>')
        out.append(f'<circle cx="{f2(x)}" cy="{f2(y)}" r="{r*0.985:.2f}" fill="none" stroke="{neon_lt}" stroke-opacity="0.8" stroke-width="{r*0.05:.2f}"/>')
    else:
        if not dark:
            stops = [(0, "#ffffff", 0.92), (0.40, "#fbfcfd", 0.80), (0.75, "#eef1f4", 0.72), (0.92, "#dde3e8", 0.80), (1, "#bcc6cf", 0.92)]
        else:
            stops = [(0, "#ffffff", 0.55), (0.45, "#e9eef2", 0.30), (0.80, "#d0d9e0", 0.28), (0.93, "#e8eef3", 0.55), (1, "#ffffff", 0.75)]
        st = "".join(f'<stop offset="{o}" stop-color="{cl}" stop-opacity="{op*q:.3f}"/>' for o, cl, op in stops)
        defs.append(f'<radialGradient id="{rid}" gradientUnits="userSpaceOnUse" cx="{f2(x)}" cy="{f2(y)}" r="{r:.2f}" fx="{f2(hx)}" fy="{f2(hy)}">{st}</radialGradient>')
        out.append(f'<circle cx="{f2(x)}" cy="{f2(y)}" r="{r:.2f}" fill="url(#{rid})"/>')
        # shadow side (subsurface falloff away from the light)
        sg = lin_grad((x + LIGHT[0]*r, y + LIGHT[1]*r), (x - LIGHT[0]*r, y - LIGHT[1]*r),
                      [(0, "#ffffff", 0), (0.55, "#9aa8b5", 0), (1, "#6f7f8f", 0.28 * q)])
        out.append(f'<circle cx="{f2(x)}" cy="{f2(y)}" r="{r:.2f}" fill="url(#{sg})"/>')
        if k in nbrs:   # neon light travelling through the rods into neighbour hubs
            defs.append(f'<radialGradient id="{rid}n" gradientUnits="userSpaceOnUse" cx="{f2(x)}" cy="{f2(y)}" r="{r:.2f}">'
                        f'<stop offset="0" stop-color="{neon}" stop-opacity="0.30"/><stop offset="1" stop-color="{neon}" stop-opacity="0.05"/></radialGradient>')
            out.append(f'<circle cx="{f2(x)}" cy="{f2(y)}" r="{r*0.8:.2f}" fill="url(#{rid}n)"/>')
        out.append(f'<circle cx="{f2(x)}" cy="{f2(y)}" r="{r:.2f}" fill="none" stroke="{"#8c99a6" if not dark else "#dfe8ee"}" stroke-opacity="{0.55*q:.2f}" stroke-width="{max(r*0.035,0.8):.2f}"/>')
    # specular highlight + lower-right rim bounce
    sid = new_id("s")
    defs.append(f'<radialGradient id="{sid}"><stop offset="0" stop-color="#ffffff" stop-opacity="{0.95*q:.2f}"/><stop offset="1" stop-color="#ffffff" stop-opacity="0"/></radialGradient>')
    ang = math.degrees(math.atan2(LIGHT[1], LIGHT[0])) + 90
    sx, sy = x + LIGHT[0]*r*0.5, y + LIGHT[1]*r*0.5
    out.append(f'<ellipse cx="{f2(sx)}" cy="{f2(sy)}" rx="{r*0.36:.2f}" ry="{r*0.22:.2f}" transform="rotate({ang:.1f} {f2(sx)} {f2(sy)})" fill="url(#{sid})"/>')
    out.append(f'<circle cx="{f2(sx+LIGHT[0]*r*0.05)}" cy="{f2(sy+LIGHT[1]*r*0.05)}" r="{r*0.07:.2f}" fill="#ffffff" fill-opacity="{0.9*q:.2f}"/>')
    bx, by = x - LIGHT[0]*r*0.62, y - LIGHT[1]*r*0.62
    out.append(f'<ellipse cx="{f2(bx)}" cy="{f2(by)}" rx="{r*0.30:.2f}" ry="{r*0.12:.2f}" transform="rotate({ang:.1f} {f2(bx)} {f2(by)})" fill="url(#{sid})" opacity="0.45"/>')
    return "".join(out)

for i, j in E:
    items.append(((Z[i] + Z[j]) / 2 + 1e-3, rod(i, j)))
for k in range(len(P)):
    key = Z[k] - NODE_R[k] * 0.5
    if k == hl:
        key = min([key] + [(Z[i] + Z[j]) / 2 for i, j in E if hl in (i, j)]) - 1
    items.append((key, sphere(k)))
items.sort(key=lambda t: -t[0])
body += [s for _, s in items]

svg = (f'<?xml version="1.0" encoding="UTF-8"?>\n'
       f'<svg xmlns="http://www.w3.org/2000/svg" width="297mm" height="210mm" viewBox="0 0 {W} {H}">\n'
       f'<title>LBI GlowNetwork</title>\n<defs>{"".join(defs)}</defs>\n' + "\n".join(body) + "\n</svg>\n")
open(a.out, "w").write(svg)
print("wrote", a.out)
