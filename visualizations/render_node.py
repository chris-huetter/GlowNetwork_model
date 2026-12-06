"""Rendered node sheet of the LBI GlowNetwork (A4 landscape SVG), the realistic companion of
render_tech.py: same fixed camera, same highlighted node and the same names (the highlighted
node and its direct neighbours).

Frosted icosahedral nodes, square acrylic bars with Fresnel tint and edge highlights, soft floor
shadows, the highlighted node glowing in neon. Right column: node name, connection list and
rendered top and side views (plan above elevation, same scale, shared horizontal axis).

usage: python render_node.py model.3dm out.svg [--node NAME] [--color pink|orange|blue] [--dark]
       [--az A --el E --dist D] [--side-from -x|+x|-y|+y]
"""
import argparse, os
import numpy as np
from netmodel import Net, View
from glowstyle import Glow

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("out")
ap.add_argument("--names", default=os.path.join(HERE, "node_names.json"))
ap.add_argument("--node", default="Scientific Advisory Board", help="name of the highlighted node")
ap.add_argument("--color", default="blue")
ap.add_argument("--dark", action="store_true")
ap.add_argument("--az", type=float, default=130); ap.add_argument("--el", type=float, default=35)   # = render_tech
ap.add_argument("--dist", type=float, default=3400)
ap.add_argument("--side-from", default="-x", choices=["-x", "+x", "-y", "+y"])
ap.add_argument("--node-scale", type=float, default=1.6); ap.add_argument("--bar-scale", type=float, default=1.6)
a = ap.parse_args()

net = Net(a.model, a.names, a.node_scale, 12.0, a.bar_scale)
hl = net.index(a.node)
g = Glow(net, hl, a.color, a.dark, a.node_scale, a.bar_scale)
NB, NAME, P = g.NB, net.NAME, net.P
line, text = g.line, g.text

W, H = 2970, 2100
HERO = (90, 100, 2000, 2010)
RC = (2060, 2880)                                   # right column x-range
INS_T = (RC[0], 650, RC[1], 1320)
INS_S = (RC[0], 1350, RC[1], 2020)

g.body.append(g.background(W, H, *((0.38, 0.42) if a.dark else (0.36, 0.40))))

# ---------------------------------------------------------------- hero perspective
VP = View.camera(net.c, a.az, a.el, a.dist)
g.fit_with_floor(VP, (HERO[0] + 150, HERO[1] + 110, HERO[2] - 150, HERO[3] - 160), a.az)
g.body.append(g.floor_shadow(VP))
g.body += g.scene(VP)
cap_r = (HERO[0] + 40, HERO[3] - 110, HERO[0] + 900, HERO[3])
g.body += g.labels(VP, (HERO[0] + 30, HERO[1] + 30, HERO[2] - 20, HERO[3] - 30), [cap_r], 28, 25)
g.body.append(text(HERO[0] + 60, HERO[3] - 60, "PERSPECTIVE", 19, "start", g.TXT2, "bold", spacing=4))
g.body.append(text(HERO[0] + 60, HERO[3] - 30, f"camera az {a.az:g}° · el {a.el:g}°  ·  nodes ×{a.node_scale:g}, bars ×{a.bar_scale:g} for legibility",
                   17, "start", g.TXT2))

# ---------------------------------------------------------------- right column: header + connections
x0, x1 = RC
g.body.append(text(x0, 175, "LBI GLOWNETWORK", 20, "start", g.TXT2, "bold", spacing=6))
g.body.append(text(x0, 262, NAME[hl], 74, "start", g.ACC, "bold"))
g.body.append(text(x0, 318, f"{len(NB)} link{'s' if len(NB) != 1 else ''}   ·   node {hl + 1:02d} / {len(P)}", 24, "start", g.TXT2))
g.body.append(line((x0, 352), (x1, 352), g.TXT2, 0.6, 1.2))
per = 6 if len(NB) > 6 else max(len(NB), 1)
ncol = (len(NB) + per - 1) // per if NB else 1
cw = (x1 - x0 - (ncol - 1) * 50) / ncol
rh = min(44, 250 / per)
for n_, k in enumerate(NB):
    col, row = divmod(n_, per)
    cx, cy = x0 + col * (cw + 50), 395 + row * rh
    g.body.append(f'<circle cx="{cx + 7:.2f}" cy="{cy - 8:.2f}" r="6" fill="{g.neon}" fill-opacity="0.85"/>')
    g.body.append(text(cx + 26, cy, NAME[k], 23 if ncol == 1 else 21, "start", g.TXT, "bold" if net.deg[k] >= 5 else "normal"))
    g.body.append(text(cx + cw, cy, f"{net.length(hl, k):.0f} mm", 21 if ncol == 1 else 19, "end", g.ACC, "bold"))
g.body.append(text(x1, 395 + per * rh + 4, "bar length centre to centre", 15, "end", g.TXT2))

# ---------------------------------------------------------------- right column: top + side view (same scale)
SIDE_FROM = {"-x": [-1, 0, 0], "+x": [1, 0, 0], "-y": [0, -1, 0], "+y": [0, 1, 0]}[a.side_from]
VS = View(-np.array(SIDE_FROM, float))
VT = View([0, 0, -1], rgt=VS.rgt)                    # plan shares the elevation's horizontal axis
inner = lambda R_: (R_[0] + 70, R_[1] + 95, R_[2] - 70, R_[3] - 60)
Fc = min(VT.fit(net.corners, inner(INS_T)), VS.fit(net.corners, inner(INS_S)))
VT.fit(net.corners, inner(INS_T), F=Fc); VS.fit(net.corners, inner(INS_S), F=Fc)
axn = ("−" if sum(SIDE_FROM) < 0 else "+") + "XYZ"[int(np.abs(SIDE_FROM).argmax())]
for v, R_, title in ((VT, INS_T, "TOP VIEW"), (VS, INS_S, f"SIDE VIEW  ·  from {axn}")):
    g.body.append(line((R_[0], R_[1]), (R_[2], R_[1]), g.TXT2, 0.6, 1.2))
    g.body.append(text(R_[0], R_[1] + 42, title, 19, "start", g.TXT2, "bold", spacing=4))
    g.body += g.scene(v, "soft2")
    g.body += g.labels(v, (R_[0], R_[1] + 60, R_[2], R_[3] - 5), [(R_[0], R_[1], R_[0] + 420, R_[1] + 60)], 20, 18)

open(a.out, "w", encoding="utf-8").write(g.svg(W, H, f"LBI GlowNetwork — {NAME[hl]}"))
print(f"wrote {a.out}  (highlight: {NAME[hl]}, neighbours: {', '.join(NAME[k] for k in NB)})")
