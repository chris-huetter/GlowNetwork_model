"""Rendered ("glow") look for GlowNetwork pages: frosted icosahedral nodes, square acrylic bars,
soft floor shadow and one node glowing in neon. Used by render_node.py and render_cert.py.

    g = Glow(net, hl, color="blue", dark=True)
    g.body.append(g.background(W, H))
    v = View.camera(net.c, 130, 35, 3400); g.fit_with_floor(v, rect)
    g.body += [g.floor_shadow(v)] + g.scene(v) + g.labels(v, bounds, avoid, 28, 25)
    svg = g.svg(W, H, title)
"""
import math
import numpy as np
from netmodel import View, unit, hull, hexmix, tw, place_labels

NEON = {"pink": ("#ff2d95", "#ff9fd0", "#c4006a"), "orange": ("#ff6a00", "#ffc08a", "#d14800"),
        "blue": ("#00b4ff", "#9fe4ff", "#0070d6"),
        "ice": ("#5ce1ff", "#e2faff", "#14a9ec"),           # light neon blue (certificates, dark)
        "paper": ("#12a4e8", "#8fdcff", "#0079c2")}         # the same blue as ink on white paper
CORE = ("#3a6db5", "#8fb0dc", "#1d3d6e")            # dark blue: quiet second highlight tier
CORE_TXT = ("#2b5797", "#5f8fd6")                  # dark-blue label text: (on white, on dark)
f2 = lambda v: f"{v:.2f}"
pts = lambda arr: " ".join(f"{x:.2f},{y:.2f}" for x, y in arr)
esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Glow:
    def __init__(s, net, hl, color="blue", dark=False, node_scale=1.6, bar_scale=1.6, font="Helvetica, Arial, sans-serif",
                 core=(), depth=0.35, dof=0.0, line_scale=1.0):
        """core: node indices shown in a second, quieter highlight (dark blue); depth: fog strength 0..1;
        dof: depth-of-field blur (page units) for the far third of the scene, half of it for the middle third."""
        s.net, s.hl = net, hl
        s.CORE_ALL = set(core); s.CORE = s.CORE_ALL - {hl}
        s.core, s.core_lt, s.core_dk = CORE
        s.CORE_TXT = CORE_TXT[1] if dark else CORE_TXT[0]
        s.depth, s.dof, s.ls = depth, dof, line_scale
        s.NB = net.neighbours(hl); s.NBS = set(s.NB)
        s.neon, s.neon_lt, s.neon_dk = NEON[color]
        s.D = dark; s.node_scale, s.bar_scale = node_scale, bar_scale
        s.FONT = font
        s.EM = None                                     # average glyph width of the label font (None: Helvetica estimate)
        s.TXT, s.TXT2, s.LEAD = ("#e9eef2", "#9eabb7", "#a9b6c2") if dark else ("#20262c", "#3f4a55", "#4b5661")
        s.HALO = "#1a1f25" if dark else "#f2f3f5"
        s.ACC = s.neon if dark else s.neon_dk
        s.defs, s.body, s._gid = [], [], 0
        s.defs += ['<filter id="soft" x="-30%" y="-30%" width="160%" height="160%"><feGaussianBlur stdDeviation="13"/></filter>',
                   '<filter id="soft2" x="-30%" y="-30%" width="160%" height="160%"><feGaussianBlur stdDeviation="6"/></filter>',
                   '<filter id="shadow" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="22"/></filter>']
        # virtual floor well below the network; light almost from above
        s.zf = net.P[:, 2].min() - 520
        s.Ldir = np.array([-0.10, 0.06, -1.0])

    # ------------------------------------------------------------ svg helpers
    def new_id(s, p):
        s._gid += 1; return f"{p}{s._gid}"

    def lin_grad(s, p1, p2, stops):
        i = s.new_id("g")
        st = "".join(f'<stop offset="{o}" stop-color="{col}" stop-opacity="{op:.3f}"/>' for o, col, op in stops)
        s.defs.append(f'<linearGradient id="{i}" gradientUnits="userSpaceOnUse" x1="{f2(p1[0])}" y1="{f2(p1[1])}" x2="{f2(p2[0])}" y2="{f2(p2[1])}">{st}</linearGradient>')
        return i

    @staticmethod
    def line(p, q, col, op, w, extra=""):
        return f'<line x1="{f2(p[0])}" y1="{f2(p[1])}" x2="{f2(q[0])}" y2="{f2(q[1])}" stroke="{col}" stroke-opacity="{op:.3f}" stroke-width="{w:.2f}" stroke-linecap="round"{extra}/>'

    def text(s, x, y, t, size=22, anchor="start", col=None, weight="normal", halo=0, spacing=0, font=None, style="normal", extra="", tail=""):
        col = col or s.TXT
        size = max(size, getattr(s, "MIN_TEXT", 0))      # print floor (render_cert: 23 units = 6.5 pt)
        ls = f' letter-spacing="{spacing}"' if spacing else ""
        fs = f' font-style="{style}"' if style != "normal" else ""
        tag = (f'<text x="{f2(x)}" y="{f2(y)}" font-family="{font or s.FONT}" font-size="{size}" font-weight="{weight}"{fs} '
               f'text-anchor="{anchor}"{ls}{extra}')
        out = f'{tag} fill="{s.HALO}" stroke="{s.HALO}" stroke-width="{halo}" stroke-linejoin="round" stroke-opacity="0.9">{esc(t)}{tail}</text>' if halo else ""
        return out + f'{tag} fill="{col}">{esc(t)}{tail}</text>'

    def background(s, W, H, cx=0.38, cy=0.42):
        if s.D:
            s.defs.append(f'<radialGradient id="bg" cx="{cx}" cy="{cy}" r="0.85"><stop offset="0" stop-color="#2a3038"/>'
                          '<stop offset="1" stop-color="#0d1014"/></radialGradient>')
        else:
            s.defs.append(f'<radialGradient id="bg" cx="{cx}" cy="{cy}" r="0.85"><stop offset="0" stop-color="#fcfcfd"/>'
                          '<stop offset="0.6" stop-color="#eef0f2"/><stop offset="1" stop-color="#d9dde2"/></radialGradient>')
        return f'<rect width="{W}" height="{H}" fill="url(#bg)"/>'

    def svg(s, W, H, title):
        return (f'<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" width="297mm" height="210mm" '
                f'viewBox="0 0 {W} {H}">\n<title>{esc(title)}</title>\n<defs>{"".join(s.defs)}</defs>\n' + "\n".join(s.body) + "\n</svg>\n")

    # ------------------------------------------------------------ floor + shadow (perspective views)
    def floor(s, X):
        t = (s.zf - X[..., 2]) / s.Ldir[2]; return X + t[..., None] * s.Ldir

    def fit_with_floor(s, v, rect, az=130.0):
        """Fit network + its floor shadow; the shadow light turns with the camera azimuth."""
        L0, rot = np.array([-0.10, 0.06, -1.0]), math.radians(az + 30)
        s.Ldir = np.array([L0[0] * math.cos(rot) - L0[1] * math.sin(rot), L0[0] * math.sin(rot) + L0[1] * math.cos(rot), L0[2]])
        return v.fit(np.vstack([s.net.P, s.floor(s.net.P)]), rect)

    def floor_shadow(s, v):
        net, P = s.net, s.net.P
        sh, zr = [], np.ptp(P[:, 2])
        for i, j in net.E:
            _, _, _, CA, CB, _ = net.bar_geom(i, j, 0.8)
            hf = 1 - 0.65 * ((P[i, 2] + P[j, 2]) / 2 - P[:, 2].min()) / zr
            sh.append(f'<polygon opacity="{hf:.2f}" points="{pts(hull(v.proj(s.floor(np.vstack([CA, CB])))[0]))}"/>')
        for kk, (V, _) in enumerate(net.POLY):
            hf = 1 - 0.65 * (P[kk, 2] - P[:, 2].min()) / zr
            sh.append(f'<polygon opacity="{hf:.2f}" points="{pts(hull(v.proj(s.floor(V))[0]))}"/>')
        return f'<g filter="url(#shadow)" fill="#000000" opacity="{0.075 if not s.D else 0.40}">{"".join(sh)}</g>'

    def paper_shadow(s, v, strength=1.0, shade=1.0):
        """Shadow for white paper: broad soft shadow + tighter contact shadow under the nodes, and the
        highlighted node's light (and the core ring's, faintly) spilling onto the floor."""
        net, P = s.net, s.net.P
        zr = np.ptp(P[:, 2]); z0 = P[:, 2].min()
        hf = lambda z: 1 - 0.6 * (z - z0) / zr                       # higher parts cast lighter shadows
        bar_poly = lambda i, j: pts(hull(v.proj(s.floor(np.vstack(net.bar_geom(i, j, 0.8)[3:5])))[0]))
        node_poly = lambda kk: pts(hull(v.proj(s.floor(net.POLY[kk][0]))[0]))
        for nm, sd in (("pshA", 36), ("pshB", 8), ("pshC", 22)):
            if not any(nm in d for d in s.defs):
                s.defs.append(f'<filter id="{nm}" x="-30%" y="-30%" width="160%" height="160%"><feGaussianBlur stdDeviation="{sd}"/></filter>')
        A = [f'<polygon opacity="{hf((P[i, 2] + P[j, 2]) / 2):.2f}" points="{bar_poly(i, j)}"/>' for i, j in net.E]
        A += [f'<polygon opacity="{hf(P[kk, 2]):.2f}" points="{node_poly(kk)}"/>' for kk in range(len(P))]
        B = [f'<polygon opacity="{hf(P[kk, 2]) ** 6:.2f}" points="{node_poly(kk)}"/>' for kk in range(len(P))]   # only low nodes
        hot = [(i, j) for i, j in net.E if s.hl in (i, j)]
        C = [f'<polygon points="{bar_poly(i, j)}"/>' for i, j in hot] + [f'<polygon points="{node_poly(s.hl)}"/>']
        ring = [(i, j) for i, j in net.E if i in s.CORE and j in s.CORE and s.hl not in (i, j)]
        Cr = [f'<polygon points="{bar_poly(i, j)}"/>' for i, j in ring]
        return (f'<g filter="url(#pshA)" fill="#33475a" opacity="{0.10 * strength * shade:.3f}">{"".join(A)}</g>'
                f'<g filter="url(#pshB)" fill="#2a3a4a" opacity="{0.10 * strength * shade:.3f}">{"".join(B)}</g>'
                f'<g filter="url(#pshC)" fill="{s.core}" opacity="{0.10 * strength:.3f}">{"".join(Cr)}</g>'
                f'<g filter="url(#pshC)" fill="{s.neon}" opacity="{0.30 * strength:.3f}">{"".join(C)}</g>')

    def degree_rings(s, v, op=0.32):
        """Faint circle around every node, radius ~ sqrt(degree): hubs read at a glance."""
        net = s.net; S, Z = v.proj(net.P); Rn = net.NODE_R * v.k(Z)
        out = []
        for k in range(len(net.P)):
            if k in getattr(s, "SKIP", ()): continue
            rr = Rn[k] * (1.25 + 0.62 * math.sqrt(net.deg[k]))
            col = s.ACC if k == s.hl else (s.CORE_TXT if k in s.CORE else ("#8796a3" if not s.D else "#9fb0bf"))
            o = op * (1.6 if k == s.hl or k in s.NBS or k in s.CORE else 1.0)
            out.append(f'<circle cx="{S[k][0]:.1f}" cy="{S[k][1]:.1f}" r="{rr:.1f}" fill="none" stroke="{col}" stroke-opacity="{min(o, 0.8):.2f}" stroke-width="1.1"/>')
        return "".join(out)

    def shell_marks(s, v, nodes):
        """Second-degree neighbours: a thin outline in the highlight colour."""
        net = s.net; S, Z = v.proj(net.P); Rn = net.NODE_R * v.k(Z)
        return "".join(f'<circle cx="{S[k][0]:.1f}" cy="{S[k][1]:.1f}" r="{Rn[k] * 1.05:.1f}" fill="none" stroke="{s.ACC}" '
                       f'stroke-opacity="0.55" stroke-width="1.6" stroke-dasharray="3 3"/>' for k in nodes)

    def path_overlay(s, v, path, label=None, size=24):
        """Dashed shortest path through the node centres, hop count at its middle."""
        S, _ = v.proj(s.net.P[path])
        out = [f'<polyline points="{pts(S)}" fill="none" stroke="#ffffff" stroke-opacity="0.9" stroke-width="5" stroke-linejoin="round"/>',
               f'<polyline points="{pts(S)}" fill="none" stroke="{s.ACC}" stroke-width="2.4" stroke-dasharray="10 7" stroke-linejoin="round"/>']
        out += [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{s.ACC}"/>' for x, y in S]
        if label:
            seg = max(range(len(S) - 1), key=lambda i: np.linalg.norm(S[i + 1] - S[i]))
            m = (S[seg] + S[seg + 1]) / 2; d = S[seg + 1] - S[seg]; nrm = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9)
            if nrm[1] > 0: nrm = -nrm
            p = m + nrm * 24
            out.append(s.text(p[0], p[1], label, size, "middle", s.ACC, style="italic", halo=6))
            w_ = len(label) * size * 0.42
            s.path_label_rect = (p[0] - w_ / 2 - 6, p[1] - size, p[0] + w_ / 2 + 6, p[1] + size * 0.4)   # keep names off it
        return "".join(out), S

    def ring_order(s):
        """Core nodes that form a cycle through core-core links, in order (the LBI hexagon)."""
        C = s.CORE_ALL
        adj = {k: [j for e in s.net.E if k in e for j in e if j != k and j in C] for k in C}
        start = next((k for k in adj if len(adj[k]) == 2), None)
        if start is None: return []
        ring, prev = [start], None
        while True:
            nxt = [j for j in adj[ring[-1]] if j != prev and len(adj[j]) == 2]
            if not nxt or nxt[0] == start: break
            prev = ring[-1]; ring.append(nxt[0])
        return ring if len(ring) >= 3 else []

    def pane(s, v, ring, op=0.10):
        """A thin glass pane spanning the ring: depth-sorted item (key, svg, crisp) for scene(extra=...)."""
        X = s.net.P[ring]; S, Z = v.proj(X)
        top, bot = S[S[:, 1].argmin()], S[S[:, 1].argmax()]
        gid = s.lin_grad(top, bot, [(0, s.core_lt, op * 1.3), (0.55, s.core, op * 0.55), (1, s.core, op * 0.9)])
        svg = (f'<polygon points="{pts(S)}" fill="url(#{gid})"/>'
               f'<polygon points="{pts(S * 0.94 + S.mean(0) * 0.06)}" fill="none" stroke="#ffffff" stroke-opacity="0.55" stroke-width="1.4"/>')
        return (Z.mean(), svg, True)

    # ------------------------------------------------------------ materials
    def bar(s, v, fog, glow, i, j):
        net, D, line = s.net, s.D, s.line
        A, B, ax_, CA, CB, normals = net.bar_geom(i, j, inset=0.8)          # bars sit in the node sockets
        (pa, pb), (za, zb) = v.proj(np.array([A, B]))
        sa, _ = v.proj(CA); sb, _ = v.proj(CB)
        k = fog((za + zb) / 2)
        vdir = v.vd((A + B) / 2)
        front = [n @ vdir > 1e-6 for n in normals]
        wl = max(0.6, 0.11 * v.k((za + zb) / 2) * s.bar_scale * s.ls)
        tint, rim = ("#c6e0e8", "#587684") if not D else ("#a8d9e8", "#cdeef8")
        ce = 1.9 if not D else 1.0                      # edge contrast boost on the light background
        out = []
        for want in (False, True):                      # back faces seen through the acrylic, then front
            for f, n in enumerate(normals):
                if front[f] != want: continue
                q = [sa[f], sa[(f + 1) % 4], sb[(f + 1) % 4], sb[f]]
                fres = (1 - abs(n @ vdir)) ** 2; sheen = max(0.0, n @ v.LW)
                op = (0.06 + 0.30 * fres + 0.18 * sheen) * k if want else 0.07 * k
                out.append(f'<polygon points="{pts(q)}" fill="{hexmix(tint, "#ffffff", 0.3 + 0.7 * sheen)}" fill-opacity="{op:.3f}"/>')
                if want:                                # internal reflection line
                    t = 0.28
                    p1 = sa[f] * (1 - t) + sa[(f + 1) % 4] * t; p2 = sb[f] * (1 - t) + sb[(f + 1) % 4] * t
                    out.append(line(p1, p2, "#ffffff", 0.55 * k * (0.4 + 0.6 * sheen), wl * 0.8))
        for e in range(4):                              # ridge = white highlight, silhouette = rim, back = faint
            fa, fb = (e - 1) % 4, e
            if front[fa] and front[fb]: out.append(line(sa[e], sb[e], "#ffffff", 0.95 * k, wl * 1.3))
            elif front[fa] or front[fb]: out.append(line(sa[e], sb[e], rim, min(1, 0.42 * k * ce), wl))
            else: out.append(line(sa[e], sb[e], rim, 0.15 * k * ce, wl * 0.8))
        for capC, nrm in ((CA, -ax_), (CB, ax_)):       # polished end faces
            if nrm @ v.vd(capC.mean(0)) > 1e-6:
                out.append(f'<polygon points="{pts(v.proj(capC)[0])}" fill="#ffffff" fill-opacity="{0.35 * k:.3f}" stroke="{rim}" stroke-opacity="{0.4 * k:.3f}" stroke-width="{wl * 0.7:.2f}"/>')
        if i in s.CORE and j in s.CORE and s.hl not in (i, j):     # core ring: warm light inside the acrylic
            sil = hull(np.vstack([sa, sb]))
            out.insert(0, f'<polygon points="{pts(sil)}" fill="{s.core}" fill-opacity="{0.22 * k:.3f}" stroke="{s.core}" stroke-opacity="{0.14 * k:.3f}" stroke-width="{wl*5:.1f}" stroke-linejoin="round" filter="url(#soft2)"/>')
            out.append(f'<polygon points="{pts(sil)}" fill="{s.core}" fill-opacity="{0.22 * k:.3f}"/>')
            out.append(line(pa, pb, s.core_lt, 0.45 * k, wl * 1.0))
        elif frozenset((i, j)) in getattr(s, "STRUCT_E", ()) and s.hl not in (i, j):   # LBI-structure link: fine slate core
            out.append(line(pa, pb, "#5d7393", 0.55 * k, wl * 1.1))
        if s.hl in (i, j):                              # neon light carried along the bar
            neon, neon_lt = s.neon, s.neon_lt
            src, dst = (pa, pb) if i == s.hl else (pb, pa)
            sil = hull(np.vstack([sa, sb]))
            gw = s.lin_grad(src, dst, [(0, neon, 0.55), (0.5, neon, 0.18), (1, neon, 0.0)])
            out.insert(0, f'<polygon points="{pts(sil)}" fill="url(#{gw})" stroke="url(#{gw})" stroke-width="{wl*14:.1f}" stroke-linejoin="round" filter="url(#{glow})"/>')
            gg = s.lin_grad(src, dst, [(0, neon, 0.85), (0.35, neon, 0.5), (1, neon, 0.14)])
            out.append(f'<polygon points="{pts(sil)}" fill="url(#{gg})"/>')
            gc = s.lin_grad(src, dst, [(0, "#ffffff", 0.9), (0.6, neon_lt, 0.45), (1, neon_lt, 0.0)])
            out.append(line(pa, pb, f"url(#{gc})", 1, wl * 1.6))
        return "".join(out)

    def node(s, v, fog, kk):
        net, D = s.net, s.D
        neon, neon_lt, neon_dk = s.neon, s.neon_lt, s.neon_dk
        V, faces = net.POLY[kk]
        sv, _ = v.proj(V); sp, zp = v.proj(net.P[kk]); (x, y), z = sp[0], zp[0]
        r = net.NODE_R[kk] * v.k(z); q = fog(z)
        wl = max(0.6, 0.09 * v.k(z) * s.node_scale * s.ls)
        out = []; is_hl = kk == s.hl; is_core = kk in s.CORE
        if is_hl:                                       # halo
            rid = s.new_id("h")
            s.defs.append(f'<radialGradient id="{rid}" gradientUnits="userSpaceOnUse" cx="{f2(x)}" cy="{f2(y)}" r="{max(r*4.2, 75) * (1 if D else 0.6):.2f}">'
                          f'<stop offset="0" stop-color="{neon}" stop-opacity="{0.75 if D else 0.45}"/><stop offset="0.25" stop-color="{neon}" stop-opacity="0.38"/>'
                          f'<stop offset="0.55" stop-color="{neon}" stop-opacity="0.10"/><stop offset="1" stop-color="{neon}" stop-opacity="0"/></radialGradient>')
            out.append(f'<circle cx="{f2(x)}" cy="{f2(y)}" r="{max(r*4.2, 75) * (1 if D else 0.6):.2f}" fill="url(#{rid})"/>')
        elif is_core:                                   # quieter warm halo
            rid = s.new_id("h")
            s.defs.append(f'<radialGradient id="{rid}" gradientUnits="userSpaceOnUse" cx="{f2(x)}" cy="{f2(y)}" r="{r*2.2:.2f}">'
                          f'<stop offset="0" stop-color="{s.core}" stop-opacity="{0.35 * q:.3f}"/><stop offset="0.35" stop-color="{s.core}" stop-opacity="{0.12 * q:.3f}"/>'
                          f'<stop offset="1" stop-color="{s.core}" stop-opacity="0"/></radialGradient>')
            out.append(f'<circle cx="{f2(x)}" cy="{f2(y)}" r="{r*2.2:.2f}" fill="url(#{rid})"/>')
        vis = [n @ v.vd(V[idx].mean(0)) > 0 for n, idx in faces]
        for (n, idx), fr in zip(faces, vis):            # inside of the milky shell
            if fr: continue
            col = neon_dk if is_hl else (s.core_dk if is_core else ("#dfe5ea" if not D else "#c9d3db"))
            out.append(f'<polygon points="{pts(sv[idx])}" fill="{col}" fill-opacity="{(0.9 if is_hl else (0.6 if is_core else 0.30)) * q:.3f}"/>')
        for (n, idx), fr in zip(faces, vis):
            if not fr: continue
            vd = v.vd(V[idx].mean(0))
            diff = max(0.0, n @ v.LW)
            spec = max(0.0, n @ unit(v.LW + vd)) ** 24
            fres = (1 - n @ vd) ** 2
            if is_hl:
                col = hexmix(hexmix(neon_dk, neon_lt, 0.25 + 0.75 * diff), "#ffffff", spec * 0.8)
                op, edge, eop = 0.96, neon_lt, 0.9
            elif is_core:
                col = hexmix(hexmix(s.core_dk, s.core_lt, 0.2 + 0.7 * diff), "#ffffff", spec * 0.8 + (0 if D else 0.3))
                op, edge, eop = (0.55 + 0.25 * fres) * q * (1 if D else 0.7), (s.core_lt if D else "#ffffff"), 0.7 * q
            else:
                col = hexmix("#97a5b2" if not D else "#8b98a5", "#ffffff", 0.30 + 0.55 * diff + 0.10 * fres)
                col = hexmix(col, "#ffffff", spec)
                if kk in s.NBS: col = hexmix(col, neon, 0.22 if D else 0.32)  # neighbours pick up a little light
                op = (0.66 + 0.2 * fres) * q if not D else (0.45 + 0.25 * fres) * q
                edge, eop = "#ffffff", 0.65 * q
            out.append(f'<polygon points="{pts(sv[idx])}" fill="{col}" fill-opacity="{op:.3f}" '
                       f'stroke="{edge}" stroke-opacity="{eop:.3f}" stroke-width="{wl:.2f}" stroke-linejoin="round"/>')
        out.append(f'<polygon points="{pts(hull(sv))}" fill="none" stroke="{neon_dk if is_hl else (s.core if is_core else ("#66737f" if not D else "#e3ebf1"))}" '
                   f'stroke-opacity="{0.8 if is_hl else (0.55 if D else 0.8) * q:.3f}" stroke-width="{wl:.2f}" stroke-linejoin="round"/>')
        if is_hl:                                       # emissive core
            cid = s.new_id("c")
            s.defs.append(f'<radialGradient id="{cid}" gradientUnits="userSpaceOnUse" cx="{f2(x)}" cy="{f2(y)}" r="{r*0.75:.2f}">'
                          f'<stop offset="0" stop-color="#ffffff" stop-opacity="0.75"/><stop offset="1" stop-color="{neon_lt}" stop-opacity="0"/></radialGradient>')
            out.append(f'<circle cx="{f2(x)}" cy="{f2(y)}" r="{r*0.75:.2f}" fill="url(#{cid})"/>')
        return "".join(out)

    def scene(s, v, glow="soft", extra=()):
        net = s.net
        _, Z = v.proj(net.P); zmin, zmax = Z.min(), Z.max()
        fog = lambda z: 1 - s.depth * (z - zmin) / max(zmax - zmin, 1e-9)    # depth cue
        hot = s.CORE | {s.hl}
        items = [((Z[i] + Z[j]) / 2 + 1e-3, s.bar(v, fog, glow, i, j), s.hl in (i, j) or (i in hot and j in hot)) for i, j in net.E]
        for kk in range(len(net.P)):
            key = Z[kk] - net.NODE_R[kk] * 0.5
            if kk == s.hl: key = min([key] + [(Z[i] + Z[j]) / 2 for i, j in net.E if s.hl in (i, j)]) - 1
            items.append((key, s.node(v, fog, kk), kk in hot))
        items += list(extra)
        items.sort(key=lambda t: -t[0])
        if not s.dof: return [x for _, x, _ in items]
        # depth of field: far third blurred, middle third slightly, front crisp; highlighted things always crisp.
        # consecutive items of equal blur are grouped, so the paint order is kept.
        t = lambda key: (key - zmin) / max(zmax - zmin, 1e-9)
        blur = lambda key, crisp: 0 if crisp else (s.dof if t(key) >= 0.62 else (s.dof * 0.45 if t(key) >= 0.30 else 0))
        fids, out, run, cur = {}, [], [], None
        def flush():
            if not run: return
            if cur:
                if cur not in fids:
                    fids[cur] = s.new_id("dof")
                    s.defs.append(f'<filter id="{fids[cur]}" x="-5%" y="-5%" width="110%" height="110%"><feGaussianBlur stdDeviation="{cur:.2f}"/></filter>')
                out.append(f'<g filter="url(#{fids[cur]})">' + "".join(run) + "</g>")
            else: out.extend(run)
        for key, x, crisp in items:
            b = blur(key, crisp)
            if b != cur: flush(); run, cur = [], b
            run.append(x)
        flush()
        return out

    # ------------------------------------------------------------ labels: highlighted node + neighbours
    def obstacle_points(s, v, polys=(), step=7.0):
        """Points sampled over everything drawn in view v (bars with their width, node discs, extra polygons)."""
        net = s.net
        S, Z = v.proj(net.P); Rn = net.NODE_R * v.k(Z)
        pts_ = []
        for i, j in net.E:
            p, q = S[i], S[j]; L = np.linalg.norm(q - p)
            w = max(2.0, net.H_BAR * v.k((Z[i] + Z[j]) / 2))            # half the drawn bar width
            t = np.linspace(0, 1, max(2, int(L / step)))[:, None]
            c = p + (q - p) * t; nrm = np.array([-(q - p)[1], (q - p)[0]]) / max(L, 1e-9)
            pts_ += [c, c + nrm * w, c - nrm * w]
        ang = np.linspace(0, 2 * math.pi, 16, endpoint=False)
        ring = np.stack([np.cos(ang), np.sin(ang)], 1)
        for k in range(len(net.P)):
            pts_ += [S[k][None, :], S[k] + ring * Rn[k], S[k] + ring * Rn[k] * 0.5]
        for P2 in polys:                                                  # filled polygons (e.g. the hexagon pane)
            P2 = np.asarray(P2); lo, hi = P2.min(0), P2.max(0)
            gx, gy = np.meshgrid(np.arange(lo[0], hi[0], step * 2), np.arange(lo[1], hi[1], step * 2))
            G2 = np.stack([gx.ravel(), gy.ravel()], 1)
            inside = np.ones(len(G2), bool)
            for a_, b_ in zip(P2, np.roll(P2, -1, 0)):                   # convex polygon test (either orientation)
                cr = (b_[0] - a_[0]) * (G2[:, 1] - a_[1]) - (b_[1] - a_[1]) * (G2[:, 0] - a_[0])
                inside &= cr >= 0
            inside2 = np.ones(len(G2), bool)
            for a_, b_ in zip(P2, np.roll(P2, -1, 0)):
                cr = (b_[0] - a_[0]) * (G2[:, 1] - a_[1]) - (b_[1] - a_[1]) * (G2[:, 0] - a_[0])
                inside2 &= cr <= 0
            pts_.append(G2[inside | inside2])
        return np.vstack(pts_)

    def labels(s, v, bounds, avoid, big, small, hl_pill=True, ks=None, bold_core=False, only_hl=False, clear=None, sub=None,
               only=None, soft=(), name_of=None, faint=(), sub_scale=0.68, near=()):
        """clear: obstacle points (see obstacle_points) -> labels are kept off the drawing."""
        """ks: nodes to name (default: highlighted node + neighbours); core nodes are named in champagne."""
        net, hl, line = s.net, s.hl, s.line
        S, Z = v.proj(net.P); Rn = net.NODE_R * v.k(Z)
        nbs = sorted(s.NB, key=lambda k: -net.deg[k])
        ks = [hl] + nbs if ks is None else [hl] + nbs + [k for k in ks if k != hl and k not in s.NBS]
        if only_hl: ks = [hl]
        if only is not None: ks = [hl] + [k for k in only if k != hl]     # exactly these nodes
        soft = set(soft) | (set(s.NBS) if only is None else set())        # names in the softer accent colour
        name_of = name_of or (lambda k: net.NAME[k])
        if bold_core:                                   # certificate: neighbours big, core-only nodes small
            size_of = lambda k: big + 4 if k == hl else (big if k in s.NBS else (max(small - 3, getattr(s, "MIN_TEXT", 0)) if k in faint else small))
            bold_of = lambda k: k == hl
        else:
            size_of = lambda k: big + 4 if k == hl else (big if net.deg[k] >= 5 else small)
            bold_of = lambda k: k == hl or net.deg[k] >= 5
        segs2d = [(S[i], S[j]) for i, j in net.E]
        def split(name):                              # long names may take two balanced lines (only when kept clear)
            if clear is None or len(name) <= 16 or " " not in name: return [name]
            w_ = name.split(); cut = min(range(1, len(w_)), key=lambda i: abs(len(" ".join(w_[:i])) - len(" ".join(w_[i:]))))
            return [" ".join(w_[:cut]), " ".join(w_[cut:])]
        LINES = {k: split(name_of(k)) for k in ks}
        res = place_labels(S, Rn, ks, (lambda k: "\n".join(LINES[k][:-1] + [LINES[k][-1] + ("  " + sub(k) if sub else "")])),
                           size_of, bold_of, bounds, avoid, segs2d, [], pad=(28, 1.5), obstacles=clear, em=s.EM, near=set(faint) | set(near))
        out = []
        for k, t, r, anchor, size, bold, route in res:
            hot, cor = k == hl, k in s.CORE
            lc = s.neon_dk if hot else (s.CORE_TXT if cor else (hexmix(s.ACC, s.LEAD, 0.55) if not hl_pill and k in soft else
                                                            (hexmix(s.LEAD, "#ffffff" if not s.D else "#0d1014", 0.35) if k in faint else s.LEAD)))
            if np.linalg.norm(anchor - S[k]) > 1:                    # leader: horizontal / vertical / 45-degree pieces
                pts_ = [np.asarray(p_, float) for p_ in route]
                pts_[0] = S[k] + unit(pts_[1] - pts_[0]) * Rn[k] * 0.6; start = pts_[0]
                pl_ = " ".join(f"{f2(p_[0])},{f2(p_[1])}" for p_ in pts_)
                w_ = (1.9 if hot else 1.5) * s.ls                        # no hairlines: they break up in print
                out.append(f'<polyline points="{pl_}" fill="none" stroke="{s.HALO}" stroke-opacity="0.85" stroke-width="{w_ + 3:.2f}" '
                           f'stroke-linejoin="miter" stroke-linecap="butt"/>')
                out.append(f'<polyline points="{pl_}" fill="none" stroke="{lc}" stroke-opacity="{0.9 if cor else 1}" stroke-width="{w_:.2f}" '
                           f'stroke-linejoin="miter" stroke-linecap="round"/>')
                out.append(f'<circle cx="{f2(start[0])}" cy="{f2(start[1])}" r="{(4.2 if hot else 3.4) * s.ls:.2f}" fill="{lc}"/>')
            cy = (r[1] + r[3]) / 2
            if hot and hl_pill:
                hgt = size * 1.45; wdt = tw(t, size, True) + size * 1.2
                x0 = (r[0] + r[2]) / 2 - wdt / 2
                out.append(f'<rect x="{f2(x0 - 6)}" y="{f2(cy - hgt / 2 - 6)}" width="{f2(wdt + 12)}" height="{f2(hgt + 12)}" rx="{f2(hgt / 2 + 6)}" fill="{s.neon}" fill-opacity="0.35" filter="url(#soft2)"/>')
                out.append(f'<rect x="{f2(x0)}" y="{f2(cy - hgt / 2)}" width="{f2(wdt)}" height="{f2(hgt)}" rx="{f2(hgt / 2)}" fill="{s.neon_dk}"/>')
                out.append(s.text((r[0] + r[2]) / 2, cy + size * 0.36, t, size, "middle", "#ffffff", "bold"))
            else:
                if not hl_pill and hot: col = s.ACC                      # plain text in the highlight colour
                elif cor: col = s.CORE_TXT
                elif not hl_pill and k in soft: col = hexmix(s.ACC, s.TXT, 0.45)     # neighbours: softer
                elif k in faint: col = s.TXT2                                         # two steps away: quieter
                else: col = s.TXT
                tail = (f'<tspan dx="{size * 0.35:.1f}" font-size="{max(size * sub_scale, getattr(s, 'MIN_TEXT', 0)):.1f}" font-style="italic" font-weight="normal" '
                        f'fill="{s.TXT2}">{esc(sub(k))}</tspan>') if sub else ""
                lines = LINES[k]; lh = size * 1.15
                left = clear is not None and r[2] <= S[k][0]          # label left of its node: right-aligned
                xa, anc = (r[2] - 14, "end") if left else (r[0] + 14, "start")
                for li, ln in enumerate(lines):
                    yb = cy - (len(lines) - 1) * lh / 2 + li * lh + size * 0.36
                    out.append(s.text(xa, yb, ln, size, anc, col, "bold" if bold else "normal", halo=7,
                                      tail=tail if li == len(lines) - 1 else ""))
        return out
