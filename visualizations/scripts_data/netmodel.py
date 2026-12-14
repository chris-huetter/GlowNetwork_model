"""Shared pieces for the GlowNetwork sheets: model loading, node polyhedra, views
(perspective / orthographic), small geometry helpers and collision-aware label placement."""
import json, math
import numpy as np
import rhino3dm

unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)
PHI = (1 + 5 ** 0.5) / 2
ICO_RATIO = 1.2584                                   # icosahedron circumradius / inradius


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
    """Convex polyhedron from (normal, offset) half-spaces -> vertices, [(normal, ccw vertex idx)]."""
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


class Net:
    """Network V04.1: node centres P, names, edges E, degrees, icosahedral node solids."""
    def __init__(self, model, names, node_scale=1.6, bar=12.0, bar_scale=1.3):
        m = rhino3dm.File3dm.Read(model)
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
        self.P = P = np.array(P)
        by_id = json.load(open(names, encoding="utf-8"))
        self.NAME = [by_id.get(i, f"#{k}") for k, i in enumerate(ids)]
        snap = lambda x: int(np.linalg.norm(P - np.array(x), axis=1).argmin())
        E = sorted({tuple(sorted((snap(s), snap(e)))) for s, e in segs})
        self.E = [e for e in E if e[0] != e[1]]
        self.deg = np.zeros(len(P), int)
        for i, j in self.E: self.deg[i] += 1; self.deg[j] += 1
        # node solids: every node an icosahedron, sized from the model's own node Brep
        node_planes = {}
        for B in breps:
            Vb = np.array([[v.Location.X, v.Location.Y, v.Location.Z] for v in B.Vertices])
            if not len(Vb): continue
            c = Vb.mean(0); k = int(np.linalg.norm(P - c, axis=1).argmin())
            if np.linalg.norm(P[k] - c) < 20 and k not in node_planes:
                pl = planes_from_brep(B, P[k])
                if len(pl) >= 12: node_planes[k] = pl
        self.POLY = []
        for k in range(len(P)):
            pl = node_planes.get(k)
            if pl is None: pl = [(n, 14.3) for n in ico_normals()]
            elif len(pl) != 20: pl = [(n, max(d for _, d in pl)) for n in ico_normals()]   # hub -> same-size icosahedron
            V, faces = polytope([(n, d * node_scale) for n, d in pl]); self.POLY.append((V + P[k], faces))
        self.NODE_R = np.array([np.linalg.norm(V - P[k], axis=1).max() for k, (V, _) in enumerate(self.POLY)])
        self.NODE_IN = self.NODE_R / ICO_RATIO
        self.H_BAR = bar * bar_scale / 2
        self.bmin, self.bmax = P.min(0), P.max(0); self.c = (self.bmin + self.bmax) / 2
        b0, b1 = self.bmin, self.bmax
        self.corners = np.array([[x, y, z] for x in (b0[0], b1[0]) for y in (b0[1], b1[1]) for z in (b0[2], b1[2])])

    def index(self, name):
        return self.NAME.index(name)

    def add_node(self, name, anchor, like=None):
        """An extended node (someone outside the physical model) on a new link to node `anchor`: one bar length away,
        in the direction with the most room (away from other nodes and bars), leaning outwards and level."""
        P, a = self.P, self.P[anchor]
        L = float(np.median([self.length(i, j) for i, j in self.E]))
        like = int(np.argmin(self.NODE_R)) if like is None else like          # the solid of a small person node
        def seg_d(q, A, B):
            ab = B - A; t = np.clip(np.dot(q - A, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
            return float(np.linalg.norm(q - (A + t * ab)))
        out_ = unit(a - self.c) if np.linalg.norm(a - self.c) > 1e-6 else np.array([1.0, 0, 0])
        best = None
        for el in (-20, -10, 0, 10, 20):
            for az in range(0, 360, 10):
                e_, z_ = np.radians(el), np.radians(az)
                d = np.array([np.cos(e_) * np.cos(z_), np.cos(e_) * np.sin(z_), np.sin(e_)])
                q = a + d * L
                dn = np.linalg.norm(P - q, axis=1); dn[anchor] = np.inf
                room = min(dn.min(), 1.5 * min(seg_d(q, P[i], P[j]) for i, j in self.E if anchor not in (i, j)))
                # the new bar itself should pass clear of other nodes
                clear = min((seg_d(P[m], a, q) for m in range(len(P)) if m != anchor), default=L)
                score = min(room, 2 * clear) + 0.25 * L * float(np.dot(d, out_)) - 0.4 * abs(el)
                if best is None or score > best[0]: best = (score, q)
        q = best[1]; k = len(P)
        self.P = np.vstack([P, q]); self.NAME.append(name); self.E.append((anchor, k))
        self.deg = np.append(self.deg, 1); self.deg[anchor] += 1
        V, F = self.POLY[like]; self.POLY.append((V - P[like] + q, F))
        self.NODE_R = np.append(self.NODE_R, self.NODE_R[like]); self.NODE_IN = self.NODE_R / ICO_RATIO
        self.bmin, self.bmax = self.P.min(0), self.P.max(0); self.c = (self.bmin + self.bmax) / 2
        b0, b1 = self.bmin, self.bmax
        self.corners = np.array([[x, y, z] for x in (b0[0], b1[0]) for y in (b0[1], b1[1]) for z in (b0[2], b1[2])])
        return k

    def neighbours(self, k):
        return sorted({j for e in self.E if k in e for j in e if j != k}, key=lambda j: self.NAME[j].lower())

    def length(self, i, j):
        return float(np.linalg.norm(self.P[i] - self.P[j]))

    def bar_geom(self, i, j, inset=1.0):
        """Square bar between nodes i, j kept level (one face up); ends `inset`*inradius into the node."""
        A, B = self.P[i], self.P[j]; ax_ = unit(B - A)
        A = A + ax_ * self.NODE_IN[i] * inset; B = B - ax_ * self.NODE_IN[j] * inset
        u = np.array([0., 0, 1]) - ax_[2] * ax_
        if np.linalg.norm(u) < 0.3: u = np.array([1., 0, 0]) - ax_[0] * ax_
        u = unit(u); v = np.cross(ax_, u); h = self.H_BAR
        o4 = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
        CA = np.array([A + h * (s * u + t * v) for s, t in o4]); CB = np.array([B + h * (s * u + t * v) for s, t in o4])
        return A, B, ax_, CA, CB, [v, -u, -v, u]


class View:
    """Perspective (eye given) or orthographic projection onto the page; fwd = viewing direction."""
    def __init__(s, fwd, rgt=None, eye=None):
        s.fwd = unit(fwd); s.eye = eye; s.persp = eye is not None
        s.rgt = unit(np.cross(s.fwd, [0, 0, 1]) if rgt is None else rgt); s.up = np.cross(s.rgt, s.fwd)
        s.LW = unit(-0.55 * s.rgt + 0.75 * s.up - 0.45 * s.fwd)     # key light from upper left, view space
        s.F, s.off = 1.0, np.zeros(2)

    @classmethod
    def camera(cls, centre, az, el, dist):
        azr, elr = math.radians(az), math.radians(el)
        d = np.array([math.cos(elr) * math.cos(azr), math.cos(elr) * math.sin(azr), math.sin(elr)])
        return cls(-d, eye=centre + dist * d)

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

    def fit(s, X, rect, F=None, shrink=1.0):
        """Scale (unless F is given) and centre the projected points X in rect=(x0, y0, x1, y1)."""
        r, _ = s.raw(X); lo, hi = r.min(0), r.max(0)
        s.F = F if F is not None else min((rect[2] - rect[0]) / (hi - lo)[0], (rect[3] - rect[1]) / (hi - lo)[1]) * shrink
        s.off = np.array([(rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2]) - s.F * (lo + hi) / 2
        return s.F


# ---------------------------------------------------------------- 2D helpers
def hull(p2):
    p = sorted(map(tuple, p2))
    if len(p) < 3: return np.array(p)
    cr = lambda o, a_, b_: (a_[0]-o[0])*(b_[1]-o[1]) - (a_[1]-o[1])*(b_[0]-o[0])
    lo_, hi_ = [], []
    for q in p:
        while len(lo_) >= 2 and cr(lo_[-2], lo_[-1], q) <= 0: lo_.pop()
        lo_.append(q)
    for q in reversed(p):
        while len(hi_) >= 2 and cr(hi_[-2], hi_[-1], q) <= 0: hi_.pop()
        hi_.append(q)
    return np.array(lo_[:-1] + hi_[:-1])

def hexmix(c1, c2, t):
    t = min(max(t, 0), 1); x_ = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]; y_ = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(p + (q - p) * t):02x}" for p, q in zip(x_, y_))

def tw(s, size, bold=False):                       # rough Helvetica text width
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


def octi_routes(p, rn, r, stub=14.0):
    """Leader routes from node p to label rect r using only horizontal, vertical and 45-degree pieces, ending in a
    short straight stub into the label's side (or top / bottom): diagonal-first and straight-first variants."""
    cx, cy = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
    if r[0] - p[0] >= stub + rn * 0.6:   q = np.array([r[0], cy]); qs = q - [stub, 0]
    elif p[0] - r[2] >= stub + rn * 0.6: q = np.array([r[2], cy]); qs = q + [stub, 0]
    elif cy < p[1]:                      q = np.array([cx, r[3]]); qs = q + [0, stub]
    else:                                q = np.array([cx, r[1]]); qs = q - [0, stub]
    p = np.asarray(p, float); dx, dy = qs - p; m = min(abs(dx), abs(dy)); sv = np.array([np.sign(dx) * m, np.sign(dy) * m])
    out = []
    for e in (p + sv, qs - sv):
        pts = [p, e, qs, q]
        clean = [pts[0]]
        for pt in pts[1:]:
            if np.linalg.norm(pt - clean[-1]) > 0.5: clean.append(pt)
        merged = [clean[0]]                            # drop points on a straight run
        for i in range(1, len(clean) - 1):
            a_, b_ = clean[i] - merged[-1], clean[i + 1] - clean[i]
            if abs(a_[0] * b_[1] - a_[1] * b_[0]) > 1e-6 or a_ @ b_ < 0: merged.append(clean[i])
        merged.append(clean[-1])
        if not any(len(o_) == len(merged) and all(np.allclose(u, w) for u, w in zip(o_, merged)) for o_ in out):
            out.append(merged)
    return out

def route_pts(route, rn, step=4.0):
    """Points every `step` along a route, starting at the node's rim."""
    pts = []
    for i in range(len(route) - 1):
        a_, b_ = np.asarray(route[i], float), np.asarray(route[i + 1], float)
        L = np.linalg.norm(b_ - a_)
        if L < 1e-6: continue
        t = np.arange(0, L, step) / L
        seg = a_ + (b_ - a_) * t[:, None]
        if i == 0: seg = seg[np.linalg.norm(seg - a_, axis=1) > rn * 1.1]
        pts.append(seg)
    pts.append(np.asarray(route[-1], float)[None, :])
    return np.vstack(pts) if pts else None

def in_rect(P, r, m=0.0):
    return (P[:, 0] > r[0] - m) & (P[:, 0] < r[2] + m) & (P[:, 1] > r[1] - m) & (P[:, 1] < r[3] + m)

def near_pts(P, Q, dmin):
    """Any point of P within dmin of any point of Q (both densely sampled polylines)."""
    for i in range(0, len(P), 256):
        if (np.linalg.norm(P[i:i + 256, None, :] - Q[None, :, :], axis=2) < dmin).any(): return True
    return False


def place_labels(S, Rn, ks, label, size_of, bold_of, bounds, avoid, segs2d, placed, pad=(10, 1.15), obstacles=None, em=None, near=()):
    """Greedy label placement around node discs. Returns [(k, text, rect, anchor, size, bold)].
    Penalises overlap with labels/avoid rects/node discs, bars under the label and leader crossings.
    With `obstacles` (N x 2 points sampled over everything drawn) labels are kept clear of the drawing:
    see place_labels_clear."""
    if obstacles is not None:
        return place_labels_clear(S, Rn, ks, label, size_of, bold_of, bounds, avoid, segs2d, placed, pad, obstacles, em=em, near=near)
    node_rects = [(S[k][0] - Rn[k], S[k][1] - Rn[k], S[k][0] + Rn[k], S[k][1] + Rn[k]) for k in range(len(S))]
    out = []
    for k in ks:
        s, size, bold = label(k), size_of(k), bold_of(k)
        wdt, hgt = tw(s, size, bold) + pad[0], size * pad[1]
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
                sc = rad * 0.5
                sc += sum(ov(r, q) for q in avoid) * 10
                sc += sum(ov(r, q) for q in placed) * 4
                sc += sum(ov(r, q) for kk, q in enumerate(node_rects) if kk != k) * 3
                sc += 70 * sum(seg_rect(p, q, r) for p, q in segs2d)
                anchor = np.array([min(max(S[k][0], r[0]), r[2]), min(max(S[k][1], r[1]), r[3])])
                sc += 20 * sum(seg_x(S[k], anchor, p, q) for p, q in segs2d
                               if not (np.allclose(p, S[k]) or np.allclose(q, S[k])))
                sc += 600 * sum(seg_x(S[k], anchor, S[o[0]], o[3]) for o in out)
                sc += 400 * sum(seg_rect(S[k], anchor, q) for q in placed)          # leader through another label
                if best is None or sc < best[0]: best = (sc, r, anchor)
        _, r, anchor = best
        placed.append(r); out.append((k, s, r, anchor, size, bold, [S[k], anchor]))
    return out


def place_labels_clear(S, Rn, ks, label, size_of, bold_of, bounds, avoid, segs2d, placed, pad, obstacles, margin=9, em=None, near=()):
    """Labels never cover the drawing (obstacle points), other labels or avoid rects; each moves outwards only as far
    as needed, in any direction. Score: leader length + leader running over the drawing + bars crossed + pointing
    inwards; leaders never cross. Labels may have several lines ("\\n").
    near: minor labels that may sit on thin parts of the drawing (cost per covered cell) to stay close to their node."""
    O = np.asarray(obstacles, float)
    cell = 5.0
    gx0, gy0 = min(bounds[0], O[:, 0].min()) - 20, min(bounds[1], O[:, 1].min()) - 20
    gx1, gy1 = max(bounds[2], O[:, 0].max()) + 20, max(bounds[3], O[:, 1].max()) + 20
    nx_, ny_ = int((gx1 - gx0) / cell) + 2, int((gy1 - gy0) / cell) + 2
    occ = np.zeros((ny_, nx_), np.int32)
    ix = ((O[:, 0] - gx0) / cell).astype(int); iy = ((O[:, 1] - gy0) / cell).astype(int)
    occ[iy.clip(0, ny_ - 1), ix.clip(0, nx_ - 1)] = 1
    II = np.zeros((ny_ + 1, nx_ + 1), np.int64); II[1:, 1:] = occ.cumsum(0).cumsum(1)
    def hits(r):                                    # any drawing inside rect (+margin): O(1) with the integral image
        a0 = int(max(0, (r[0] - margin - gx0) // cell)); a1 = int(min(nx_, (r[2] + margin - gx0) // cell + 1))
        b0 = int(max(0, (r[1] - margin - gy0) // cell)); b1 = int(min(ny_, (r[3] + margin - gy0) // cell + 1))
        if a1 <= a0 or b1 <= b0: return False
        return II[b1, a1] - II[b0, a1] - II[b1, a0] + II[b0, a0] > 0
    def covered(r):                                 # drawing cells under the rect (no margin)
        a0 = int(max(0, (r[0] - gx0) // cell)); a1 = int(min(nx_, (r[2] - gx0) // cell + 1))
        b0 = int(max(0, (r[1] - gy0) // cell)); b1 = int(min(ny_, (r[3] - gy0) // cell + 1))
        if a1 <= a0 or b1 <= b0: return 0
        return int(II[b1, a1] - II[b0, a1] - II[b1, a0] + II[b0, a0])
    def overdraw(p, q):                             # length (in cells) of the leader running over the drawing
        L = np.linalg.norm(q - p)
        if L < 1: return 0
        t = np.linspace(0, 1, max(2, int(L / cell)))[:, None]
        P_ = p + (q - p) * t
        jx = ((P_[:, 0] - gx0) / cell).astype(int).clip(0, nx_ - 1); jy = ((P_[:, 1] - gy0) / cell).astype(int).clip(0, ny_ - 1)
        return int(occ[jy, jx].sum())
    segA = np.array([p for p, _ in segs2d]); segB = np.array([q for _, q in segs2d])
    def crossings(p, q):
        d = lambda a_, b_, c_: (c_[..., 0] - a_[..., 0]) * (b_[..., 1] - a_[..., 1]) - (c_[..., 1] - a_[..., 1]) * (b_[..., 0] - a_[..., 0])
        P_, Q_ = np.broadcast_to(p, segA.shape), np.broadcast_to(q, segA.shape)
        return int(((d(segA, segB, P_) * d(segA, segB, Q_) < 0) & (d(P_, Q_, segA) * d(P_, Q_, segB) < 0)).sum())
    wscale = (em / 0.52) if em else 1.0
    out = []
    ctr = np.median(S, axis=0)
    done_pts = None                                 # sampled points of the leaders placed so far
    for k in ks:
        s, size, bold = label(k), size_of(k), bold_of(k)
        lines = s.split("\n")
        wdt = max(tw(l_, size, bold) for l_ in lines) * wscale + pad[0]
        hgt = size * pad[1] + (len(lines) - 1) * size * 1.15
        outward = S[k] - ctr; outward = outward / max(np.linalg.norm(outward), 1e-9)
        best, fallback = None, None
        for rad in (12, 26, 44, 66, 92, 124, 162, 206, 258, 318, 388, 470, 560, 660, 780):
            rad = Rn[k] + rad
            for angd in range(0, 360, 10):
                d = np.array([math.cos(math.radians(angd)), math.sin(math.radians(angd))])
                ax, ay = S[k] + d * rad
                x0 = ax if d[0] > 0.35 else (ax - wdt if d[0] < -0.35 else ax - wdt / 2)
                y0 = ay - hgt / 2 + d[1] * hgt * 0.5
                r = (x0, y0, x0 + wdt, y0 + hgt)
                if r[0] < bounds[0] or r[2] > bounds[2] or r[1] < bounds[1] or r[3] > bounds[3]: continue
                clash = sum(ov(r, q) for q in avoid) + sum(ov(r, q) for q in placed)
                if not clash and done_pts is not None and in_rect(done_pts, r, 4).any():
                    clash = 1                               # the label would sit on an earlier leader
                own_free = (r[2] < S[k][0] - Rn[k] * 1.2 or r[0] > S[k][0] + Rn[k] * 1.2 or
                            r[3] < S[k][1] - Rn[k] * 1.2 or r[1] > S[k][1] + Rn[k] * 1.2)      # rect leaves its node visible
                on_node = bool(((S[:, 0] + Rn * 0.6 > r[0]) & (S[:, 0] - Rn * 0.6 < r[2]) &
                                (S[:, 1] + Rn * 0.6 > r[1]) & (S[:, 1] - Rn * 0.6 < r[3])).any()) if k in near else True
                pen = 0.0
                if k in near and not clash and own_free and not on_node:
                    pen = 5.0 * covered(r)                  # minor label: may lie on thin lines (cost per covered cell)
                    soft_ok = True
                else:
                    soft_ok = False
                hard = clash or (not soft_ok and hits(r))
                for route in octi_routes(S[k], Rn[k], r):
                    L = sum(np.linalg.norm(route[i + 1] - route[i]) for i in range(len(route) - 1))
                    sc = 0.55 * L + 70 * max(0.0, 0.25 - float(d @ outward)) + 10 * (len(route) - 2) + pen
                    if hard:
                        fb = sc + 50 * clash ** 0.5 + 600
                        if fallback is None or fb < fallback[0]: fallback = (fb, r, route)
                        continue
                    if best is not None and sc >= best[0]: continue
                    P_ = route_pts(route, Rn[k])            # sampled leader, from the node's rim
                    if P_ is not None and len(P_):
                        if done_pts is not None and near_pts(P_, done_pts, 4.0): continue        # touches / crosses a leader
                        if any(in_rect(P_, q, 2).any() for q in placed + list(avoid)): continue  # runs through a label
                        jx = ((P_[:, 0] - gx0) / cell).astype(int).clip(0, nx_ - 1); jy = ((P_[:, 1] - gy0) / cell).astype(int).clip(0, ny_ - 1)
                        sc += 3.0 * float(occ[jy, jx].sum()) * 4.0 / cell      # leader drawn over the drawing
                        dn = np.linalg.norm(P_[:, None, :] - S[None, :, :], axis=2) < Rn[None, :] * 0.9
                        dn[:, k] = False
                        sc += 60 * int(dn.any(axis=0).sum())                      # leader across another node
                    if best is not None and sc >= best[0]: continue
                    sc += 25 * sum(crossings(route[i], route[i + 1]) for i in range(len(route) - 1))
                    if best is None or sc < best[0]: best = (sc, r, route)
        _, r, route = best if best is not None else fallback
        anchor = route[-1]
        P_ = route_pts(route, Rn[k])
        if P_ is not None and len(P_): done_pts = P_ if done_pts is None else np.vstack([done_pts, P_])
        placed.append(r); out.append((k, s, r, anchor, size, bold, route))
    return out
