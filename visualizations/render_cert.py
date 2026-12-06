"""Personal certificate ("Urkunde") for each person-node of the LBI GlowNetwork, A4 landscape.

Left: the rendered network (dark glow look, same camera as the node sheets) with the person's
node glowing and its neighbours named. Right: certificate text - header, title, "presented to",
name in script, role, headline, citation, connection list, place/date and signature lines.

Per-person text: the awards sheet (CSV: Name, Award Titles, Subtitle) gives full name, award (headline)
and citation; people.json gives the person flag, role and fallbacks; anything still empty is generated
from the network. The camera turns to each person's node (least occluded view, node in front).

usage: python render_cert.py model.3dm --node Alexander out.svg          # one certificate (SVG)
       python render_cert.py model.3dm --all certificates/              # every person -> PDF (450 dpi)
"""
import argparse, csv, json, networkx as nx, math, os, random, re, subprocess, tempfile, unicodedata
import numpy as np
from netmodel import Net, View, hull
from glowstyle import Glow, esc, hexmix

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("out", help="SVG file (single) or output folder (--all)")
ap.add_argument("--names", default=os.path.join(HERE, "node_names.json"))
ap.add_argument("--people", default=os.path.join(HERE, "people.json"))
ap.add_argument("--awards", default=os.path.join(HERE, "_award_texts.csv"), help="sheet: File, Name, Role, Award title, Subtitle")
ap.add_argument("--groups", default=os.path.join(HERE, "groups.json"), help="labs/units: top view = your group, side view = its bridges")
g_ = ap.add_mutually_exclusive_group(required=True)
g_.add_argument("--node", help="node name of the person"); g_.add_argument("--all", action="store_true")
ap.add_argument("--color", default=None, help="highlight colour (default: ice on dark, paper on white)")
ap.add_argument("--light", action="store_true", help="white paper version (no ink on the background)")
ap.add_argument("--header", default="LBI-NetMed  ·  Christmas Awards 2026")
ap.add_argument("--title", default="Award of the Season", help="title; a | splits it into two lines")
ap.add_argument("--place-date", default="Vienna  ·  December 2026")
ap.add_argument("--signed", default="LBI-NetMed")
ap.add_argument("--dpi", type=int, default=450)
ap.add_argument("--skip", default="", help="comma-separated node names to leave out with --all")
ap.add_argument("--fonts", default="caslon", choices=["caslon", "bodoni", "hoefler", "didot", "avenir"], help="type pairing")
ap.add_argument("--az", type=float, default=None, help="fix the camera azimuth (default: turned to the person)")
ap.add_argument("--el", type=float, default=None)
ap.add_argument("--dist", type=float, default=3400)
ap.add_argument("--core", default="Andreas,Scientific Advisory Board,Barbara,Julia,Andre,Stefan Thurner,Jörg",
                help="always highlighted and named: the LBI hexagon and Jörg")
ap.add_argument("--node-scale", type=float, default=1.1); ap.add_argument("--bar-scale", type=float, default=0.9)
ap.add_argument("--depth", type=float, default=None, help="fog: how much the back fades (0..1; default 0.72 dark, 0.42 white)")
ap.add_argument("--path-to", default="Jörg", help="draw the shortest path from the person to this node ('' = none)")
ap.add_argument("--dof", type=float, default=None, help="depth-of-field blur of the far third (default 2.6 dark, 1.4 white)")
a = ap.parse_args()

SERIF = "'Hoefler Text', Baskerville, Georgia, serif"
# type pairings: display font (title, award, citation, values), text font (labels, small caps, captions),
# and average glyph widths (em) used for wrapping: citation italic, headline, text
FONTS = {   # display, text, small-caps font (None: uppercase in the text font), em: citation italic, headline, text
    "caslon": ("'Big Caslon', 'Hoefler Text', serif", "'Hoefler Text', Baskerville, serif", "'Bodoni 72 Smallcaps'", 0.42, 0.47, 0.45),
    "bodoni": ("'Bodoni 72', Didot, serif", "'Bodoni 72', Didot, serif", "'Bodoni 72 Smallcaps'", 0.42, 0.46, 0.46),
    "hoefler": (SERIF, SERIF, None, 0.42, 0.45, 0.44),
    "didot": ("Didot, 'Bodoni 72', serif", "Avenir, 'Helvetica Neue', sans-serif", None, 0.45, 0.48, 0.48),
    "avenir": ("Avenir, 'Helvetica Neue', sans-serif", "Avenir, 'Helvetica Neue', sans-serif", None, 0.48, 0.50, 0.48),
}
SCRIPT = "'Snell Roundhand', 'Apple Chancery', cursive"
FD, FT, FSC, EM_CIT, EM_HEAD, EM_TXT = FONTS[a.fonts]
FS = FSC or FT                                        # spaced caps: true small caps if the pairing has them
SC = (lambda t: t) if FSC else (lambda t: t.upper())
SCSP = 0.55 if FSC else 1.0                           # small caps need less letter-spacing

def star(cx, cy, r, col, op=1.0):
    """Four-pointed twinkle star (concave sides)."""
    k = 0.22 * r
    d = (f"M{cx:.1f},{cy - r:.1f} Q{cx + k:.1f},{cy - k:.1f} {cx + r:.1f},{cy:.1f} Q{cx + k:.1f},{cy + k:.1f} {cx:.1f},{cy + r:.1f} "
         f"Q{cx - k:.1f},{cy + k:.1f} {cx - r:.1f},{cy:.1f} Q{cx - k:.1f},{cy - k:.1f} {cx:.1f},{cy - r:.1f}Z")
    return f'<path d="{d}" fill="{col}" fill-opacity="{op:.2f}"/>'
W, H = 2970, 2100
HERO = (130, 150, 1660, 1950)                         # network area (labels may use all of it)
FIT = (420, 560, 1370, 1540)                          # the network itself: smaller, more air around it
FIT_L = (400, 250, 1390, 1080)                        # white version: perspective above the top/side insets
INS_T, INS_S = (150, 1440, 880, 1960), (930, 1440, 1660, 1960)
X0, X1 = 1730, 2800                                   # text column

net = Net(a.model, a.names, a.node_scale, 12.0, a.bar_scale)
CORE = [net.index(n.strip()) for n in a.core.split(",") if n.strip()]
people = {k: v for k, v in json.load(open(a.people, encoding="utf-8")).items() if not k.startswith("_")}

def fold(s):
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower().strip()

ALIAS = {"sebastian pirch": "Spirchman"}          # sheet name -> node name, where the node has a nickname

def node_for(label):
    """'Joel_Fischer', 'Tamás', 'Sebastian Pirch' -> node name (first name + surname initial if the node has one)."""
    f = fold(label.replace("_", " "))
    if f in ALIAS: return ALIAS[f]
    first, *rest = f.split(); sur = rest[-1] if rest else ""
    for n in net.NAME:
        parts = fold(n).replace(".", "").split()
        if parts[0] != first: continue
        if len(parts) > 1 and not sur.startswith(parts[1]): continue
        return n
    return None

def load_awards(path):
    """Sheet rows -> {node: {full_name, role, award, citation, file}}; matched on the File column (else on Name)."""
    if not path or not os.path.exists(path): return {}
    rows = list(csv.reader(open(path, encoding="utf-8")))
    hi = next(i for i, row in enumerate(rows) if any(c.strip() == "Name" for c in row))
    col = {c.strip().lower(): j for j, c in enumerate(rows[hi])}
    get = lambda row, *keys: next((row[col[k]].strip() for k in keys if k in col and col[k] < len(row) and row[col[k]].strip()), "")
    cap = lambda t: t[:1].upper() + t[1:]
    out = {}
    for row in rows[hi + 1:]:
        full = get(row, "name")
        if not full: continue
        stem = os.path.splitext(get(row, "file"))[0]
        n = node_for(stem) if stem else None
        n = n or next((node_for(" ".join(full.split()[i:])) for i in range(len(full.split())) if node_for(" ".join(full.split()[i:]))), None)
        if n is None: print(f"awards sheet: no node for '{full}'"); continue
        out[n] = {"full_name": full, "role": get(row, "role"), "award": cap(get(row, "award title", "award titles")),
                  "citation": cap(get(row, "subtitle")), "file": stem or n}
    return out

AWARDS = load_awards(a.awards)

# ---------------------------------------------------------------- network metrics (whole network, 55 nodes)
G = nx.Graph(); G.add_nodes_from(range(len(net.P))); G.add_edges_from(net.E)
_N = len(net.P)
_SP = dict(nx.all_pairs_shortest_path_length(G))
METRICS = [   # key, label, values, higher-is-better, value format, caption(node)
    ("deg", "Degree", {k: G.degree(k) for k in G}, True, "{:.0f}",
     lambda k: f"{G.degree(k)} direct link{'s' if G.degree(k) != 1 else ''}"),
    ("btw", "Betweenness", nx.betweenness_centrality(G), True, "{:.3f}",
     lambda k: f"on {100 * METRIC['btw'][k]:.0f} % of all shortest paths" if METRIC['btw'][k] >= 0.005 else "a quiet end of the network"),
    ("clo", "Closeness", nx.closeness_centrality(G), True, "{:.3f}",
     lambda k: f"{np.mean([d for j, d in _SP[k].items() if j != k]):.1f} steps to everyone, on average"),
    ("eig", "Eigenvector", nx.eigenvector_centrality(G, max_iter=5000), True, "{:.3f}",
     lambda k: "close to the well-connected" if rank("eig", k) <= 10 else
               f"best-connected link: {net.NAME[max(G[k], key=lambda j: METRIC['eig'][j])]}" if G.degree(k) else ""),
    ("clu", "Clustering", nx.clustering(G), True, "{:.2f}",
     lambda k: f"{100 * METRIC['clu'][k]:.0f} % of your links know each other" if G.degree(k) > 1 else "a single, direct line"),
    ("ecc", "Eccentricity", nx.eccentricity(G), False, "{:.0f}",
     lambda k: f"reaches everyone within {METRIC['ecc'][k]} steps"),
]
METRIC = {m[0]: m[2] for m in METRICS}
COMMS = sorted(nx.community.louvain_communities(G, seed=7), key=len, reverse=True)
COMM_OF = {k: c for c, nodes in enumerate(COMMS) for k in nodes}
Q_MOD = nx.community.modularity(G, COMMS)
COMM_FILL = ["#c9d8ea", "#e7d9c4", "#d2e5d3", "#ead0dc", "#d9d4ee", "#e9e3c2", "#cfe3e6", "#e3d2c9"]

# groups (labs, units): groups.json, file order = home group first
NIDX = {n_: i for i, n_ in enumerate(net.NAME)}
GROUPS = []                                   # (name, lead index or None, member set incl. lead)
for gname_, gd_ in json.load(open(a.groups, encoding="utf-8"))["groups"].items():
    names_ = [gd_["lead"]] + gd_["members"]
    bad_ = [n_ for n_ in names_ if n_ not in NIDX]
    if bad_: print(f"groups.json: {gname_}: unknown node(s) {', '.join(bad_)}")
    GROUPS.append((gname_, NIDX.get(gd_["lead"]), {NIDX[n_] for n_ in names_ if n_ in NIDX}))

def groups_of(k):
    return [gi for gi, gr in enumerate(GROUPS) if k in gr[2]]

def home_group(k):
    """(name, lead, members) of k's home group; falls back to its network community."""
    gs = groups_of(k)
    return GROUPS[gs[0]] if gs else ("your community", None, set(COMMS[COMM_OF[k]]))

def rank(key, k, higher=True):
    vals = METRIC[key]; x = vals[k]
    return 1 + sum(1 for j in vals if (vals[j] > x + 1e-12 if higher else vals[j] < x - 1e-12))

def _hex_normal():
    X = net.P[CORE[:6]] if len(CORE) >= 6 else None
    if X is None: return None
    _, sv, vt = np.linalg.svd(X - X.mean(0))
    return vt[2] if sv[2] < 1e-3 * sv[0] else None
HEX_N = _hex_normal()

def camera_for(k):
    """Turn the camera to node k: least occlusion of k and its links, k on the near side; whole net in view."""
    nb = net.neighbours(k); best = None
    for el in (25, 35, 45):
        for az in range(0, 360, 10):
            v = View.camera(net.c, az, el, a.dist); v.F = 1.0
            S, Z = v.proj(net.P); R = net.NODE_R / Z
            occ = 0.0
            for m in range(len(net.P)):                 # nearer nodes covering k / its neighbours
                if m == k: continue
                for t, w in [(k, 6.0)] + [(n, 1.0) for n in nb]:
                    if m != t and Z[m] < Z[t]:
                        occ += w * max(0.0, 1 - np.linalg.norm(S[m] - S[t]) / (R[m] + R[t]))
            for i, j in net.E:                          # bars passing in front of k
                if k in (i, j) or (Z[i] + Z[j]) / 2 > Z[k]: continue
                p, q = S[i], S[j]; d = q - p
                u = np.clip((S[k] - p) @ d / max(d @ d, 1e-12), 0, 1)
                occ += 4.0 * max(0.0, 1 - np.linalg.norm(S[k] - (p + u * d)) / (R[k] * 1.4))
            for n in nb:                                # links to the neighbours should not be foreshortened
                L3 = net.length(k, n) / a.dist; occ += 1.5 * max(0.0, 0.5 - np.linalg.norm(S[n] - S[k]) / max(L3, 1e-9))
            depth = (Z[k] - Z.min()) / np.ptp(Z)
            sc = occ + 3.0 * depth + 0.02 * abs(el - 35)
            if HEX_N is not None: sc += 25.0 * max(0.0, abs(v.fwd @ HEX_N) - 0.70)   # don't look into the hexagon plane
            if best is None or sc < best[0]: best = (sc, az, el)
    _, az, el = best
    return (a.az if a.az is not None else az), (a.el if a.el is not None else el)

def and_list(xs):
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]

def wrap(t, size, width, em=0.42):
    """Greedy word wrap (approximate glyph width `em`; 0.42 fits the serif italic)."""
    lines, cur = [], ""
    for w in t.split():
        cand = (cur + " " + w).strip()
        if len(cand) * size * em > width and cur: lines.append(cur); cur = w
        else: cur = cand
    return lines + ([cur] if cur else [])

def certificate(name):
    hl = net.index(name); p = dict(people.get(name, {})); aw = AWARDS.get(name, {})
    for key in ("full_name", "role", "citation"):
        if aw.get(key): p[key] = aw[key]
    if aw.get("award"): p["title"] = aw["award"]
    az, el = camera_for(hl)
    g = Glow(net, hl, a.color or ("paper" if a.light else "ice"), dark=not a.light, node_scale=a.node_scale, bar_scale=a.bar_scale, font=FT,
             core=CORE, depth=a.depth if a.depth is not None else (0.42 if a.light else 0.72),
             dof=a.dof if a.dof is not None else (1.4 if a.light else 2.6), line_scale=1.0 if a.light else 0.8)
    g.EM = EM_TXT                                      # label widths measured for the text font
    NB, deg = g.NB, net.deg
    L = a.light
    T, T2, TC, FR = ("#1c2630", "#5d6975", "#3a4652", "#7d8c99") if L else ("#eef2f5", "#9eabb7", "#c3ccd5", "#9fb4c4")
    ACC = g.ACC                                        # highlight colour as ink (neon on dark, deeper on white)
    body = g.body
    if L:
        g.HALO = "#ffffff"
        body.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')   # pure white: paper shows, no ink
    else:
        body.append(g.background(W, H, 0.30, 0.45))
    # faint star dust, deterministic per person
    rnd = random.Random(name)
    if not L: body.append('<g fill="#dfe8f0">' + "".join(
        f'<circle cx="{rnd.uniform(110, W - 110):.1f}" cy="{rnd.uniform(110, H - 110):.1f}" r="{rnd.choice((1.6, 2.2, 2.8, 3.4)):.1f}" opacity="{rnd.uniform(0.08, 0.35):.2f}"/>'
        for _ in range(140)) + "</g>")
    # double frame
    body.append(f'<rect x="90" y="90" width="{W - 180}" height="{H - 180}" fill="none" stroke="{FR}" stroke-opacity="0.55" stroke-width="2.2"/>')
    body.append(f'<rect x="106" y="106" width="{W - 212}" height="{H - 212}" fill="none" stroke="{FR}" stroke-opacity="0.30" stroke-width="1.1"/>')

    # ------------------------------------------------ network
    if L: g.zf = net.P[:, 2].min() - 130
    v = View.camera(net.c, az, el, a.dist)
    fit = FIT_L if L else FIT
    g.fit_with_floor(v, fit, az)                       # sets the shadow light ...
    v.fit(net.P, fit)                                  # ... but centre the network itself, shadow falls below
    ring = g.ring_order() if L else []
    if L:
        body.append(g.paper_shadow(v))
        body += g.scene(v, extra=[g.pane(v, ring)] if ring else [])
    else:
        body.append(g.floor_shadow(v))
        body += g.scene(v)
    kx, ky = (HERO[0] + 50, HERO[1] + 70) if L else (HERO[0] + 70, HERO[3] - 92)
    key_r = (kx - 20, ky - 40, kx + 520, ky + (210 if L else 60))
    lab_b = (HERO[0] + 20, HERO[1] + 20, HERO[2] + 40, (INS_T[1] - 40) if L else HERO[3] - 20)
    # network-science layer: degree rings, second-degree shell, shortest path to the hub
    extra_obs = []
    if L:
        body.append(g.degree_rings(v))
        shell2 = [j for j, d in _SP[hl].items() if d == 2]
        body.append(g.shell_marks(v, shell2))
        tgt = net.NAME.index(a.path_to) if a.path_to and a.path_to in net.NAME else None
        if tgt is not None and tgt != hl:
            path = nx.shortest_path(G, hl, tgt)
            svg_p, Sp = g.path_overlay(v, path, f"d = {len(path) - 1}")
            body.append(svg_p); extra_obs.append(Sp)
    clear = g.obstacle_points(v, [v.proj(net.P[ring])[0]] if ring else [])
    for Sp in extra_obs:                               # keep labels off the path too
        t_ = np.linspace(0, 1, 40)[:, None]
        clear = np.vstack([clear] + [Sp[i] + (Sp[i + 1] - Sp[i]) * t_ for i in range(len(Sp) - 1)])
    body += g.labels(v, lab_b, [key_r], 24, 21, ks=sorted(CORE, key=lambda k: net.NAME[k]),
                     bold_core=True, hl_pill=False, clear=clear, sub=(lambda k: f"k={net.deg[k]}") if L else None)
    for n_, (c_, lab) in enumerate(((ACC, "your node"), (g.core, "LBI hexagon and Jörg"))):
        body.append(f'<circle cx="{kx + 8}" cy="{ky + n_ * 38 - 7}" r="7" fill="{c_}"/>')
        body.append(g.text(kx + 30, ky + n_ * 38, lab, 22, "start", T2, spacing=1, font=FT, style="italic"))
    if L:
        yk = ky + 2 * 38
        body.append(f'<circle cx="{kx + 8}" cy="{yk - 7}" r="7" fill="none" stroke="#8796a3" stroke-width="1.1"/>'
                    f'<circle cx="{kx + 8}" cy="{yk - 7}" r="3" fill="#8796a3"/>')
        body.append(g.text(kx + 30, yk, "ring \u221d \u221ak,  k = degree", 22, "start", T2, spacing=1, font=FT, style="italic"))
        yk += 38
        body.append(f'<circle cx="{kx + 8}" cy="{yk - 7}" r="7" fill="none" stroke="{ACC}" stroke-width="1.6" stroke-dasharray="3 3"/>')
        body.append(g.text(kx + 30, yk, "two steps away", 22, "start", T2, spacing=1, font=FT, style="italic"))
        if a.path_to:
            yk += 38
            body.append(g.line((kx - 4, yk - 7), (kx + 20, yk - 7), ACC, 1, 2.4, ' stroke-dasharray="6 4"'))
            body.append(g.text(kx + 30, yk, f"shortest path to {a.path_to},  d = hops", 22, "start", T2, spacing=1, font=FT, style="italic"))

    # ------------------------------------------------ top + side view (white version), turned with the camera
    if L:
        azr = math.radians(az)
        VS = View(-np.array([math.cos(azr), math.sin(azr), 0.0]))          # elevation, looking the camera's way
        VT = View([0, 0, -1], rgt=VS.rgt)                                   # plan, sharing the horizontal axis
        inner = lambda R_: (R_[0] + 50, R_[1] + 70, R_[2] - 50, R_[3] - 50)
        Fc = min(VT.fit(net.P, inner(INS_T)), VS.fit(net.P, inner(INS_S)))       # fitted to the nodes, shared scale
        VT.fit(net.P, inner(INS_T), F=Fc); VS.fit(net.P, inner(INS_S), F=Fc)
        dof, depth = g.dof, g.depth; g.dof, g.depth = 0, 0.3
        gname, glead, gmem = home_group(hl)
        also = [GROUPS[gi] for gi in groups_of(hl)[1:]]
        # bridges: ties that leave your home group (yours solid, your group-mates' dashed)
        b_own = [(hl, j) for j in G[hl] if j not in gmem]
        b_grp = [(i, j) for i in sorted(gmem) if i != hl for j in G[i] if j not in gmem]
        reached = {}                               # other group name -> node that stands for it (its lead, else best connected)
        for j in sorted({j for _, j in b_own + b_grp}, key=lambda j: (j != home_group(j)[1], -net.deg[j])):
            reached.setdefault(home_group(j)[0] if groups_of(j) else net.NAME[j], j)
        CORE_TXT_L = g.CORE_TXT
        tw_ = lambda t_, size_: len(t_) * size_ * 0.36          # italic legend text
        rep_name = {k: gn for gn, k in reached.items()}
        tint = hexmix(ACC, "#ffffff", 0.88)
        pts = lambda P_: " ".join(f"{x:.1f},{y:.1f}" for x, y in P_)
        views = ((VT, INS_T, "Top view", "group"), (VS, INS_S, "Side view", "bridges"))
        for vv, R_, title, kind in views:
            body.append(g.line((R_[0], R_[1]), (R_[2], R_[1]), FR, 0.6, 1))
            body.append(g.text(R_[0], R_[1] + 36, SC(title), 22 if FSC else 18, "start", T2, spacing=6 * SCSP, font=FS))
            S2, Z2 = vv.proj(net.P); R2 = net.NODE_R * vv.k(Z2)
            under, over = [], []
            dot = lambda k, r_, fill, sw=1.2: f'<circle cx="{S2[k][0]:.1f}" cy="{S2[k][1]:.1f}" r="{r_:.1f}" fill="{fill}" stroke="#ffffff" stroke-width="{sw}"/>'
            rr = lambda k: max(5.5, R2[k] * 1.05)
            if kind == "group":                    # your group: tinted area with a fine rim, its members and inner ties
                head = f"{gname}  ·  {len(gmem)} member{'s' if len(gmem) != 1 else ''}"
                for gr in also:                    # other groups you belong to: dashed outline only
                    hp = hull(S2[list(gr[2])]) if len(gr[2]) >= 3 else S2[list(gr[2])]
                    under.append(f'<polygon points="{pts(hp)}" fill="none" stroke="{CORE_TXT_L}" stroke-opacity="0.55" stroke-width="1.3" '
                                 f'stroke-dasharray="5 4" stroke-linejoin="round"/>')
                hp = hull(S2[list(gmem)]) if len(gmem) >= 3 else S2[list(gmem)]
                shape = "polygon" if len(hp) >= 3 else "polyline"
                under.append(f'<{shape} points="{pts(hp)}" fill="{ACC}" stroke="{ACC}" stroke-width="35" stroke-linejoin="round" stroke-linecap="round" opacity="0.55"/>')
                under.append(f'<{shape} points="{pts(hp)}" fill="{tint}" stroke="{tint}" stroke-width="32" stroke-linejoin="round" stroke-linecap="round"/>')
                for i, j in net.E:
                    if i in gmem and j in gmem:
                        over.append(g.line(S2[i], S2[j], ACC, 0.75, 2.2))
                for k in sorted(gmem, key=lambda k: Z2[k]):
                    if k != hl: over.append(dot(k, rr(k), hexmix(ACC, "#ffffff", 0.35)))
                if glead is not None and glead != hl:          # the lead: a fine ring
                    over.append(f'<circle cx="{S2[glead][0]:.1f}" cy="{S2[glead][1]:.1f}" r="{rr(glead) + 5:.1f}" fill="none" stroke="{ACC}" stroke-width="1.2"/>')
                over.append(dot(hl, rr(hl) * 1.45, ACC, 1.6))
                # legend
                lx = R_[2]
                if also:
                    t_ = "also in " + and_list([gr[0] for gr in also])
                    over.append(g.text(lx, R_[3] - 14, t_, 18, "end", T2, font=FT, style="italic"))
                    lx -= tw_(t_, 18) + 16
                    over.append(g.line((lx - 28, R_[3] - 20), (lx, R_[3] - 20), CORE_TXT_L, 0.7, 1.3, ' stroke-dasharray="5 4"'))
                    lx -= 52
                over.append(g.text(lx, R_[3] - 14, "your group", 18, "end", ACC, font=FT, style="italic"))
                lx -= tw_("your group", 18) + 14
                over.append(f'<rect x="{lx - 26:.1f}" y="{R_[3] - 27:.1f}" width="26" height="14" rx="7" fill="{tint}" stroke="{ACC}" stroke-opacity="0.55" stroke-width="1.2"/>')
                lab_ks, lab_soft, lab_name = sorted(gmem - {hl}), sorted(gmem), None
                fade = 0.55
            else:                                  # bridges: ties leaving your group and the groups they reach
                n_ = len(reached)
                head = f"{gname}: ties to {n_} other group{'s' if n_ != 1 else ''}"
                for k in gmem:
                    if k != hl: over.append(dot(k, rr(k) * 0.8, tint))
                for i, j in b_grp:
                    over.append(g.line(S2[i], S2[j], ACC, 0.8, 1.6, ' stroke-dasharray="6 4"'))
                for i, j in b_own:
                    over.append(g.line(S2[i], S2[j], ACC, 0.95, 3.0))
                for j in {j for _, j in b_own + b_grp}:
                    big_ = j in rep_name
                    over.append(f'<circle cx="{S2[j][0]:.1f}" cy="{S2[j][1]:.1f}" r="{rr(j) + (3 if big_ else 0):.1f}" fill="#ffffff" '
                                f'stroke="{hexmix(ACC, T, 0.35)}" stroke-width="{2.0 if big_ else 1.3}"/>')
                over.append(dot(hl, rr(hl) * 1.45, ACC, 1.6))
                lx = R_[2]
                over.append(g.text(lx, R_[3] - 14, "your group's ties", 18, "end", T2, font=FT, style="italic"))
                lx -= tw_("your group's ties", 18) + 12
                over.append(g.line((lx - 30, R_[3] - 20), (lx, R_[3] - 20), ACC, 0.8, 1.6, ' stroke-dasharray="6 4"'))
                lx -= 50
                over.append(g.text(lx, R_[3] - 14, "your ties", 18, "end", T2, font=FT, style="italic"))
                lx -= tw_("your ties", 18) + 12
                over.append(g.line((lx - 30, R_[3] - 20), (lx, R_[3] - 20), ACC, 0.95, 3.0))
                lab_ks, lab_soft = sorted(rep_name), sorted(rep_name)
                lab_name = lambda k: net.NAME[k] if k == hl else rep_name.get(k, net.NAME[k])
                fade = 0.6
            body.append(g.text(R_[2], R_[1] + 36, head, 19, "end", T2, font=FT, style="italic"))
            body += under
            body.append(f'<g opacity="{fade}">' + "".join(g.scene(vv, "soft2", extra=[g.pane(vv, ring, 0.06)] if ring else [])) + "</g>")
            body += over
            body += g.labels(vv, (R_[0], R_[1] + 50, R_[2], R_[3] - 40), [(R_[0], R_[1], R_[2], R_[1] + 50)], 19, 16,
                             hl_pill=False, bold_core=True, only=lab_ks, soft=lab_soft, name_of=lab_name,
                             clear=g.obstacle_points(vv, [vv.proj(net.P[ring])[0]] if ring else []))
        g.dof, g.depth = dof, depth

    # ------------------------------------------------ certificate text (own list: centred vertically below)
    col = []
    tx = lambda *args, **kw: col.append(g.text(*args, **kw))
    tx(X0, 345, SC(a.header), 24 if FSC else 21, "start", ACC, spacing=7 * SCSP, font=FS)
    tl = a.title.split("|")
    for n_, t_ in enumerate(tl):
        tx(X0, 465 + n_ * 108, t_, 96, "start", T, font=FD, style="italic")
    y = 465 + (len(tl) - 1) * 108 + 58
    col.append(g.line((X0, y), (X0 + 150, y), ACC, 1, 1.6))
    col.append(star(X0 + 176, y, 15, ACC))
    col.append(g.line((X0 + 202, y), (X0 + 352, y), ACC, 1, 1.6))
    y += 80
    tx(X0, y, SC("Presented to"), 23 if FSC else 19, "start", T2, spacing=7 * SCSP, font=FS)
    full = p.get("full_name") or name
    nsize = min(112, (X1 - X0) / (0.43 * max(len(full), 1)))
    y += 30 + nsize * 0.82
    tx(X0 - 4, y, full, round(nsize), "start", ACC, font=SCRIPT)
    y += 70
    if p.get("role"):
        tx(X0, y, SC(p["role"]), 23 if FSC else 19, "start", T2, spacing=7 * SCSP, font=FS); y += 30
    y += 75
    head = p.get("title") or f"Node {hl + 1:02d} of {len(net.P)} in the GlowNetwork"
    hsize = 50 if len(head) * 50 * EM_HEAD <= X1 - X0 - 44 else 44
    col.append(star(X0 + 13, y - 16, 15, ACC))
    for n_, ln in enumerate(wrap(head, hsize, X1 - X0 - 44, EM_HEAD)):
        if n_: y += hsize * 1.15
        tx(X0 + 44, y, ln, hsize, "start", T, font=FD)
    y += 62
    if p.get("citation"):
        cit = p["citation"]
    else:
        links = f"{len(NB)} acrylic link{'s' if len(NB) != 1 else ''}"
        who = and_list([net.NAME[k] for k in NB]) if len(NB) <= 4 else "colleagues, groups and partners across the network"
        cit = (f"Your place in the LBI GlowNetwork, the glowing model of the people, groups and partners of "
               f"LBI-NetMed. Your node is joined by {links} to {who}.")
    for ln in wrap(cit, 29, X1 - X0, EM_CIT):
        # the italic face sets a gap before full stops: pull them back with an explicit offset
        raw = re.sub(r"(?<=\S)\.(?!\d)", '<tspan dx="-0.1em">.</tspan>', esc(ln))   # not in decimals
        tx(X0, y, "", 29, "start", TC, font=FD, style="italic", tail=raw); y += 42
    # connections: names only
    y += 40
    tx(X0, y, SC("Connections"), 20 if FSC else 16, "start", T2, spacing=6 * SCSP, font=FS)
    col.append(g.line((X0, y + 14), (X1, y + 14), FR, 0.35 if not L else 0.6, 1))
    y += 52
    # names separated by a dot placed with explicit offsets (no space glyphs: even in every font)
    lines, cur, cur_w = [], [], 0.0
    for k in NB:
        w_ = len(net.NAME[k]) * 25 * EM_TXT + 40
        if cur and cur_w + w_ > X1 - X0: lines.append(cur); cur, cur_w = [], 0.0
        cur.append(net.NAME[k]); cur_w += w_
    if cur: lines.append(cur)
    for names in lines:
        inner = esc(names[0]) + "".join(f'<tspan dx="13" fill="{ACC}">·</tspan><tspan dx="13">{esc(n)}</tspan>' for n in names[1:])
        col.append(f'<text x="{X0}" y="{y:.1f}" font-family="{FT}" font-size="25" fill="{T}">{inner}</text>'); y += 36
    # network metrics of this node
    y += 34
    tx(X0, y, SC("Network metrics"), 20 if FSC else 16, "start", T2, spacing=6 * SCSP, font=FS)
    tx(X1, y, f"#  rank among all {_N} nodes", 19, "end", T2, font=FT, style="italic")
    col.append(g.line((X0, y + 14), (X1, y + 14), FR, 0.35 if not L else 0.6, 1))
    y += 62
    gap = 44; cw = (X1 - X0 - 2 * gap) / 3
    for n_, (key, lab, vals, hi, fmt, cap) in enumerate(METRICS):
        r_, c_ = divmod(n_, 3)
        cx, cy = X0 + c_ * (cw + gap), y + r_ * 160
        undefined = key == "clu" and G.degree(hl) < 2
        rk = rank(key, hl, hi); frac = 1 - (rk - 1) / (_N - 1)
        tx(cx, cy, SC(lab), 21 if FSC else 17, "start", T2, spacing=5 * SCSP, font=FS)
        tx(cx, cy + 46, "–" if undefined else fmt.format(vals[hl]), 40, "start", T, font=FD)
        if not undefined: tx(cx + cw, cy + 46, f"#{rk}", 22, "end", ACC, font=FT)
        col.append(g.line((cx, cy + 66), (cx + cw, cy + 66), FR, 0.35, 2))
        if not undefined: col.append(g.line((cx, cy + 66), (cx + max(cw * frac, 3), cy + 66), ACC, 0.95, 3.2))
        for m_, ln in enumerate(wrap(cap(hl), 21, cw, EM_TXT * 0.85)[:2]):
            tx(cx, cy + 98 + m_ * 26, ln, 21, "start", TC, font=FT, style="italic")
    y_end = y + 160 + 124
    dy = max(0.0, (1720 - y_end) / 2 - 40)            # centre the block between frame top and signatures (slightly high)
    body.append(f'<g transform="translate(0 {dy:.1f})">' + "".join(col) + "</g>")
    # signature lines
    for xa, lab in ((X0, a.place_date), (X0 + 590, a.signed)):
        body.append(g.line((xa, 1800), (xa + 440, 1800), ACC, 0.9, 2.2))
        body.append(g.text(xa, 1842, SC(lab), 22 if FSC else 18, "start", T2, spacing=6 * SCSP, font=FS))
    return g.svg(W, H, f"LBI NetMed Christmas Awards — {full}")

def slug(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")

def to_pdf(svg_path, pdf_path, dpi):
    from PIL import Image
    png = svg_path[:-4] + ".png"
    subprocess.run(["rsvg-convert", "-w", str(round(297 / 25.4 * dpi)), "-h", str(round(210 / 25.4 * dpi)), svg_path, "-o", png], check=True)
    Image.open(png).convert("RGB").save(pdf_path, resolution=dpi, quality=95, subsampling=0, title="LBI GlowNetwork certificate")
    os.remove(png)

if a.all:
    os.makedirs(a.out, exist_ok=True)
    skip = {n.strip() for n in a.skip.split(",") if n.strip()}
    todo = [n for n in net.NAME if (n in AWARDS if AWARDS else people.get(n, {}).get("person")) and n not in skip]
    missing = [n for n in net.NAME if n not in people]
    if missing: print("not in people.json (skipped):", ", ".join(missing))
    with tempfile.TemporaryDirectory() as tmp:
        for i, n in enumerate(sorted(todo, key=str.lower), 1):
            svg = os.path.join(tmp, slug(n) + ".svg")
            open(svg, "w", encoding="utf-8").write(certificate(n))
            to_pdf(svg, os.path.join(a.out, f"GlowNetwork_certificate_{slug(AWARDS.get(n, {}).get('file', n))}.pdf"), a.dpi)
            print(f"[{i:2d}/{len(todo)}] {n}", flush=True)
else:
    open(a.out, "w", encoding="utf-8").write(certificate(a.node))
    print("wrote", a.out)
