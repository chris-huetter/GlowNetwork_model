"""Personal certificate ("Urkunde") for each person-node of the LBI GlowNetwork, A4 landscape.

Left: the rendered network (dark glow look, same camera as the node sheets) with the person's
node glowing and its neighbours named. Right: certificate text - header, title, "presented to",
name in script, role, headline, citation, connection list, place/date and signature lines.

Per-person text: the awards sheet (CSV: Name, Award Titles, Subtitle) gives full name, award (headline)
and citation; people.json gives the person flag, role and fallbacks; anything still empty is generated
from the network. The camera turns to each person's node (least occluded view, node in front).

usage: python render_cert.py model.3dm --node Alexander out.svg          # one certificate (SVG)
       python render_cert.py model.3dm --all certificates/              # every person -> print PDF (600 dpi art, vector text)
"""
import sys, argparse, csv, json, networkx as nx, math, os, random, re, subprocess, tempfile, unicodedata
import numpy as np
from netmodel import Net, View, hull
from glowstyle import Glow, esc, hexmix

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("out", help="SVG file (single) or output folder (--all)")
ap.add_argument("--names", default=os.path.join(HERE, "node_names.json"))
ap.add_argument("--people", default=os.path.join(HERE, "people.json"))
ap.add_argument("--awards", default=next((p_ for p_ in (os.path.join(HERE, "_award_texts.csv"), os.path.join(HERE, "..", "_award_texts.csv"))
                                         if os.path.exists(p_)), None), help="sheet: File, Name, Role, Award title, Subtitle")
ap.add_argument("--construct", default="", help="construction nodes (e.g. LBI): drawn, but not counted as nodes of the network")
ap.add_argument("--groups", default=os.path.join(HERE, "groups.json"), help="labs/units: top view = your group, side view = its bridges")
g_ = ap.add_mutually_exclusive_group(required=True)
g_.add_argument("--node", help="node name of the person"); g_.add_argument("--all", action="store_true")
ap.add_argument("--color", default=None, help="highlight colour (default: ice on dark, paper on white)")
ap.add_argument("--light", action="store_true", help="white paper version (no ink on the background)")
ap.add_argument("--header", default="LBI-NetMed  ·  Christmas Awards 2026")
ap.add_argument("--title", default="Award of the Season", help="title; a | splits it into two lines")
ap.add_argument("--place-date", default="Vienna  ·  December 2026")
ap.add_argument("--signed", default="LBI-NetMed")
ap.add_argument("--dpi", type=int, default=600)
ap.add_argument("--skip", default="", help="comma-separated node names to leave out with --all")
ap.add_argument("--only", default="", help="comma-separated node names: with --all, render just these")
ap.add_argument("--fonts", default="caslon", choices=["caslon", "bodoni", "hoefler", "didot", "avenir"], help="type pairing")
ap.add_argument("--az", type=float, default=None, help="fix the camera azimuth (default: turned to the person)")
ap.add_argument("--el", type=float, default=None)
ap.add_argument("--dist", type=float, default=3400)
ap.add_argument("--core", default="Andreas,Scientific Advisory Board,Barbara,Julia,André,Stefan Thurner,Jörg",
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
    "caslon": ("'Big Caslon', 'Hoefler Text', serif", "'Hoefler Text', Baskerville, serif", "'Bodoni 72 Smallcaps'", 0.45, 0.47, 0.45),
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

def view_icon(cx, cy, r, face, ink, acc):
    """Isometric cube: 'all' faces tinted (3D view), or the 'top' / 'side' face filled (orthographic views)."""
    h = 0.866 * r
    faces = ([(cx, cy - r), (cx + h, cy - r / 2), (cx, cy), (cx - h, cy - r / 2)],             # top
             [(cx - h, cy - r / 2), (cx, cy), (cx, cy + r), (cx - h, cy + r / 2)],             # left
             [(cx, cy), (cx + h, cy - r / 2), (cx + h, cy + r / 2), (cx, cy + r)])             # right
    fill = {"all": (0.55, 0.22, 0.85), "top": (0.9, 0.0, 0.0), "side": (0.0, 0.0, 0.9)}[face]
    return "".join(f'<polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in P_)}" fill="{acc}" fill-opacity="{op}" '
                   f'stroke="{ink}" stroke-width="1.3" stroke-linejoin="round"/>' for P_, op in zip(faces, fill))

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
LEG = (150, 1150, 1640, 1395)
PANEL = "#f4f7fa"                                      # top / side view panel
STRUCT_COL = "#5d7393"                                # LBI-structure links (slate)                         # white version: node legend strip under the 3D view
NODE_TYPES = [   # label, node names (None = every person), what it is
    ("person", None, "researchers, staff, fellows"),
    ("mob", ["TransMed", "i2O", "QuantMed", "VR+Tech"], "Menche Lab subgroups"),
    ("partners", ["Network Partners", "Partner Organisations", "Spinoffs"], "partners, spin-offs"),
    ("advisory board", ["Scientific Advisory Board"], "SAB"),
    ("institute hub", ["LBI"], "LBI, hexagon centre"),
]
X0, X1 = 1730, 2800                                   # text column

net = Net(a.model, a.names, a.node_scale, 12.0, a.bar_scale)
# extended nodes: people outside the physical model ("guest_of" in people.json), added only for their own
# certificate, so the network everyone else's metrics describe stays the model as built
GUESTS = {n_: v_["guest_of"] for n_, v_ in json.load(open(a.people, encoding="utf-8")).items()
          if not n_.startswith("_") and isinstance(v_, dict) and v_.get("guest_of")}
_want = {n_.strip() for n_ in a.only.split(",") if n_.strip()} if a.all else {a.node}
for n_, anchor_ in GUESTS.items():
    if n_ in _want and anchor_ in net.NAME and n_ not in net.NAME:
        net.add_node(n_, net.index(anchor_))
CORE = [net.index(n.strip()) for n in a.core.split(",") if n.strip()]
CONSTRUCT = {net.index(n.strip()) for n in a.construct.split(",") if n.strip() in net.NAME}
# link types: LBI structure (between structural nodes: hub, hexagon + director, mobs, partner nodes)
# vs. group membership (a member to their lab head, mob or mentor)
STRUCT_NODES = set(CORE) | {net.index(n) for n in ("LBI", "TransMed", "i2O", "QuantMed", "VR+Tech", "Network Partners",
                                                    "Partner Organisations", "Spinoffs") if n in net.NAME}
STRUCT_E = {frozenset(e) for e in net.E if e[0] in STRUCT_NODES and e[1] in STRUCT_NODES}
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
        if n is None:
            if stem not in GUESTS: print(f"awards sheet: no node for '{full}'")      # guests: rendered on their own
            continue
        out[n] = {"full_name": full, "role": get(row, "role"), "award": cap(get(row, "award title", "award titles")),
                  "citation": cap(get(row, "subtitle")), "file": stem or n}
    return out

AWARDS = load_awards(a.awards)

# ---------------------------------------------------------------- network metrics (whole network without construction nodes)
G = nx.Graph(); G.add_nodes_from(k for k in range(len(net.P)) if k not in CONSTRUCT)
G.add_edges_from((i, j) for i, j in net.E if i not in CONSTRUCT and j not in CONSTRUCT)
assert nx.is_connected(G), "network falls apart without the construction nodes"
net.deg = np.array([G.degree(k) if k in G else 0 for k in range(len(net.P))])   # k everywhere = network degree
_N = G.number_of_nodes()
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
GROUP_ALSO = {}                               # group -> (number of lab members outside the model, their affiliation)
GROUP_HEAD = {}                               # group -> header text in place of the member count (optional "head")
for gname_, gd_ in json.load(open(a.groups, encoding="utf-8"))["groups"].items():
    names_ = ([gd_["lead"]] if gd_.get("lead") else []) + gd_["members"]
    bad_ = [n_ for n_ in names_ if n_ not in NIDX and n_ not in GUESTS]
    if bad_: print(f"groups.json: {gname_}: unknown node(s) {', '.join(bad_)}")
    lead_ = NIDX.get(gd_.get("lead") or "")
    if all(n_ in GUESTS for n_ in gd_["members"]) and not any(n_ in NIDX for n_ in names_): continue   # a guest's group, guest not here
    GROUP_ALSO[gname_] = (len([n_ for n_ in gd_.get("also", []) if n_.strip()]), gd_.get("also_at", "elsewhere"))
    if gd_.get("head"): GROUP_HEAD[gname_] = gd_["head"]
    GROUPS.append((gname_, None if lead_ in CONSTRUCT else lead_, {NIDX[n_] for n_ in names_ if n_ in NIDX and NIDX[n_] not in CONSTRUCT}))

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

def node_legend(g, T, T2, ACC):
    """Legend under the 3D view: node types, node size (links x role), link types (structure vs. membership), degree.
    Set for print: no type below 6.5 pt (23 units), descriptions kept short."""
    x0, y0, x1, y1 = LEG
    out = [g.line((x0, y0), (x1, y0), "#7d8c99", 1, 1.4)]
    hd = lambda x, t: out.append(g.text(x, y0 + 32, SC(t), 23 if FSC else 19, "start", T2, spacing=5 * SCSP, font=FS))
    note = lambda x, y, t, w: [out.append(g.text(x, y + i_ * 27, ln, 23, "start", T2, font=FT, style="italic"))
                               for i_, ln in enumerate(wrap(t, 23, w, 0.40))]
    row = lambda x, y, lab, what: out.append(g.text(x, y, lab, 24, "start", T, font=FT,
                                  tail=f'<tspan dx="9" font-size="23" fill="{T2}" font-style="italic">{esc(what)}</tspan>' if what else ""))
    named = {n for _, ns, _ in NODE_TYPES if ns for n in ns}
    R = dict(zip(net.NAME, net.NODE_R))
    small, mid, big = (sorted(set(np.round(net.NODE_R, 1))) + [0, 0, 0])[:3]
    rs = lambda r_: 4.5 + (r_ - small) / max(big - small, 1e-9) * 8.0
    dy, ytop = 34, y0 + 68
    # 1 node types
    cx = x0
    hd(cx, "Node types")
    for n_, (lab, names, what) in enumerate(NODE_TYPES):
        members = [n for n in net.NAME if (n not in named and people.get(n, {}).get("person"))] if names is None else names
        y = ytop + n_ * dy
        core_like = all(net.NAME.index(n) in CORE for n in members if n in net.NAME)
        r_ = rs(np.median([R[n] for n in members if n in R]))
        out.append(f'<circle cx="{cx + 12}" cy="{y - 7}" r="{r_:.1f}" fill="{g.core if core_like else "#ffffff"}" '
                   f'stroke="{g.core if core_like else "#5d6b78"}" stroke-width="1.4"/>')
        row(cx + 34, y, lab, f"{len(members)} · {what}")
    # 2 node size = links x role
    cx = x0 + 450
    hd(cx, "Node size")
    for n_, (r_m, lab, what) in enumerate([(big, "large", "director, largest lab"),
                                          (mid, "medium", "PIs, board, mobs"),
                                          (small, "small", "members, partners, hub")]):
        y = ytop + n_ * dy
        out.append(f'<circle cx="{cx + 12}" cy="{y - 7}" r="{rs(r_m):.1f}" fill="#ffffff" stroke="#5d6b78" stroke-width="1.4"/>')
        row(cx + 34, y, lab, what)
    note(cx, ytop + 3 * dy + 2, "size = degree (network) and role in the LBI structure (function)", 370)
    # 3 link types
    cx = x0 + 870
    hd(cx, "Link types")
    y = ytop
    out.append(g.line((cx, y - 7), (cx + 34, y - 7), "#c3ced8", 1, 6) + g.line((cx, y - 7), (cx + 34, y - 7), STRUCT_COL, 1, 2.0))
    row(cx + 46, y, "LBI structure", "hub, hexagon, mobs")
    y += dy
    out.append(g.line((cx, y - 7), (cx + 34, y - 7), "#c3ced8", 1, 6) + g.line((cx, y - 7), (cx + 34, y - 7), "#ffffff", 1, 1.6))
    row(cx + 46, y, "group member", "to head, mob, mentor")
    note(cx, y + 34, "Menche Lab: hierarchical, members link to their mob. Rendeiro, Guthrie, Geist labs: "
                     "star-shaped, the head links every member.", 400)
    # 4 degree rings
    cx = x0 + 1300
    hd(cx, "Degree k")
    rn = 4.0; xx = cx + 2
    for k_ in (1, 3, 12):
        rr = rn * (1.25 + 0.62 * math.sqrt(k_)) * 2.0
        out.append(f'<circle cx="{xx + rr:.1f}" cy="{y0 + 96:.1f}" r="{rr:.1f}" fill="none" stroke="#6f7e8b" stroke-width="1.4"/>'
                   f'<circle cx="{xx + rr:.1f}" cy="{y0 + 96:.1f}" r="2.8" fill="#6f7e8b"/>')
        out.append(g.text(xx + rr, y0 + 96 + 28 + 26, f"k={k_}", 23, "middle", T2, font=FT, style="italic"))
        xx += 2 * rr + 12
    note(cx, ytop + 4 * dy - 6, "ring \u221d \u221ak, k = links", 190)
    return "".join(out)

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
    if a.light: g.MIN_TEXT = 23                        # print: no type below 6.5 pt (23 units = 2.3 mm)
    g.SKIP = CONSTRUCT                                 # construction nodes: no degree ring, not a neighbour
    g.STRUCT_E = STRUCT_E                              # LBI-structure links: drawn with a fine slate core
    g.NB = [k for k in g.NB if k not in CONSTRUCT]; g.NBS = set(g.NB)
    NB, deg = g.NB, net.deg
    L = a.light
    T, T2, TC, FR = ("#1c2630", "#34404b", "#27323c", "#7d8c99") if L else ("#eef2f5", "#9eabb7", "#c3ccd5", "#9fb4c4")
    ACC = g.ACC                                        # highlight colour as ink (neon on dark, deeper on white)
    body = g.body
    if L:
        g.HALO = "#ffffff"
        body.append(f'<rect width="{W}" height="{H}" fill="#ffffff" data-print="art"/>')   # pure white: paper shows, no ink
    else:
        body.append(g.background(W, H, 0.30, 0.45))
    # faint star dust, deterministic per person
    rnd = random.Random(name)
    if not L: body.append('<g fill="#dfe8f0">' + "".join(
        f'<circle cx="{rnd.uniform(110, W - 110):.1f}" cy="{rnd.uniform(110, H - 110):.1f}" r="{rnd.choice((1.6, 2.2, 2.8, 3.4)):.1f}" opacity="{rnd.uniform(0.08, 0.35):.2f}"/>'
        for _ in range(140)) + "</g>")
    # double frame
    body.append(f'<rect x="90" y="90" width="{W - 180}" height="{H - 180}" fill="none" stroke="{FR}" stroke-opacity="0.55" stroke-width="2.2"/>')
    body.append(f'<rect x="106" y="106" width="{W - 212}" height="{H - 212}" fill="none" stroke="{FR}" stroke-opacity="0.45" stroke-width="1.4"/>')

    # ------------------------------------------------ network
    if L: g.zf = net.P[:, 2].min() - 130
    v = View.camera(net.c, az, el, a.dist)
    fit = FIT_L if L else FIT
    g.fit_with_floor(v, fit, az)                       # sets the shadow light ...
    v.fit(net.P, fit)                                  # ... but centre the network itself, shadow falls below
    ring = g.ring_order() if L else []
    body.append('<g data-print="art">')               # the rendered 3D view: an image in the print PDF (print_pdf.py)
    if L:
        body.append(g.paper_shadow(v, shade=1.8))         # grey floor shadow a bit stronger; the glow unchanged
        body += g.scene(v, extra=[g.pane(v, ring)] if ring else [])
    else:
        body.append(g.floor_shadow(v))
        body += g.scene(v)
    body.append('</g>')
    kx, ky = (HERO[0] + 50, HERO[1] + 100) if L else (HERO[0] + 70, HERO[3] - 92)
    key_r = (kx - 20, ky - (85 if L else 40), kx + 560, ky + (230 if L else 60))
    if L:                                              # "3D view" heading, same family as the top / side view titles
        body.append(view_icon(kx + 8, ky - 60, 13, "all", T2, ACC))
        body.append(g.text(kx + 38, ky - 52, SC("3D view"), 24 if FSC else 20, "start", T2, spacing=6 * SCSP, font=FS))
    lab_b = (HERO[0] + 20, HERO[1] + 20, HERO[2] + 40, (INS_T[1] - 40) if L else HERO[3] - 20)
    # network-science layer: degree rings, second-degree shell, shortest path to the hub
    extra_obs, shell2, path = [], [], []
    if L:
        body.append(g.degree_rings(v))
        shell2 = [j for j, d in _SP[hl].items() if d == 2]
        body.append(g.shell_marks(v, shell2))
        tgt = net.NAME.index(a.path_to) if a.path_to and a.path_to in net.NAME else None
        if tgt is not None and tgt != hl:
            paths = list(nx.all_shortest_paths(G, hl, tgt))          # every shortest path, all highlighted
            d_ = len(paths[0]) - 1
            for i_, pth in enumerate(paths):
                svg_p, Sp = g.path_overlay(v, pth, (f"d = {d_}" + (f"  ·  {len(paths)} paths" if len(paths) > 1 else "")) if i_ == 0 else None)
                body.append(svg_p); extra_obs.append(Sp)
            path = [hl] + sorted({x for pth in paths for x in pth[1:-1]}) + [tgt]
    clear = g.obstacle_points(v, [v.proj(net.P[ring])[0]] if ring else [])
    for Sp in extra_obs:                               # keep labels off the path too
        t_ = np.linspace(0, 1, 40)[:, None]
        clear = np.vstack([clear] + [Sp[i] + (Sp[i + 1] - Sp[i]) * t_ for i in range(len(Sp) - 1)])
    # every marked node is named: neighbours, hexagon + Jörg, the path's stops, then the two-steps-away shell (faint)
    lab_ks = list(dict.fromkeys(sorted(CORE, key=lambda k: net.NAME[k]) + path[1:-1] + sorted(shell2, key=lambda k: -net.deg[k])))
    avoid_p = [key_r] + ([g.path_label_rect] if getattr(g, "path_label_rect", None) else []) + ([LEG] if L else [])
    if L: body.append(node_legend(g, T, T2, ACC))
    body += g.labels(v, lab_b, avoid_p, 27, 24, ks=lab_ks, faint=set(shell2) - set(CORE) - set(path), near=set(path[1:-1]) - set(CORE),
                     bold_core=True, hl_pill=False, clear=clear, sub=(lambda k: f"k={net.deg[k]}") if L else None)
    for n_, (c_, lab) in enumerate(((ACC, "your node"), (g.core, "LBI hexagon and Jörg"))):
        body.append(f'<circle cx="{kx + 8}" cy="{ky + n_ * 42 - 8}" r="7.5" fill="{c_}"/>')
        body.append(g.text(kx + 30, ky + n_ * 42, lab, 24, "start", T2, spacing=1, font=FT, style="italic"))
    if L:
        yk = ky + 2 * 42
        body.append(f'<circle cx="{kx + 8}" cy="{yk - 8}" r="7.5" fill="none" stroke="#6f7e8b" stroke-width="1.4"/>'
                    f'<circle cx="{kx + 8}" cy="{yk - 8}" r="3" fill="#6f7e8b"/>')
        body.append(g.text(kx + 30, yk, "ring \u221d \u221ak,  k = degree", 24, "start", T2, spacing=1, font=FT, style="italic"))
        yk += 42
        body.append(f'<circle cx="{kx + 8}" cy="{yk - 8}" r="7.5" fill="none" stroke="{ACC}" stroke-width="1.8" stroke-dasharray="3 3"/>')
        body.append(g.text(kx + 30, yk, "two steps away", 24, "start", T2, spacing=1, font=FT, style="italic"))
        if a.path_to:
            yk += 42
            body.append(g.line((kx - 4, yk - 8), (kx + 20, yk - 8), ACC, 1, 2.4, ' stroke-dasharray="6 4"'))
            body.append(g.text(kx + 30, yk, f"shortest path(s) to {a.path_to},  d = hops", 24, "start", T2, spacing=1, font=FT, style="italic"))

    # ------------------------------------------------ top + side view (white version), turned with the camera
    if L:
        inner = lambda R_: (R_[0] + 50, R_[1] + 70, R_[2] - 50, R_[3] - 50)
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
        try:                                       # italic legend text, measured with the real face where it exists
            from PIL import ImageFont
            _fi = ImageFont.truetype("/System/Library/Fonts/Supplemental/Hoefler Text.ttc", 100, index=2)
            tw_ = lambda t_, size_: _fi.getlength(t_) * size_ / 100 + 4
        except Exception:
            tw_ = lambda t_, size_: len(t_) * size_ * 0.43
        rep_name = {k: gn for gn, k in reached.items()}
        # side view direction: the elevation (and with it the plan's orientation) where the highlighted nodes stand
        # apart best; ties go to the camera's own direction
        K_side = {hl} | set(gmem) | {j for _, j in b_own + b_grp}
        def crowding(vv, R_, K):
            vv.fit(net.P, inner(R_))
            S2, Z2 = vv.proj(net.P); r = np.maximum(5.5, net.NODE_R * vv.k(Z2) * 1.05) + 4
            w = np.full(len(S2), 0.25); w[list(K)] = 1.0
            sc = 0.0
            for i in K:
                ov = np.clip(r + r[i] + 8 - np.linalg.norm(S2 - S2[i], axis=1), 0, None); ov[i] = 0
                sc += float((ov * w).sum())
            return sc
        best_s = None
        for az_s in range(0, 360, 10):
            azr = math.radians(az_s)
            VS_ = View(-np.array([math.cos(azr), math.sin(azr), 0.0])); VT_ = View([0, 0, -1], rgt=VS_.rgt)
            dturn = abs((az_s - az + 180) % 360 - 180)
            sc = crowding(VS_, INS_S, K_side) + 0.5 * crowding(VT_, INS_T, {hl} | set(gmem)) + 0.02 * dturn
            if best_s is None or sc < best_s[0]: best_s = (sc, VS_, VT_)
        _, VS, VT = best_s
        Fc = min(VT.fit(net.P, inner(INS_T)), VS.fit(net.P, inner(INS_S)))       # fitted to the nodes, shared scale
        VT.fit(net.P, inner(INS_T), F=Fc); VS.fit(net.P, inner(INS_S), F=Fc)
        tint = hexmix(ACC, "#ffffff", 0.88)
        pts = lambda P_: " ".join(f"{x:.1f},{y:.1f}" for x, y in P_)
        views = ((VT, INS_T, "Top view", "group"), (VS, INS_S, "Side view", "bridges"))
        for vv, R_, title, kind in views:
            hdr_h = 50                             # header band kept free of labels
            body.append(g.line((R_[0], R_[1]), (R_[2], R_[1]), FR, 1, 1.4))
            body.append(view_icon(R_[0] + 12, R_[1] + 28, 12, "top" if kind == "group" else "side", T2, ACC))
            body.append(g.text(R_[0] + 38, R_[1] + 36, SC(title), 24 if FSC else 20, "start", T2, spacing=6 * SCSP, font=FS))
            S2, Z2 = vv.proj(net.P); R2 = net.NODE_R * vv.k(Z2)
            # orthographic views as flat technical drawings on a pale gridded panel (the 3D view is the rendered one)
            px0, py0, px1, py1 = R_[0], R_[1] + 52, R_[2], R_[3] - 36
            body.append(f'<rect x="{px0}" y="{py0}" width="{px1 - px0}" height="{py1 - py0}" rx="4" fill="{PANEL}"/>')
            body.append("".join(g.line((x_, py0), (x_, py1), "#dfe6ec", 1, 0.7) for x_ in np.arange(px0 + 30, px1, 30)) +
                        "".join(g.line((px0, y_), (px1, y_), "#dfe6ec", 1, 0.7) for y_ in np.arange(py0 + 30, py1, 30)))
            under, over = [], []
            dot = lambda k, r_, fill, sw=1.2: f'<circle cx="{S2[k][0]:.1f}" cy="{S2[k][1]:.1f}" r="{r_:.1f}" fill="{fill}" stroke="#ffffff" stroke-width="{sw}"/>'
            rr = lambda k: max(5.5, R2[k] * 1.05)
            if kind == "group":                    # your group: tinted area with a fine rim, its members and inner ties
                n_out, at_ = GROUP_ALSO.get(gname, (0, ""))
                n_all = len(gmem) + n_out
                head = GROUP_HEAD.get(gname) or (f"{gname}  ·  {n_all} member{'s' if n_all != 1 else ''}" + (f":  {len(gmem)} LBI,  {n_out} {at_}" if n_out else ""))
                for gr in also:                    # other groups you belong to: dashed outline only
                    hp = hull(S2[list(gr[2])]) if len(gr[2]) >= 3 else S2[list(gr[2])]
                    under.append(f'<polygon points="{pts(hp)}" fill="none" stroke="{hexmix(CORE_TXT_L, PANEL, 0.4)}" stroke-width="1.6" '
                                 f'stroke-dasharray="5 4" stroke-linejoin="round"/>')
                hp = hull(S2[list(gmem)]) if len(gmem) >= 3 else S2[list(gmem)]
                shape = "polygon" if len(hp) >= 3 else "polyline"
                under.append(f'<{shape} points="{pts(hp)}" fill="{ACC}" stroke="{ACC}" stroke-width="35" stroke-linejoin="round" stroke-linecap="round" opacity="0.55"/>')
                under.append(f'<{shape} points="{pts(hp)}" fill="{tint}" stroke="{tint}" stroke-width="32" stroke-linejoin="round" stroke-linecap="round"/>')
                for i, j in net.E:
                    if i in gmem and j in gmem:
                        over.append(g.line(S2[i], S2[j], hexmix(ACC, PANEL, 0.2), 1, 2.4))
                for k in sorted(gmem, key=lambda k: Z2[k]):
                    if k != hl: over.append(dot(k, rr(k), hexmix(ACC, "#ffffff", 0.35)))
                if glead is not None and glead != hl:          # the lead: a fine ring
                    over.append(f'<circle cx="{S2[glead][0]:.1f}" cy="{S2[glead][1]:.1f}" r="{rr(glead) + 5:.1f}" fill="none" stroke="{ACC}" stroke-width="1.5"/>')
                over.append(dot(hl, rr(hl) * 1.45, ACC, 1.6))
                # legend
                lx = R_[2]
                if also:
                    t_ = "also in " + and_list([gr[0] for gr in also])
                    over.append(g.text(lx, R_[3] - 10, t_, 23, "end", T2, font=FT, style="italic"))
                    lx -= tw_(t_, 23) + 16
                    over.append(g.line((lx - 30, R_[3] - 18), (lx, R_[3] - 18), hexmix(CORE_TXT_L, "#ffffff", 0.3), 1, 1.6, ' stroke-dasharray="5 4"'))
                    lx -= 54
                over.append(g.text(lx, R_[3] - 10, "your group", 23, "end", ACC, font=FT, style="italic"))
                lx -= tw_("your group", 23) + 14
                over.append(f'<rect x="{lx - 28:.1f}" y="{R_[3] - 26:.1f}" width="28" height="16" rx="8" fill="{tint}" stroke="{hexmix(ACC, "#ffffff", 0.45)}" stroke-width="1.4"/>')
                lab_ks, lab_soft, lab_name, lab_sub = sorted(gmem - {hl}), sorted(gmem), None, None
            else:                                  # bridges: ties leaving your group and the groups they reach
                n_ = len(reached)
                head = f"{gname}: ties to {n_} other group{'s' if n_ != 1 else ''}"
                for k in gmem:
                    if k != hl: over.append(dot(k, rr(k) * 0.8, tint))
                for i, j in b_grp:
                    over.append(g.line(S2[i], S2[j], hexmix(ACC, PANEL, 0.15), 1, 1.9, ' stroke-dasharray="6 4"'))
                for i, j in b_own:
                    over.append(g.line(S2[i], S2[j], ACC, 1, 3.0))
                for j in {j for _, j in b_own + b_grp}:
                    big_ = j in rep_name
                    over.append(f'<circle cx="{S2[j][0]:.1f}" cy="{S2[j][1]:.1f}" r="{rr(j) + (3 if big_ else 0):.1f}" fill="#ffffff" '
                                f'stroke="{hexmix(ACC, T, 0.35)}" stroke-width="{2.0 if big_ else 1.3}"/>')
                over.append(dot(hl, rr(hl) * 1.45, ACC, 1.6))
                lx = R_[2]
                over.append(g.text(lx, R_[3] - 10, "your group's ties", 23, "end", T2, font=FT, style="italic"))
                lx -= tw_("your group's ties", 23) + 12
                over.append(g.line((lx - 32, R_[3] - 18), (lx, R_[3] - 18), hexmix(ACC, "#ffffff", 0.15), 1, 1.9, ' stroke-dasharray="6 4"'))
                lx -= 52
                over.append(g.text(lx, R_[3] - 10, "your ties", 23, "end", T2, font=FT, style="italic"))
                lx -= tw_("your ties", 23) + 12
                over.append(g.line((lx - 32, R_[3] - 18), (lx, R_[3] - 18), ACC, 1, 3.0))
                reach_all = sorted({j for _, j in b_own + b_grp}, key=lambda j: (j not in rep_name, -net.deg[j]))
                lab_ks, lab_soft, lab_name = reach_all, reach_all, None      # every ringed node named, its group alongside
                # the group's name once, on the node standing for it (6.5 pt type leaves no room to repeat it)
                lab_sub = lambda k: "" if k == hl or k not in rep_name or not groups_of(k) or home_group(k)[0] == net.NAME[k] else home_group(k)[0]
            body.append(g.text(R_[2], R_[1] + 36, head, 23, "end", T2, font=FT, style="italic"))
            body += under
            flat = []
            if ring: flat.append(f'<polygon points="{pts(S2[ring])}" fill="{g.core}" fill-opacity="0.07"/>')
            # print: solid colours (as the former opacities look on the panel) and no hairlines, so every line
            # stays a crisp vector instead of a dithered, broken one
            for i, j in net.E:
                cc = i in g.CORE_ALL and j in g.CORE_ALL
                st = frozenset((i, j)) in STRUCT_E
                flat.append(g.line(S2[i], S2[j], hexmix(g.core, PANEL, 0.4) if cc else (hexmix(STRUCT_COL, PANEL, 0.25) if st else "#a3b1bd"),
                                   1, 1.8 if cc else (1.6 if st else 1.2)))
            for k in range(len(net.P)):
                cc = k in g.CORE_ALL
                flat.append(f'<circle cx="{S2[k][0]:.1f}" cy="{S2[k][1]:.1f}" r="{max(3.2, R2[k] * 0.5):.1f}" '
                            f'fill="{hexmix(g.core, PANEL, 0.15) if cc else "#ffffff"}" stroke="{g.core if cc else "#6f7e8b"}" stroke-width="1.2"/>')
            body.append("".join(flat))
            body += over
            # the enlarged dots and rings (your node, the lead, the groups reached) stay free of names
            big_dots = [(hl, rr(hl) * 1.45 + 6)] + ([(glead, rr(glead) + 8)] if kind == "group" and glead is not None else []) + \
                       ([(j, rr(j) + 6) for j in {j for _, j in b_own + b_grp}] if kind != "group" else [])
            dot_rects = [(S2[k][0] - r_, S2[k][1] - r_, S2[k][0] + r_, S2[k][1] + r_) for k, r_ in big_dots]
            body += g.labels(vv, (R_[0], R_[1] + 50, R_[2], R_[3] - 40), [(R_[0], R_[1], R_[2], R_[1] + hdr_h)] + dot_rects, 24, 23,
                             hl_pill=False, bold_core=True, only=lab_ks, soft=lab_soft, name_of=lab_name, sub=lab_sub, sub_scale=0.85,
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
    tx(X0, y, SC("Connections"), 23 if FSC else 19, "start", T2, spacing=6 * SCSP, font=FS)
    col.append(g.line((X0, y + 14), (X1, y + 14), FR, 0.35 if not L else 1, 1.4))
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
    tx(X0, y, SC("Network metrics"), 23 if FSC else 19, "start", T2, spacing=6 * SCSP, font=FS)
    tx(X1, y, f"#  rank among all {_N} nodes", 23, "end", T2, font=FT, style="italic")
    col.append(g.line((X0, y + 14), (X1, y + 14), FR, 0.35 if not L else 1, 1.4))
    y += 62
    gap = 44; cw = (X1 - X0 - 2 * gap) / 3
    for n_, (key, lab, vals, hi, fmt, cap) in enumerate(METRICS):
        r_, c_ = divmod(n_, 3)
        cx, cy = X0 + c_ * (cw + gap), y + r_ * 160
        undefined = key == "clu" and G.degree(hl) < 2
        rk = rank(key, hl, hi); frac = 1 - (rk - 1) / (_N - 1)
        unranked = undefined or (key == "clu" and vals[hl] == 0)     # shared bottom value: a rank would flatter
        tx(cx, cy, SC(lab), 23 if FSC else 19, "start", T2, spacing=5 * SCSP, font=FS)
        tx(cx, cy + 46, "–" if undefined else fmt.format(vals[hl]), 40, "start", T, font=FD)
        if not unranked: tx(cx + cw, cy + 46, f"#{rk}", 24, "end", ACC, font=FT)
        col.append(g.line((cx, cy + 66), (cx + cw, cy + 66), hexmix(FR, "#ffffff", 0.6) if L else FR, 1 if L else 0.35, 2))
        if not unranked: col.append(g.line((cx, cy + 66), (cx + max(cw * frac, 3), cy + 66), ACC, 0.95, 3.2))
        for m_, ln in enumerate(wrap(cap(hl), 23, cw, EM_TXT * 0.85)[:2]):
            tx(cx, cy + 98 + m_ * 28, ln, 23, "start", TC, font=FT, style="italic")
    y_end = y + 160 + 124
    dy = max(0.0, (1720 - y_end) / 2 - 40)            # centre the block between frame top and signatures (slightly high)
    body.append(f'<g transform="translate(0 {dy:.1f})">' + "".join(col) + "</g>")
    # signature lines
    for xa, lab in ((X0, a.place_date), (X0 + 590, a.signed)):
        body.append(g.line((xa, 1800), (xa + 440, 1800), ACC, 0.9, 2.2))
        body.append(g.text(xa, 1842, SC(lab), 24 if FSC else 20, "start", T2, spacing=6 * SCSP, font=FS))
    return g.svg(W, H, f"LBI NetMed Christmas Awards — {full}")

def slug(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")

def to_pdf(svg_path, pdf_path, dpi):
    """Print PDF: artwork as a lossless image at dpi, all text as vector type (see print_pdf.py)."""
    from print_pdf import make_print_pdf
    make_print_pdf(svg_path, pdf_path, dpi)

if a.all:
    os.makedirs(a.out, exist_ok=True)
    skip = {n.strip() for n in a.skip.split(",") if n.strip()}
    only = {n.strip() for n in a.only.split(",") if n.strip()}
    todo = [n for n in net.NAME if (n in AWARDS if AWARDS else people.get(n, {}).get("person")) and n not in skip and (not only or n in only)]
    missing = [n for n in net.NAME if n not in people]
    if missing: print("not in people.json (skipped):", ", ".join(missing))
    with tempfile.TemporaryDirectory() as tmp:
        for i, n in enumerate(sorted(todo, key=str.lower), 1):
            svg = os.path.join(tmp, slug(n) + ".svg")
            open(svg, "w", encoding="utf-8").write(certificate(n))
            to_pdf(svg, os.path.join(a.out, f"GlowNetwork_certificate_{slug(AWARDS.get(n, {}).get('file', n))}.pdf"), a.dpi)
            print(f"[{i:2d}/{len(todo)}] {n}", flush=True)
    if not only:                                       # extended nodes: each in its own run (its own network)
        for n_ in GUESTS:
            if n_ in skip: continue
            argv_ = [x_ for x_ in sys.argv[1:]]
            subprocess.run([sys.executable, os.path.abspath(__file__)] + argv_ + ["--only", n_], check=True)
else:
    open(a.out, "w", encoding="utf-8").write(certificate(a.node))
    print("wrote", a.out)
