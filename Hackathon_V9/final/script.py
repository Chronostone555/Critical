import numpy as np
import cv2

# SIITec Hackathon 2569 round 1 · script.py (Hackathon V9 = rules v17, Claude)
# Every box comes from OWLv2. my_filter only decides which OWLv2 boxes to keep and which defect type a picture has;
# it never makes, moves or resizes a box. Answers and file names are not used here.
# All numbers below were tuned on the train pictures in 8 directions (4 turns x mirror): the test set is turned/mirrored.
#   1) score threshold per defect type + box size + where the box sits (distance from the picture centre: the same
#      after any turn or mirror)
#   2) OpenCV checks on a box: white ink (print), grey colour (scratch), dark gap (crack, hole), strong colour
#      (metal nut paint), surface texture (upside-down nut)
#   3) turn test (rotation self-check): a bottle looks the same turned by 45 deg, a metal nut turned by 90 deg.
#      Turn the picture about the part's own centre; for each pixel keep the smallest difference to the turned
#      copies. Normal areas match a copy, a defect does not. 'turn' = mean difference in the box / median difference
#      on the part. Used for: bent prong check, rescue of boxes just under the threshold, the 2nd/3rd scratch box,
#      and a broken_large box over the whole bottle.
#   4) rescue: a box a little under its threshold is kept when pixels back it up (turn test, or white broken glass)
#   5) borrow: OWLv2 sometimes boxes a defect with another type's prompt - paint colour in a "bent" box = color,
#      a "hole" box on a long ragged dark gap = crack, a "cut" box on a long thin dark line = crack
#      (same OWLv2 box, read as the other type)
#   6) a few boxes per picture (a 2nd box only if it scores close to the 1st), one defect type per picture
#   7) hazelnut: a small spot claimed by crack and hole = hole; a hole with cracks around it takes the bigger
#      OWLv2 hole box around the spot (also when that box holds thin dark crack lines)
#   8) grow: a broken_small box too small for the chip area takes a bigger OWLv2 box around it (turn test backs it)
#   9) v15: RANK (crack boxes ordered by line shape), LOW2 (2nd cut / 3rd scratch box a little under the threshold
#      when the turn test backs it), PIC_RESCUE (contamination: a weaker box counts when OWLv2 sees it strongly elsewhere)
#  10) V8: a "hole" box holding a long thin dark line can be a crack; broken_small: a weak box that is very dark inside
#      counts when OWLv2 sees "chipped" strongly somewhere in the same picture
#  11) V9: 5 more rotation-free pixel measures on an OWLv2 box (ideas from ChatGPT and Gemini): ring_de (Lab colour
#      difference box vs a ring around it), line90 (multi-angle thin-line black-hat), edge_frac (share of the box near the
#      part's outline), lap_ratio (Laplacian energy box / ring), cvx (gap between the part and its convex hull)

# defect type: (score threshold, min size, max size, min dist, max dist, boxes kept)
# size = box area / picture area · dist = box-centre distance from picture centre / picture width
RULE = {
    "bottle_broken_large": (0.12191, 0.08, 0.95, 0.0, 0.3, 1),
    "bottle_broken_small": (0.09573, 0.01, 0.3, 0.12, 0.42, 1),
    "bottle_contamination": (0.02295, 0.03, 0.5, 0.0, 0.35, 1),
    "hazelnut_crack": (0.030635, 0.01, 0.6, 0.0, 0.4, 1),
    "hazelnut_cut": (0.0484, 0.0, 0.1, 0.0, 0.4, 2),
    "hazelnut_hole": (0.16065, 0.002, 0.3, 0.0, 0.4, 1),
    "hazelnut_print": (0.00275, 0.015, 0.3, 0.0, 0.4, 1),
    "metal_nut_bent": (0.11195, 0.005, 0.08, 0.33, 0.5, 2),
    "metal_nut_color": (0.0223, 0.0, 0.3, 0.12, 0.47, 1),
    "metal_nut_flip": (0.0, 0.35, 1.01, 0.0, 0.1, 1),
    "metal_nut_scratch": (0.04052, 0.015, 0.35, 0.12, 0.47, 3),
}
SECOND = {"hazelnut_cut": 0.7, "metal_nut_bent": 0.85, "metal_nut_scratch": 0.5}  # defect type: a 2nd/3rd box is kept only if its score >= this x the 1st box's score
RESCUE = {"bottle_broken_large": (0.65, 'turn', 4), "bottle_broken_small": [(0.5, 'white_ink', 0.02), (0.85, 'turn', 7)], "metal_nut_bent": (0.8, 'turn', 5), "metal_nut_color": (0.5, 'turn', 2),
          "hazelnut_crack": [(0.5, 'line90', 30)], "hazelnut_cut": [(0.7, 'line90', 30)]}  # defect type: (factor, measure, at least) or a list of them - a box scoring between factor x threshold and the
#   threshold is still kept when the pixel measure backs it up (e.g. the turn test sees a real difference)
# OWLv2 sometimes boxes a defect with another type's prompt; the pixels then tell the type.
# (from type, to type): (score factor, measure or None, at least, min size) or a list of them - the same OWLv2 box, read as the other type
BORROW = {("metal_nut_bent", "metal_nut_color"): (0.15, 'sat_frac', 0.02, 0.0), ("hazelnut_hole", "hazelnut_crack"): [(0.17, 'gap_elong', 1.8, 0.03), (0.3, 'line_el', 4.0, 0.08)], ("hazelnut_cut", "hazelnut_crack"): (0.6, 'line_el', 3.2, 0.03),
          ("bottle_broken_small", "bottle_contamination"): (0.7, 'colour', 50, 0.0),
          ("bottle_broken_small", "bottle_broken_large"): (0.35, None, 0, 0.0)}
#   v15: a "chipped" bottle box over a strongly coloured inside = contamination; a strong "chipped" box may be broken_large
RANK = {"hazelnut_crack": ('line_el', 1.0)}  # type: (measure, alpha) - order its OWLv2 boxes by score x measure^alpha
#   crack: of two crack boxes, prefer the one holding the longer, thinner dark line
LOW2 = {"hazelnut_cut": (0.5, 0.2, 'turn', 2.2, 0.1), "metal_nut_scratch": (0.9, 0.5, 'turn', 1.6, 0.1)}
#   type: (score factor x threshold, factor x 1st box score, measure, at least, max overlap) - once a type has a kept box,
#   a 2nd/3rd OWLv2 box may score a little under the threshold if the turn test backs it up and it does not overlap
PIC_RESCUE = {"bottle_contamination": (0.0574, 0.8, None, 0), "bottle_broken_small": (0.19, 0.6, 'dark_in', 0.85)}
#   type: (best raw score of the type anywhere in the picture, score factor x threshold, measure, at least) - when OWLv2
#   sees the type strongly somewhere in the picture, a weaker box in the right place and size is kept
# a 2nd/3rd box of a type must also pass this pixel check: type: (measure, at least)
EXTRA = {"metal_nut_scratch": ('turn', 1.6)}
CHECK = {  # pixel checks on an OWLv2 box: [(measure, at least, at most), ...]
    "hazelnut_print": [('white_ink', 0.02, None)],
    "metal_nut_scratch": [('colour', None, 30), ('lap_ratio', None, 1.2)],
    "hazelnut_hole": [('dark_in', 0.02, None), ('ring_de', 8, None)],
    "hazelnut_crack": [('dark_in', 0.005, None), ('line90', 20, None)],
    "metal_nut_color": [('sat_frac', 0.002, None)],
    "metal_nut_bent": [('turn', 2.5, None), ('edge_frac', 0.2, None)],
    "bottle_contamination": [('ring_de', 3, None)],
    "bottle_broken_small": [('line90', 40, None)],
}
#   V9: scratch box no busier (Laplacian) than its ring; bent box must touch the outline; crack/broken_small need a thin dark
#   line; hole/contamination must differ in colour from the ring around them
# big centred boxes: type: (min size, max dist, measure, at least, at most)
#   bottle contamination over the whole inside: its colour must stand out (a clean bottle's inside is grey)
#   bottle broken_large over the whole bottle: the turn test must see a real difference
BIG_CHECK = {"bottle_contamination": (0.15, 0.08, 'colour', 43, None), "bottle_broken_large": (0.4, 0.12, 'turn', 3, None)}
TURN = {"bottle": (45, 90, 135, 180, 225, 270, 315), "metal_nut": (90, 180, 270)}  # turn test angles
FLIP_TEXTURE = 2.3  # metal nut surface texture below this = nut lies upside down
ONE_TYPE = {'metal_nut', 'bottle', 'hazelnut'}  # parts where a picture keeps only its strongest defect type
HOLE_TIE = 0.035  # crack and hole on the same small spot (box overlap >= 0.5, size < this) = hole
GROW = {"bottle_broken_small": (0.5, 2.0, 0.35, 'turn', 6)}  # type: (score factor, min growth, max size, measure, at least):
# a kept box too small for the damage: take a bigger OWLv2 box of the same part that holds it (>= 80% inside),
# scores >= factor x its score and passes the pixel check; type and confidence stay
HOLE_GROW2 = (0.35, 'line_el', 3)  # hole: also grow when the bigger hole box holds crack lines (score >= 0.35 x best)
HOLE_GROW = (0.65, 3.0, 0.2)  # hole with cracks around it: switch to a bigger OWLv2 hole box that holds the spot
# (score >= 0.65 x best, size >= 3 x best and <= 20% of the picture)


def object_mask(image):
    """The part itself: Otsu threshold, biggest blob, and its convex outline (so holes and gaps count as inside)."""
    g = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), (0, 0), 3)
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if m.mean() > 127:
        m = 255 - m  # bottle: dark part on a white background
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return m > 0, m > 0
    blob = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    cs, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = np.zeros_like(blob)
    cv2.drawContours(hull, [cv2.convexHull(max(cs, key=cv2.contourArea))], -1, 1, -1)
    return blob > 0, hull > 0


def turn_map(image, angles):
    """Rotation self-check: for each pixel, the smallest colour difference between the picture and copies of it
    turned about the part's centre. Returns (difference map, part outline, median difference on the part)."""
    h, w = image.shape[:2]
    blob, hull = object_mask(image)
    m = cv2.moments(hull.astype(np.uint8))
    c = (m['m10'] / max(m['m00'], 1), m['m01'] / max(m['m00'], 1))
    f = cv2.GaussianBlur(image.astype(np.float32), (0, 0), 2)
    best = None
    for a in angles:
        M = cv2.getRotationMatrix2D(c, a, 1.0)
        r = cv2.warpAffine(f, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        d = np.abs(f - r).sum(-1)
        best = d if best is None else np.minimum(best, d)
    med = float(np.median(best[hull])) + 1e-6 if hull.any() else 1.0
    return best, hull, med


def measure(name, image, box, ctx):
    """white_ink: share of bright colourless pixels · colour: median saturation of the lit pixels
    sat_frac: share of the box, inside the part's outline, with strongly coloured pixels (paint, ink)
    dark_in: share of the box, inside the part's outline, that is much darker than the part (a gap or a hole)
    turn: mean turn-test difference in the box (on the part) / median difference over the part
    gap_elong / gap_solid: shape of the biggest dark gap in the box - long (crack) or round (hole); area / hull area
    line_el: thin dark lines (black-hat, 15 px) on the part: how long and narrow the biggest one is
    ring_de: Lab colour distance between the box and a ring around it (on the part) · lap_ratio: Laplacian energy box / ring
    line90: 98th percentile of a thin-line black-hat taken over 12 line angles · edge_frac: share of the box near the outline
    cvx: share of the box in the gap between the part and its convex hull (bent prongs, chips)"""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return {"white_ink": 0.0, "colour": 99.0, "dark_in": 0.0, "sat_frac": 0.0, "turn": 0.0,
                "gap_elong": 0.0, "gap_solid": 1.0, "line_el": 0.0}.get(name, 0.0)
    if name == "line_el":
        if "bh" not in ctx:
            g = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
            blob, _ = object_mask(image)
            closed = cv2.morphologyEx(blob.astype(np.uint8), cv2.MORPH_CLOSE,
                                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))) > 0
            ctx["bh"] = (bh, closed)
        bh, closed = ctx["bh"]
        line = (bh[y1:y2, x1:x2] > 20) & closed[y1:y2, x1:x2]
        n, lab, st, _ = cv2.connectedComponentsWithStats(line.astype(np.uint8))
        if n < 2 or st[1:, cv2.CC_STAT_AREA].max() < 10:
            return 0.0
        ys, xs = np.nonzero(lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])))
        ev = np.linalg.eigvalsh(np.cov(np.stack([xs, ys]).astype(np.float64)))
        return float(np.sqrt(ev[-1] / max(ev[0], 1e-6)))
    if name in ("gap_elong", "gap_solid"):
        if "mask" not in ctx:
            blob, hull = object_mask(image)
            allv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[..., 2].astype(np.float32)
            ctx["mask"], ctx["ref_v"] = hull, (float(np.median(allv[blob])) if blob.any() else 128.0)
        vv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)[..., 2].astype(np.float32)
        dark = ((vv < 0.45 * ctx["ref_v"]) & ctx["mask"][y1:y2, x1:x2]).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(dark)
        if n < 2 or st[1:, cv2.CC_STAT_AREA].max() < 6:
            return 0.0 if name == "gap_elong" else 1.0
        comp = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
        if name == "gap_elong":
            ys, xs = np.nonzero(comp)
            ev = np.linalg.eigvalsh(np.cov(np.stack([xs, ys]).astype(np.float64)))
            return float(np.sqrt(ev[-1] / max(ev[0], 1e-6)))
        cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea)
        return float(cv2.contourArea(c) / max(cv2.contourArea(cv2.convexHull(c)), 1e-6))
    if name == "turn":
        if "turn" not in ctx:
            ctx["turn"] = turn_map(image, TURN.get(ctx.get("part"), (90, 180, 270)))
        a, hull, med = ctx["turn"]
        inside_ = hull[y1:y2, x1:x2]
        return float(a[y1:y2, x1:x2][inside_].mean() / med) if inside_.any() else 0.0
    if name in ("ring_de", "lap_ratio"):
        pad = max(4, int(0.25 * max(x2 - x1, y2 - y1)))
        X1, Y1, X2, Y2 = max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)
        if "obj" not in ctx:
            ctx["obj"] = object_mask(image)[1]
        ring = ctx["obj"][Y1:Y2, X1:X2].copy()
        ring[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1] = False
        inner = ctx["obj"][y1:y2, x1:x2]
        if ring.sum() < 20 or inner.sum() < 10:
            return 0.0
        if name == "ring_de":
            if "lab" not in ctx:
                ctx["lab"] = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
            L = ctx["lab"]
            return float(np.linalg.norm(np.median(L[y1:y2, x1:x2][inner], 0) - np.median(L[Y1:Y2, X1:X2][ring], 0)))
        if "lap" not in ctx:
            ctx["lap"] = np.abs(cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32), cv2.CV_32F, ksize=3))
        A = ctx["lap"]
        return float(A[y1:y2, x1:x2][inner].mean() / (A[Y1:Y2, X1:X2][ring].mean() + 1e-6))
    if name == "line90":
        if "lr" not in ctx:
            g = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            rs = []
            for ang in range(0, 180, 15):
                k = np.zeros((15, 15), np.uint8)
                t = np.deg2rad(ang)
                dx, dy = int(round(7 * np.cos(t))), int(round(7 * np.sin(t)))
                cv2.line(k, (7 - dx, 7 - dy), (7 + dx, 7 + dy), 1, 1)
                rs.append(cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, k))
            ctx["lr"] = np.max(rs, 0)
        return float(np.percentile(ctx["lr"][y1:y2, x1:x2], 98))
    if name == "edge_frac":
        if "ed" not in ctx:
            blob, _ = object_mask(image)
            cs, _ = cv2.findContours(blob.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            m = np.ones(blob.shape, np.uint8)
            cv2.drawContours(m, cs, -1, 0, 1)
            ctx["ed"] = cv2.distanceTransform(m, cv2.DIST_L2, 3) < 0.02 * max(h, w)
        return float(ctx["ed"][y1:y2, x1:x2].mean())
    if name == "cvx":
        if "cv" not in ctx:
            blob, hull = object_mask(image)
            ctx["cv"] = cv2.dilate((hull & ~blob).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        return float(ctx["cv"][y1:y2, x1:x2].mean())
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    s, v = hsv[..., 1], hsv[..., 2]
    if name == "white_ink":
        return float(((v > 190) & (s < 60)).mean())
    if name == "colour":
        lit = v > 60
        return float(np.median(s[lit])) if lit.any() else 99.0
    if "mask" not in ctx:
        blob, hull = object_mask(image)
        allv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[..., 2].astype(np.float32)
        ctx["mask"], ctx["ref_v"] = hull, (float(np.median(allv[blob])) if blob.any() else 128.0)
    inside_ = ctx["mask"][y1:y2, x1:x2]
    if name == "sat_frac":
        return float(((s > 80) & (v > 50) & inside_).sum() / max(1, inside_.sum()))
    dark = (v.astype(np.float32) < 0.45 * ctx["ref_v"]) & inside_
    return float(dark.sum() / max(1, inside_.sum()))


def surface_texture(image):
    """Fine grain of the part's surface: mean |picture - blurred picture| on the part.
    A metal nut's machined top face is grainy; its underside (flipped nut) is smooth."""
    g = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.erode(m, np.ones((15, 15), np.uint8)) > 0
    if not m.any():
        return 99.0
    f = g.astype(np.float32)
    return float(np.abs(f - cv2.GaussianBlur(f, (0, 0), 2))[m].mean())


def iou(a, b):
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def inside(small, big):
    """share of the small box that lies inside the big box"""
    ix = min(small[2], big[2]) - max(small[0], big[0])
    iy = min(small[3], big[3]) - max(small[1], big[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    return ix * iy / max(1e-9, (small[2] - small[0]) * (small[3] - small[1]))


def part_of(label):
    return "metal_nut" if label.startswith("metal_nut") else label.split("_")[0]


def my_filter(image, detections):
    h, w = image.shape[:2]
    keep, ctx, hole_all = {}, {}, []
    if detections:
        ctx["part"] = part_of(detections[0]["label"])
    extra = []
    for d in detections:
        for (a, b), paths in BORROW.items():
            if d["label"] != a:
                continue
            x1, y1, x2, y2 = d["box"]
            size = (x2 - x1) * (y2 - y1) / (w * h)
            fs = [f for f, name, at_least, smin in (paths if isinstance(paths, list) else [paths])
                  if size >= smin and (name is None or measure(name, image, d["box"], ctx) >= at_least)]
            if fs:
                extra.append(dict(d, label=b, score=d["score"] * max(fs)))
    detections = list(detections) + extra
    top_raw, low2 = {}, {}
    for d in detections:
        top_raw[d["label"]] = max(top_raw.get(d["label"], 0.0), d["score"])
    for d in detections:
        thr, lo, hi, rmin, rmax, k = RULE[d["label"]]
        x1, y1, x2, y2 = d["box"]
        size = (x2 - x1) * (y2 - y1) / (w * h)
        dx, dy = (x1 + x2) / 2 / w - 0.5, (y1 + y2) / 2 / h - 0.5
        dist = (dx * dx + dy * dy) ** 0.5
        if d["label"] == "hazelnut_hole" and lo <= size <= hi and rmin <= dist <= rmax:
            hole_all.append((d, size))
        if not (lo <= size <= hi) or not (rmin <= dist <= rmax):
            continue
        low = False
        if d["score"] < thr:
            lows = RESCUE.get(d["label"], [])
            pr = PIC_RESCUE.get(d["label"])
            if not (any(d["score"] >= f * thr and measure(name, image, d["box"], ctx) >= at_least
                        for f, name, at_least in (lows if isinstance(lows, list) else [lows]))
                    or (pr and top_raw[d["label"]] >= pr[0] and d["score"] >= pr[1] * thr
                        and (pr[2] is None or measure(pr[2], image, d["box"], ctx) >= pr[3]))):
                if d["label"] not in LOW2 or d["score"] < LOW2[d["label"]][0] * thr:
                    continue
                low = True
        ok = True
        for name, at_least, at_most in CHECK.get(d["label"], []):
            m = measure(name, image, d["box"], ctx)
            if (at_least is not None and m < at_least) or (at_most is not None and m > at_most):
                ok = False
                break
        big = BIG_CHECK.get(d["label"])
        if ok and big and size >= big[0] and dist <= big[1]:
            m = measure(big[2], image, d["box"], ctx)
            if (big[3] is not None and m < big[3]) or (big[4] is not None and m > big[4]):
                ok = False
        if ok:
            (low2 if low else keep).setdefault(d["label"], []).append(d)

    # metal nut: OWLv2 cannot tell which side is up, so read the surface texture
    if any(part_of(d["label"]) == "metal_nut" for d in detections):
        if surface_texture(image) < FLIP_TEXTURE:
            keep = {"metal_nut_flip": keep.get("metal_nut_flip", [])}
        else:
            keep.pop("metal_nut_flip", None)

    def rank(lab, d):
        if lab not in RANK:
            return d["score"]
        return d["score"] * max(measure(RANK[lab][0], image, d["box"], ctx), 1e-3) ** RANK[lab][1]
    for lab in keep:
        ds = sorted(keep[lab], key=lambda d: rank(lab, d), reverse=True)[:RULE[lab][5]]
        keep[lab] = [d for j, d in enumerate(ds) if j == 0 or (rank(lab, d) >= SECOND.get(lab, 0.0) * rank(lab, ds[0])
                     and (lab not in EXTRA or measure(EXTRA[lab][0], image, d["box"], ctx) >= EXTRA[lab][1]))]
    keep = {lab: ds for lab, ds in keep.items() if ds}
    for lab, ds in low2.items():
        if lab not in keep:
            continue
        f_, ratio, mname, mv, most_iou = LOW2[lab]
        for d in sorted(ds, key=lambda d: d["score"], reverse=True):
            if len(keep[lab]) >= RULE[lab][5]:
                break
            if d["score"] >= ratio * keep[lab][0]["score"] and all(iou(d["box"], k["box"]) < most_iou for k in keep[lab]) \
                    and (mname is None or measure(mname, image, d["box"], ctx) >= mv):
                keep[lab].append(d)
    for lab, (r_, g_, most_, mname, mv) in GROW.items():
        if lab in keep:
            top_ = keep[lab][0]
            tx1, ty1, tx2, ty2 = top_["box"]
            ts = (tx2 - tx1) * (ty2 - ty1) / (w * h)
            best_ = None
            for d in detections:
                x1, y1, x2, y2 = d["box"]
                s_ = (x2 - x1) * (y2 - y1) / (w * h)
                if d["score"] >= r_ * top_["score"] and g_ * ts <= s_ <= most_ and inside(top_["box"], d["box"]) >= 0.8 \
                        and (mname is None or measure(mname, image, d["box"], ctx) >= mv):
                    if best_ is None or d["score"] > best_["score"]:
                        best_ = d
            if best_ is not None:
                keep[lab][0] = dict(best_, label=lab, score=top_["score"])

    # hazelnut: a hole with cracks running out of it is marked with a bigger box.
    # If OWLv2 also gives a bigger hole box around the dark spot, use that box (with the spot's confidence).
    hole_spot = None  # the dark spot itself (the hole box before it grew)
    if "hazelnut_hole" in keep:
        top = keep["hazelnut_hole"][0]
        hole_spot = top["box"]
        tx1, ty1, tx2, ty2 = top["box"]
        t_size = (tx2 - tx1) * (ty2 - ty1) / (w * h)
        r, grow, most = HOLE_GROW
        best = None
        for d, size in hole_all:
            if not (grow * t_size <= size <= most and inside(top["box"], d["box"]) >= 0.8):
                continue
            if d["score"] >= r * top["score"] or (HOLE_GROW2 and d["score"] >= HOLE_GROW2[0] * top["score"]
                                                  and measure(HOLE_GROW2[1], image, d["box"], ctx) >= HOLE_GROW2[2]):
                if best is None or d["score"] > best["score"]:
                    best = d
        if best is not None:
            keep["hazelnut_hole"][0] = dict(best, score=top["score"])

    # hazelnut: a small round spot that both "crack" and "hole" claim is a hole
    if "hazelnut_crack" in keep and "hazelnut_hole" in keep:
        c, hb = keep["hazelnut_crack"][0]["box"], hole_spot or keep["hazelnut_hole"][0]["box"]
        hx1, hy1, hx2, hy2 = hb
        if iou(c, hb) >= 0.5 and (hx2 - hx1) * (hy2 - hy1) / (w * h) < HOLE_TIE:
            keep.pop("hazelnut_crack")

    if len(keep) > 1 and part_of(next(iter(keep))) in ONE_TYPE:
        # one defect type per picture: the type whose best box clears its own threshold by the most
        best = max(keep, key=lambda lab: keep[lab][0]["score"] / max(RULE[lab][0], 1e-6))
        keep = {best: keep[best]}

    return [d for ds in keep.values() for d in ds]


def my_draw(image, found, answers):
    img = image.copy()
    t = max(2, img.shape[0] // 300)
    for a in answers:
        x1, y1, x2, y2 = map(int, a["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), t + 2)
        cv2.rectangle(img, (x1, y1), (x2, y2), (40, 200, 120), t)
    for d in found:
        x1, y1, x2, y2 = map(int, d["box"])
        color = (255, 140, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, t + 1)
        text = d["label"].split("_")[-1] + f' {d["score"]:.2f}'
        cv2.putText(img, text, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    t / 3, color, max(1, t // 2), cv2.LINE_AA)
    return img
