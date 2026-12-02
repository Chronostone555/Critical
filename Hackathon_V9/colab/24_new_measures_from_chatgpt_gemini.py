# v9 job24: ideas from ChatGPT + Gemini (2 Dec): new rotation-invariant pixel measures on an OWLv2 box
#   ring_de   (ChatGPT 1): Lab colour difference between the box and a ring around it on the part (dark stains)
#   line90    (ChatGPT 2): 90th percentile of a multi-angle thin-line black-hat (scratches)
#   edge_frac (ChatGPT 3): share of the box near the part's outline (rim chips)
#   lap_ratio (Gemini 1):  Laplacian energy inside the box / in the ring around it (localized defects)
#   cvx       (Gemini 2):  share of the box in the gap between the part and its convex hull (bent prongs, chips)
# Then: as an extra CHECK (at least / at most), as a RESCUE path, and as a BORROW to color. Keep a change only if the
# part score (0.5 x 8 views + 0.5 x upright) rises by >= 0.001.
import time, traceback, itertools, json, numpy as np
t0 = time.time()
try:
    NEW = json.loads('"    if name in (\\"ring_de\\", \\"lap_ratio\\"):\\n        pad = max(4, int(0.25 * max(x2 - x1, y2 - y1)))\\n        X1, Y1, X2, Y2 = max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)\\n        if \\"obj\\" not in ctx:\\n            ctx[\\"obj\\"] = object_mask(image)[1]\\n        ring = ctx[\\"obj\\"][Y1:Y2, X1:X2].copy()\\n        ring[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1] = False\\n        inner = ctx[\\"obj\\"][y1:y2, x1:x2]\\n        if ring.sum() < 20 or inner.sum() < 10:\\n            return 0.0\\n        if name == \\"ring_de\\":\\n            if \\"lab\\" not in ctx:\\n                ctx[\\"lab\\"] = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)\\n            L = ctx[\\"lab\\"]\\n            return float(np.linalg.norm(np.median(L[y1:y2, x1:x2][inner], 0) - np.median(L[Y1:Y2, X1:X2][ring], 0)))\\n        if \\"lap\\" not in ctx:\\n            ctx[\\"lap\\"] = np.abs(cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32), cv2.CV_32F, ksize=3))\\n        A = ctx[\\"lap\\"]\\n        return float(A[y1:y2, x1:x2][inner].mean() / (A[Y1:Y2, X1:X2][ring].mean() + 1e-6))\\n    if name == \\"line90\\":\\n        if \\"lr\\" not in ctx:\\n            g = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)\\n            rs = []\\n            for ang in range(0, 180, 15):\\n                k = np.zeros((15, 15), np.uint8)\\n                t = np.deg2rad(ang)\\n                dx, dy = int(round(7 * np.cos(t))), int(round(7 * np.sin(t)))\\n                cv2.line(k, (7 - dx, 7 - dy), (7 + dx, 7 + dy), 1, 1)\\n                rs.append(cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, k))\\n            ctx[\\"lr\\"] = np.max(rs, 0)\\n        return float(np.percentile(ctx[\\"lr\\"][y1:y2, x1:x2], 98))\\n    if name == \\"edge_frac\\":\\n        if \\"ed\\" not in ctx:\\n            blob, _ = object_mask(image)\\n            cs, _ = cv2.findContours(blob.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)\\n            m = np.ones(blob.shape, np.uint8)\\n            cv2.drawContours(m, cs, -1, 0, 1)\\n            ctx[\\"ed\\"] = cv2.distanceTransform(m, cv2.DIST_L2, 3) < 0.02 * max(h, w)\\n        return float(ctx[\\"ed\\"][y1:y2, x1:x2].mean())\\n    if name == \\"cvx\\":\\n        if \\"cv\\" not in ctx:\\n            blob, hull = object_mask(image)\\n            ctx[\\"cv\\"] = cv2.dilate((hull & ~blob).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0\\n        return float(ctx[\\"cv\\"][y1:y2, x1:x2].mean())\\n"')
    S = SCRIPT_V8
    A = '    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)\n'
    assert S.count(A) == 1
    S = S.replace(A, NEW + A)
    B = '"gap_elong": 0.0, "gap_solid": 1.0, "line_el": 0.0}[name]'
    assert S.count(B) == 1
    S = S.replace(B, '"gap_elong": 0.0, "gap_solid": 1.0, "line_el": 0.0}.get(name, 0.0)')
    SCRIPT_M = S
    ns = fast_ns(SCRIPT_M)
    base = {p: part_obj(ns, CAND9, p)[0] for p in PARTS}
    out = ['base ' + ' '.join(f'{p}={v:.4f}' for p, v in base.items())]
    report('job24 ' + out[0] + f' ({time.time()-t0:.0f}s)')
    GRID = {'ring_de': (3, 5, 8, 12, 18), 'line90': (10, 15, 20, 30, 40), 'edge_frac': (0.02, 0.05, 0.1, 0.2, 0.3),
            'lap_ratio': (0.8, 1.0, 1.2, 1.5, 2.0), 'cvx': (0.01, 0.03, 0.06, 0.1, 0.2)}
    TARGET = {'metal_nut_color': ('ring_de', 'lap_ratio', 'cvx'), 'metal_nut_scratch': ('line90', 'lap_ratio', 'ring_de'),
              'metal_nut_bent': ('cvx', 'edge_frac', 'lap_ratio'), 'bottle_broken_small': ('edge_frac', 'lap_ratio', 'cvx', 'ring_de'),
              'hazelnut_crack': ('line90', 'lap_ratio'), 'bottle_contamination': ('ring_de', 'lap_ratio'), 'bottle_broken_large': ('cvx', 'lap_ratio')}
    def try_set(p, apply, undo, label):
        g = part_obj(ns, CAND9, p)[0] - base[p]
        if g >= 0.001:
            base[p] += g; out.append(f'KEEP {label} {g:+.4f}'); report('job24 progress ' + out[-1] + f' ({time.time()-t0:.0f}s)'); return True
        undo(); return False
    for lab, ms in TARGET.items():
        p = so.CLASS_INFO[lab][0]
        # 1) extra CHECK
        best = (0.0, None)
        C0 = list(ns['CHECK'].get(lab, []))
        for mn in ms:
            for v in GRID[mn]:
                for kind in ('min', 'max'):
                    ns['CHECK'][lab] = C0 + [(mn, v, None) if kind == 'min' else (mn, None, v)]
                    g = part_obj(ns, CAND9, p)[0] - base[p]
                    if g > best[0] + 1e-9: best = (g, ns['CHECK'][lab][-1])
        if best[0] >= 0.001:
            ns['CHECK'][lab] = C0 + [best[1]]; base[p] += best[0]; out.append(f'KEEP CHECK {lab} {best[1]} {best[0]:+.4f}')
        else:
            if C0: ns['CHECK'][lab] = C0
            else: ns['CHECK'].pop(lab, None)
            out.append(f'no CHECK {lab} (best {best[0]:+.4f} {best[1]})')
        report('job24 progress ' + out[-1] + f' ({time.time()-t0:.0f}s)')
        # 2) RESCUE path
        best = (0.0, None); R0 = ns['RESCUE'].get(lab)
        r0 = [] if R0 is None else (R0 if isinstance(R0, list) else [R0])
        for mn in ms:
            for v in GRID[mn]:
                for f in (0.5, 0.7, 0.85):
                    ns['RESCUE'][lab] = r0 + [(f, mn, v)]
                    g = part_obj(ns, CAND9, p)[0] - base[p]
                    if g > best[0] + 1e-9: best = (g, (f, mn, v))
        if best[0] >= 0.001:
            ns['RESCUE'][lab] = r0 + [best[1]]; base[p] += best[0]; out.append(f'KEEP RESCUE {lab} {best[1]} {best[0]:+.4f}')
        else:
            if R0 is None: ns['RESCUE'].pop(lab, None)
            else: ns['RESCUE'][lab] = R0
            out.append(f'no RESCUE {lab} (best {best[0]:+.4f} {best[1]})')
        report('job24 progress ' + out[-1] + f' ({time.time()-t0:.0f}s)')
    # 3) BORROW to color from bent / flip / scratch with ring_de or lap_ratio; color size/dist limits opened for borrowed boxes only via a new type? (kept simple)
    B0 = dict(ns['BORROW']); best = (0.0, None)
    for src in ('metal_nut_bent', 'metal_nut_scratch'):
        for mn in ('ring_de', 'lap_ratio'):
            for v in GRID[mn]:
                for f in (0.2, 0.4, 0.7, 1.0):
                    ns['BORROW'] = dict(B0); new = (f, mn, v, 0.0)
                    ns['BORROW'][(src, 'metal_nut_color')] = [B0[(src, 'metal_nut_color')], new] if (src, 'metal_nut_color') in B0 else new
                    g = part_obj(ns, CAND9, 'metal_nut')[0] - base['metal_nut']
                    if g > best[0] + 1e-9: best = (g, (src, new))
    ns['BORROW'] = dict(B0)
    if best[0] >= 0.001:
        src, new = best[1]; ns['BORROW'][(src, 'metal_nut_color')] = [B0[(src, 'metal_nut_color')], new] if (src, 'metal_nut_color') in B0 else new
        base['metal_nut'] += best[0]; out.append(f'KEEP BORROW {src}->color {new} {best[0]:+.4f}')
    else:
        out.append(f'no BORROW ->color (best {best[0]:+.4f} {best[1]})')
    fn = ns['my_filter']; per = []
    for o in range(8):
        found = [so.check_detections(fn(img(i, o), [dict(d, box=list(d['box'])) for d in CAND9[o][i]]), '') for i in range(len(RECS0))]
        per.append(so.evaluate(RECO[o], found, CLASSES)[0])
    ns24 = ns
    report('job24 DONE\n' + '\n'.join(out) + f'\nALL o0 {per[0]:.4f} 8v {np.mean(per):.4f} ({time.time()-t0:.0f}s)')
except Exception:
    report('ERROR ' + traceback.format_exc()[-1500:])
