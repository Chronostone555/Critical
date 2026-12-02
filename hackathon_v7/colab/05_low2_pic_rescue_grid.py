# v6 job5: two new knobs on v14 (+RANK) and a grid search
#   LOW2: extra boxes of a type that already has a kept box may score below the threshold (2nd/3rd scratch etc.)
#   PIC_RESCUE: when OWLv2 scores the type high somewhere in the picture (any box), a weaker box in the right place counts
import time, traceback, itertools, numpy as np
t0 = time.time()
try:
    S = S15
    A_OLD = '''        if d["score"] < thr:
            lows = RESCUE.get(d["label"], [])
            if not any(d["score"] >= f * thr and measure(name, image, d["box"], ctx) >= at_least
                       for f, name, at_least in (lows if isinstance(lows, list) else [lows])):
                continue'''
    A_NEW = '''        low = False
        if d["score"] < thr:
            lows = RESCUE.get(d["label"], [])
            pr = PIC_RESCUE.get(d["label"])
            if not (any(d["score"] >= f * thr and measure(name, image, d["box"], ctx) >= at_least
                        for f, name, at_least in (lows if isinstance(lows, list) else [lows]))
                    or (pr and top_raw[d["label"]] >= pr[0] and d["score"] >= pr[1] * thr
                        and (pr[2] is None or measure(pr[2], image, d["box"], ctx) >= pr[3]))):
                if d["label"] not in LOW2 or d["score"] < LOW2[d["label"]][0] * thr:
                    continue
                low = True'''
    B_OLD = '''        if ok:
            keep.setdefault(d["label"], []).append(d)'''
    B_NEW = '''        if ok:
            (low2 if low else keep).setdefault(d["label"], []).append(d)'''
    C_OLD = '''    detections = list(detections) + extra
'''
    C_NEW = '''    detections = list(detections) + extra
    top_raw, low2 = {}, {}
    for d in detections:
        top_raw[d["label"]] = max(top_raw.get(d["label"], 0.0), d["score"])
'''
    D_OLD = '''    keep = {lab: ds for lab, ds in keep.items() if ds}
'''
    D_NEW = '''    keep = {lab: ds for lab, ds in keep.items() if ds}
    for lab, ds in low2.items():
        if lab not in keep:
            continue
        f_, ratio, mname, mv, most_iou = LOW2[lab]
        for d in sorted(ds, key=lambda d: d["score"], reverse=True):
            if len(keep[lab]) >= RULE[lab][5]:
                break
            if d["score"] >= ratio * keep[lab][0]["score"] and all(iou(d["box"], k["box"]) < most_iou for k in keep[lab]) \\
                    and (mname is None or measure(mname, image, d["box"], ctx) >= mv):
                keep[lab].append(d)
'''
    for o_, n_ in ((A_OLD, A_NEW), (B_OLD, B_NEW), (C_OLD, C_NEW), (D_OLD, D_NEW)):
        assert S.count(o_) == 1, o_[:60]
        S = S.replace(o_, n_)
    S = S.replace('EXTRA = {', 'LOW2 = {}  # type: (score factor x threshold, factor x 1st box score, measure, at least, max overlap)\nPIC_RESCUE = {}  # type: (best raw score of the type in the picture, score factor x threshold, measure, at least)\nEXTRA = {', 1)
    S16 = S
    ns = fast_ns(S16)
    base = {p: part_obj(ns, CAND9, p)[0] for p in PARTS}
    out = ['base ' + ' '.join(f'{p}={v:.4f}' for p, v in base.items())]
    report('job5 ' + out[0])
    best_low = {}
    for lab in ('metal_nut_scratch', 'metal_nut_bent', 'hazelnut_cut', 'metal_nut_color', 'hazelnut_crack'):
        p = so.CLASS_INFO[lab][0]; R = ns['RULE']; k0 = R[lab]
        best = (0.0, None)
        for kk in sorted({k0[5], 2, 3}):
            R[lab] = k0[:5] + (kk,)
            for f_, ratio, (mn, mv), mi in itertools.product((0.5, 0.65, 0.8, 0.9), (0.2, 0.35, 0.5), (('turn', 1.2), ('turn', 1.6), ('turn', 2.2), (None, 0)), (0.1, 0.3)):
                ns['LOW2'] = {lab: (f_, ratio, mn, mv, mi)}
                g = part_obj(ns, CAND9, p)[0] - base[p]
                if g > best[0] + 1e-9:
                    best = (g, (kk, f_, ratio, mn, mv, mi))
        R[lab] = k0; ns['LOW2'] = {}
        best_low[lab] = best
        out.append(f'LOW2 {lab} {best[0]:+.4f} {best[1]}')
        report('job5 progress ' + out[-1] + f' ({time.time()-t0:.0f}s)')
    for lab in CLASSES:
        if lab == 'metal_nut_flip':
            continue
        p = so.CLASS_INFO[lab][0]; thr = ns['RULE'][lab][0]
        best = (0.0, None)
        for T, f_, (mn, mv) in itertools.product((1.5, 2.0, 2.5, 3.0), (0.3, 0.45, 0.6, 0.8), ((None, 0), ('turn', 2.0), ('turn', 4.0))):
            ns['PIC_RESCUE'] = {lab: (T * thr, f_, mn, mv)}
            g = part_obj(ns, CAND9, p)[0] - base[p]
            if g > best[0] + 1e-9:
                best = (g, (round(T * thr, 4), f_, mn, mv))
        ns['PIC_RESCUE'] = {}
        out.append(f'PIC_RESCUE {lab} {best[0]:+.4f} {best[1]}')
        report('job5 progress ' + out[-1] + f' ({time.time()-t0:.0f}s)')
    report('job5 DONE\n' + '\n'.join(out) + f'\n({time.time()-t0:.0f}s)')
except Exception:
    report('ERROR ' + traceback.format_exc()[-1500:])
