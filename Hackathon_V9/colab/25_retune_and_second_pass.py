# v9 job25: on top of job24 (ns24): re-tune thresholds, then a 2nd pass of the new-measure CHECK / RESCUE grid with all
# 5 measures for every type (keep a change only if the part score rises by >= 0.001)
import time, traceback, numpy as np
t0 = time.time()
try:
    ns = ns24; R = ns['RULE']; out = []
    base = {p: part_obj(ns, CAND9, p)[0] for p in PARTS}
    before = {c: R[c][0] for c in CLASSES}
    for p in PARTS:
        v = tune_thr_only(ns, CAND9, p, rounds=2)[0]
        if v < base[p] + 0.001:
            for c in CLS_OF[p]: R[c] = (before[c],) + tuple(R[c][1:])
        else:
            base[p] = v
    out.append('thr ' + str({c: (round(before[c], 5), round(R[c][0], 5)) for c in CLASSES if abs(R[c][0] - before[c]) > 1e-12}))
    report('job25 progress ' + out[-1] + ' base ' + str({p: round(v, 4) for p, v in base.items()}) + f' ({time.time()-t0:.0f}s)')
    GRID = {'ring_de': (3, 5, 8, 12, 18), 'line90': (10, 15, 20, 30, 40), 'edge_frac': (0.02, 0.05, 0.1, 0.2, 0.3),
            'lap_ratio': (0.8, 1.0, 1.2, 1.5, 2.0), 'cvx': (0.01, 0.03, 0.06, 0.1, 0.2)}
    for lab in CLASSES:
        if lab == 'metal_nut_flip': continue
        p = so.CLASS_INFO[lab][0]
        for stage in ('check', 'rescue'):
            best = (0.0, None)
            C0 = list(ns['CHECK'].get(lab, [])); R0 = ns['RESCUE'].get(lab); r0 = [] if R0 is None else (R0 if isinstance(R0, list) else [R0])
            for mn, vals in GRID.items():
                for v in vals:
                    opts = [(mn, v, None), (mn, None, v)] if stage == 'check' else [(f, mn, v) for f in (0.5, 0.7, 0.85)]
                    for opt in opts:
                        if stage == 'check': ns['CHECK'][lab] = C0 + [opt]
                        else: ns['RESCUE'][lab] = r0 + [opt]
                        g = part_obj(ns, CAND9, p)[0] - base[p]
                        if g > best[0] + 1e-9: best = (g, opt)
            if best[0] >= 0.001:
                if stage == 'check': ns['CHECK'][lab] = C0 + [best[1]]
                else: ns['RESCUE'][lab] = r0 + [best[1]]
                base[p] += best[0]; out.append(f'KEEP {stage} {lab} {best[1]} {best[0]:+.4f}')
            else:
                if stage == 'check':
                    if C0: ns['CHECK'][lab] = C0
                    else: ns['CHECK'].pop(lab, None)
                else:
                    if R0 is None: ns['RESCUE'].pop(lab, None)
                    else: ns['RESCUE'][lab] = R0
                out.append(f'no {stage} {lab} ({best[0]:+.4f} {best[1]})')
            report('job25 progress ' + out[-1] + f' ({time.time()-t0:.0f}s)')
    fn = ns['my_filter']; per = []
    for o in range(8):
        found = [so.check_detections(fn(img(i, o), [dict(d, box=list(d['box'])) for d in CAND9[o][i]]), '') for i in range(len(RECS0))]
        per.append(so.evaluate(RECO[o], found, CLASSES)[0])
    ns25 = ns
    report('job25 DONE\n' + '\n'.join(out) + f'\nALL o0 {per[0]:.4f} 8v {np.mean(per):.4f}\nCHECK {ns["CHECK"]}\nRESCUE {ns["RESCUE"]} ({time.time()-t0:.0f}s)')
except Exception:
    report('ERROR ' + traceback.format_exc()[-1500:])
