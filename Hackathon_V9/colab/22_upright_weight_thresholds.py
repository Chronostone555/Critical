# v9 job22: how high can the upright (app) score go with V8 rules if thresholds are tuned for the upright pictures only?
# (w0 = weight of the upright view in the objective). Shows the trade-off against the 8-view score.
import time, traceback, copy, numpy as np
t0 = time.time()
try:
    out = []
    for w0 in (0.5, 0.7, 0.85, 1.0):
        ns = fast_ns(SCRIPT_V8); R = ns['RULE']
        for p in PARTS:
            for rnd in range(3):
                for c in CLS_OF[p]:
                    if c == 'metal_nut_flip': continue
                    base = R[c][0]; best = (-1, base)
                    for m in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.35, 1.5, 1.8):
                        R[c] = (base * m,) + tuple(R[c][1:])
                        v = part_obj(ns, CAND9, p, w0)[0]
                        if v > best[0] + 1e-9 or (abs(v - best[0]) < 1e-9 and abs(m - 1) < abs(best[1] / base - 1)): best = (v, base * m)
                    R[c] = (best[1],) + tuple(R[c][1:])
        fn = ns['my_filter']; per = []
        for o in range(8):
            found = [so.check_detections(fn(img(i, o), [dict(d, box=list(d['box'])) for d in CAND9[o][i]]), '') for i in range(len(RECS0))]
            per.append(so.evaluate(RECO[o], found, CLASSES)[0])
        out.append(f'w0 {w0}: o0 {per[0]:.4f} 8v {np.mean(per):.4f} thr ' + str({c.split("_", 1)[1][:9]: round(R[c][0], 4) for c in CLASSES}))
        globals()[f'ns22_{int(w0*100)}'] = ns
        report('job22 progress ' + out[-1] + f' ({time.time()-t0:.0f}s)')
    report('job22 DONE\n' + '\n'.join(out))
except Exception:
    report('ERROR ' + traceback.format_exc()[-1500:])
