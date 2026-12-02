# v8 job18: job17's broken_small PIC_RESCUE best sat on the grid edge - widen it (keep only gains)
import time, traceback, itertools, numpy as np
t0 = time.time()
try:
    ns = nsF
    base = part_obj(ns, CAND9, 'bottle')[0]; cur = ns['PIC_RESCUE']['bottle_broken_small']; best = (0.0, cur)
    for T, f, dv in itertools.product((0.13, 0.16, 0.19, 0.21), (0.5, 0.6, 0.7, 0.8, 0.9), (0.7, 0.75, 0.8, 0.85, 0.88)):
        ns['PIC_RESCUE']['bottle_broken_small'] = (T, f, 'dark_in', dv)
        g = part_obj(ns, CAND9, 'bottle')[0] - base
        if g > best[0] + 1e-9: best = (g, (T, f, 'dark_in', dv))
    ns['PIC_RESCUE']['bottle_broken_small'] = best[1]
    fn = ns['my_filter']; per = []
    for o in range(8):
        found = [so.check_detections(fn(img(i, o), [dict(d, box=list(d['box'])) for d in CAND9[o][i]]), '') for i in range(len(RECS0))]
        per.append(so.evaluate(RECO[o], found, CLASSES)[0])
    report(f'job18 DONE {best[0]:+.4f} {best[1]} | ALL o0 {per[0]:.4f} 8v {np.mean(per):.4f} ({time.time()-t0:.0f}s)')
except Exception:
    report('ERROR ' + traceback.format_exc()[-1500:])
