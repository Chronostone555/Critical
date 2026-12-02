# v6 job10: add the bottle borrows from job8 one by one on nsF (keep a step only if the bottle score rises)
import time, traceback, numpy as np
t0 = time.time()
try:
    ns = nsF
    b = part_obj(ns, CAND9, 'bottle')[0]; out = [f'bottle base {b:.4f}']
    for key, val in ((('bottle_broken_small', 'bottle_contamination'), (0.7, 'colour', 50, 0.0)),
                     (('bottle_broken_small', 'bottle_broken_large'), (0.35, None, 0, 0.0)),
                     (('bottle_broken_large', 'bottle_contamination'), (0.7, 'colour', 50, 0.0)),
                     (('bottle_contamination', 'bottle_broken_small'), None)):
        if val is None: continue
        ns['BORROW'][key] = val
        v = part_obj(ns, CAND9, 'bottle')[0]
        if v > b + 1e-9:
            out.append(f'{key} {val} {v-b:+.4f} keep'); b = v
        else:
            ns['BORROW'].pop(key); out.append(f'{key} {val} {v-b:+.4f} drop')
        report('job10 progress ' + out[-1] + f' ({time.time()-t0:.0f}s)')
    fn = ns['my_filter']; per = []
    for o in range(8):
        found = [so.check_detections(fn(img(i, o), [dict(d, box=list(d['box'])) for d in CAND9[o][i]]), '') for i in range(len(RECS0))]
        per.append(so.evaluate(RECO[o], found, CLASSES)[0])
    out.append(f'ALL o0 {per[0]:.4f} 8v {np.mean(per):.4f} BORROW {ns["BORROW"]}')
    report('job10 DONE\n' + '\n'.join(out) + f'\n({time.time()-t0:.0f}s)')
except Exception:
    report('ERROR ' + traceback.format_exc()[-1500:])
