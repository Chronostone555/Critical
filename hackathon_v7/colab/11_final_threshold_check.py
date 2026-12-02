# v6 job11: re-tune thresholds on the final v7 rules (nsF); report changes only
import time, traceback, numpy as np
t0 = time.time()
try:
    ns = nsF; R = ns['RULE']; before = {c: R[c][0] for c in CLASSES}; out = []
    for p in PARTS:
        b = part_obj(ns, CAND9, p)[0]
        v = tune_thr_only(ns, CAND9, p, rounds=2)[0]
        if v < b + 1e-9:
            for c in CLS_OF[p]: R[c] = (before[c],) + tuple(R[c][1:])
        out.append(f'{p} {b:.4f} -> {max(v, b):.4f}')
    changed = {c: (before[c], round(R[c][0], 6)) for c in CLASSES if abs(R[c][0] - before[c]) > 1e-12}
    report('job11 DONE ' + ' | '.join(out) + f' changed {changed} ({time.time()-t0:.0f}s)')
except Exception:
    report('ERROR ' + traceback.format_exc()[-1500:])
