# v8 job19: PIC_RESCUE with pixel checks (dark_in / turn / line_el) for the other types; keep a gain only if it holds
import time, traceback, itertools, numpy as np
t0 = time.time()
try:
    ns = nsF; out = []
    base = {p: part_obj(ns, CAND9, p)[0] for p in PARTS}
    opts = {'metal_nut_color': [('dark_in', v) for v in (0.2, 0.3, 0.4)] + [('turn', v) for v in (2, 3)],
            'metal_nut_scratch': [('turn', v) for v in (1.6, 2.2, 3)] + [('dark_in', v) for v in (0.1, 0.3)],
            'metal_nut_bent': [('turn', v) for v in (3, 5, 8)],
            'hazelnut_crack': [('line_el', v) for v in (3, 4, 6)] + [('dark_in', v) for v in (0.05, 0.1)],
            'hazelnut_cut': [('line_el', v) for v in (3, 4, 6)] + [('turn', v) for v in (2, 3)],
            'hazelnut_hole': [('dark_in', v) for v in (0.05, 0.1, 0.2)],
            'bottle_broken_large': [('turn', v) for v in (3, 5, 8)] + [('dark_in', v) for v in (0.85, 0.9)]}
    for lab, ms in opts.items():
        p = so.CLASS_INFO[lab][0]; thr = ns['RULE'][lab][0]; best = (0.0, None)
        for T, f, (mn, mv) in itertools.product((1.5, 2.5, 4.0, 6.0), (0.3, 0.5, 0.7, 0.85), ms):
            ns['PIC_RESCUE'][lab] = (T * thr, f, mn, mv)
            g = part_obj(ns, CAND9, p)[0] - base[p]
            if g > best[0] + 1e-9: best = (g, (round(T * thr, 5), f, mn, mv))
        if best[1]:
            ns['PIC_RESCUE'][lab] = best[1]; base[p] += best[0]
        else:
            ns['PIC_RESCUE'].pop(lab)
        out.append(f'{lab} {best[0]:+.4f} {best[1]}')
        report('job19 progress ' + out[-1] + f' ({time.time()-t0:.0f}s)')
    fn = ns['my_filter']; per = []
    for o in range(8):
        found = [so.check_detections(fn(img(i, o), [dict(d, box=list(d['box'])) for d in CAND9[o][i]]), '') for i in range(len(RECS0))]
        per.append(so.evaluate(RECO[o], found, CLASSES)[0])
    report('job19 DONE\n' + '\n'.join(out) + f'\nALL o0 {per[0]:.4f} 8v {np.mean(per):.4f}\nPIC_RESCUE {ns["PIC_RESCUE"]} ({time.time()-t0:.0f}s)')
except Exception:
    report('ERROR ' + traceback.format_exc()[-1500:])
