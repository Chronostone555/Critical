# v6 job7: combine the wins, add PIC_RESCUE (contamination, scratch), then re-tune thresholds per part (keep only gains)
import time, traceback, numpy as np
t0 = time.time()
try:
    ns = fast_ns(S17)
    ns['RANK'] = {'hazelnut_crack': ('line_el', 1.0)}
    ns['LOW2'] = {'hazelnut_cut': (0.5, 0.2, 'turn', 2.2, 0.1), 'metal_nut_scratch': (0.9, 0.5, 'turn', 1.6, 0.1)}
    ns['RULE']['hazelnut_cut'] = ns['RULE']['hazelnut_cut'][:5] + (2,)
    ns['RULE']['metal_nut_scratch'] = ns['RULE']['metal_nut_scratch'][:5] + (3,)
    b = {p: part_obj(ns, CAND9, p)[0] for p in PARTS}
    out = ['wins ' + ' '.join(f'{p}={v:.4f}' for p, v in b.items())]
    for lab, pr in (('bottle_contamination', (0.0574, 0.8, None, 0)), ('metal_nut_scratch', (0.0608, 0.8, None, 0))):
        p = so.CLASS_INFO[lab][0]
        ns['PIC_RESCUE'][lab] = pr
        v = part_obj(ns, CAND9, p)[0]
        if v > b[p] + 1e-9:
            out.append(f'PIC_RESCUE {lab} {v - b[p]:+.4f} keep'); b[p] = v
        else:
            ns['PIC_RESCUE'].pop(lab); out.append(f'PIC_RESCUE {lab} {v - b[p]:+.4f} drop')
    report('job7 ' + ' | '.join(out))
    R = ns['RULE']; before = {c: R[c][0] for c in CLASSES}
    for p in PARTS:
        v, f8, f0 = tune_thr_only(ns, CAND9, p, rounds=2)
        if v < b[p] - 1e-9:
            for c in CLS_OF[p]: R[c] = (before[c],) + tuple(R[c][1:])
        else:
            b[p] = v
        out.append(f'tune {p} {b[p]:.4f}')
        report('job7 progress ' + out[-1] + f' ({time.time()-t0:.0f}s)')
    changed = {c: (round(before[c], 6), round(R[c][0], 6)) for c in CLASSES if abs(R[c][0] - before[c]) > 1e-12}
    out.append(f'thr changed {changed}')
    # app-style numbers
    fn = ns['my_filter']; per = []
    for o in range(8):
        found = [so.check_detections(fn(img(i, o), [dict(d, box=list(d['box'])) for d in CAND9[o][i]]), '') for i in range(len(RECS0))]
        per.append(so.evaluate(RECO[o], found, CLASSES)[0])
    out.append(f'ALL o0 {per[0]:.4f} 8v {np.mean(per):.4f} | ' + ' '.join(f'{x:.3f}' for x in per))
    nsF = ns
    report('job7 DONE\n' + '\n'.join(out) + f'\n({time.time()-t0:.0f}s)')
except Exception:
    report('ERROR ' + traceback.format_exc()[-1500:])
