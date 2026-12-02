# v6 job6: apply job3/job5 wins, then test TYPE_W (per-type weight in the one-type choice) and CALIB (metal nut:
# scale thresholds by how strongly OWLv2 sees the whole nut, "a metal nut" score - lower in turned pictures)
import time, traceback, itertools, numpy as np
t0 = time.time()
try:
    S = S16
    E_OLD = '''        best = max(keep, key=lambda lab: keep[lab][0]["score"] / max(RULE[lab][0], 1e-6))'''
    E_NEW = '''        best = max(keep, key=lambda lab: keep[lab][0]["score"] / max(RULE[lab][0], 1e-6) * TYPE_W.get(lab, 1.0))'''
    F_OLD = '''        thr, lo, hi, rmin, rmax, k = RULE[d["label"]]
'''
    F_NEW = '''        thr, lo, hi, rmin, rmax, k = RULE[d["label"]]
        thr *= calib
'''
    G_OLD = '''        top_raw[d["label"]] = max(top_raw.get(d["label"], 0.0), d["score"])
'''
    G_NEW = '''        top_raw[d["label"]] = max(top_raw.get(d["label"], 0.0), d["score"])
    calib, cb = 1.0, CALIB.get(ctx.get("part"))
    if cb and top_raw.get(cb[0]):
        calib = min(max((top_raw[cb[0]] / cb[1]) ** cb[2], 0.5), 2.0)
'''
    for o_, n_ in ((E_OLD, E_NEW), (F_OLD, F_NEW), (G_OLD, G_NEW)):
        assert S.count(o_) == 1, o_[:60]
        S = S.replace(o_, n_)
    S = S.replace('EXTRA = {', 'TYPE_W = {}  # type: weight in the one-type-per-picture choice\nCALIB = {}  # part: (label of a whole-part prompt, its usual best score, power) - thresholds follow that score\nEXTRA = {', 1)
    S17 = S
    ns = fast_ns(S17)
    base0 = {p: part_obj(ns, CAND9, p)[0] for p in PARTS}
    ns['RANK'] = {'hazelnut_crack': ('line_el', 1.0)}
    ns['LOW2'] = {'hazelnut_cut': (0.5, 0.2, 'turn', 2.2, 0.1), 'metal_nut_scratch': (0.9, 0.5, 'turn', 1.6, 0.1)}
    base = {p: part_obj(ns, CAND9, p)[0] for p in PARTS}
    out = ['base0 ' + ' '.join(f'{p}={v:.4f}' for p, v in base0.items()), 'with wins ' + ' '.join(f'{p}={v:.4f}' for p, v in base.items())]
    report('job6 ' + ' | '.join(out))
    # usual best "a metal nut" score in upright pictures
    fl = [max([d['score'] for d in CAND9[0][i] if d['label'] == 'metal_nut_flip'] or [0]) for i in IDX['metal_nut']]
    fl8 = [max([d['score'] for d in CAND9[o][i] if d['label'] == 'metal_nut_flip'] or [0]) for o in range(8) for i in IDX['metal_nut']]
    med = float(np.median(fl8))
    out.append(f'flip score median o0 {np.median(fl):.3f} 8v {med:.3f} per-view ' + ' '.join(f"{np.median([max([d['score'] for d in CAND9[o][i] if d['label']=='metal_nut_flip'] or [0]) for i in IDX['metal_nut']]):.3f}" for o in range(8)))
    report('job6 progress ' + out[-1])
    for beta in (0.25, 0.5, 1.0, 1.5):
        ns['CALIB'] = {'metal_nut': ('metal_nut_flip', med, beta)}
        out.append(f'CALIB beta {beta} {part_obj(ns, CAND9, "metal_nut")[0] - base["metal_nut"]:+.4f}')
    ns['CALIB'] = {}
    report('job6 progress ' + out[-1])
    for lab in CLASSES:
        if lab == 'metal_nut_flip': continue
        p = so.CLASS_INFO[lab][0]; row = []
        for w in (0.6, 0.8, 1.25, 1.6):
            ns['TYPE_W'] = {lab: w}
            row.append(f'{w}:{part_obj(ns, CAND9, p)[0] - base[p]:+.4f}')
        ns['TYPE_W'] = {}
        out.append(f'TYPE_W {lab} ' + ' '.join(row))
        report('job6 progress ' + out[-1] + f' ({time.time()-t0:.0f}s)')
    report('job6 DONE\n' + '\n'.join(out) + f'\n({time.time()-t0:.0f}s)')
except Exception:
    report('ERROR ' + traceback.format_exc()[-1500:])
