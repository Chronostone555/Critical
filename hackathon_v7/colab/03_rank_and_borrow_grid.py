# v6 job3: add RANK knob (sort a type's OWLv2 boxes by score x pixel-measure^alpha) + borrow grid on metal nut / hazelnut
import time, traceback, itertools, numpy as np
t0 = time.time()
try:
    OLD = '''    for lab in keep:
        ds = sorted(keep[lab], key=lambda d: d["score"], reverse=True)[:RULE[lab][5]]
        keep[lab] = [d for j, d in enumerate(ds) if j == 0 or (d["score"] >= SECOND.get(lab, 0.0) * ds[0]["score"]
                     and (lab not in EXTRA or measure(EXTRA[lab][0], image, d["box"], ctx) >= EXTRA[lab][1]))]'''
    NEW = '''    def rank(lab, d):
        if lab not in RANK:
            return d["score"]
        return d["score"] * max(measure(RANK[lab][0], image, d["box"], ctx), 1e-3) ** RANK[lab][1]
    for lab in keep:
        ds = sorted(keep[lab], key=lambda d: rank(lab, d), reverse=True)[:RULE[lab][5]]
        keep[lab] = [d for j, d in enumerate(ds) if j == 0 or (rank(lab, d) >= SECOND.get(lab, 0.0) * rank(lab, ds[0])
                     and (lab not in EXTRA or measure(EXTRA[lab][0], image, d["box"], ctx) >= EXTRA[lab][1]))]'''
    assert OLD in SCRIPT14
    S15 = SCRIPT14.replace(OLD, NEW).replace('EXTRA = {', 'RANK = {}  # type: (measure, alpha) - order its boxes by score x measure^alpha\nEXTRA = {', 1)
    ns = fast_ns(S15)
    base = {p: part_obj(ns, CAND9, p)[0] for p in PARTS}
    out = ['base ' + ' '.join(f'{p}={v:.4f}' for p, v in base.items())]
    # 1) RANK grid
    for lab, meas in [('metal_nut_scratch', 'turn'), ('metal_nut_scratch', 'colour'), ('metal_nut_scratch', 'dark_in'), ('metal_nut_scratch', 'line_el'),
                      ('metal_nut_bent', 'turn'), ('metal_nut_color', 'sat_frac'), ('bottle_broken_small', 'turn'), ('bottle_contamination', 'turn'),
                      ('hazelnut_crack', 'line_el'), ('hazelnut_crack', 'dark_in')]:
        p = so.CLASS_INFO[lab][0]
        row = []
        for a in (-1.0, -0.5, 0.25, 0.5, 1.0, 2.0):
            ns['RANK'] = {lab: (meas, a)}
            row.append(f'{a}:{part_obj(ns, CAND9, p)[0] - base[p]:+.4f}')
        ns['RANK'] = {}
        out.append(f'RANK {lab} {meas} ' + ' '.join(row))
        report('job3 progress ' + out[-1] + f' ({time.time()-t0:.0f}s)')
    # 2) borrow grid: OWLv2 box of type a read as type b when the pixel measure agrees
    B0 = dict(ns['BORROW'])
    for p in ('metal_nut', 'hazelnut'):
        labs = [c for c in CLS_OF[p] if c != 'metal_nut_flip']
        for a, b in itertools.permutations(labs, 2):
            if (a, b) in B0:
                continue
            best = (0.0, None)
            for meas in ('sat_frac', 'turn', 'line_el', 'gap_elong', 'dark_in', 'white_ink'):
                for at in ((0.005, 0.02, 0.06) if meas in ('sat_frac', 'dark_in', 'white_ink') else (2.0, 3.0, 5.0)):
                    for f in (0.3, 0.6, 1.0):
                        ns['BORROW'] = dict(B0); ns['BORROW'][(a, b)] = (f, meas, at, 0.0)
                        g = part_obj(ns, CAND9, p)[0] - base[p]
                        if g > best[0]:
                            best = (g, (f, meas, at))
            ns['BORROW'] = dict(B0)
            if best[1]:
                out.append(f'BORROW {a}->{b} {best[0]:+.4f} {best[1]}')
                report('job3 progress ' + out[-1] + f' ({time.time()-t0:.0f}s)')
    report('job3 DONE\n' + '\n'.join(out) + f'\n({time.time()-t0:.0f}s)')
except Exception:
    report('ERROR ' + traceback.format_exc()[-1500:])
