# v6 job8: borrow grid round 2 on top of job7 (nsF): adds "no pixel check" and median colour, and bottle pairs
import time, traceback, itertools, numpy as np
t0 = time.time()
try:
    ns = nsF
    base = {p: part_obj(ns, CAND9, p)[0] for p in PARTS}
    out = ['base ' + ' '.join(f'{p}={v:.4f}' for p, v in base.items())]
    report('job8 ' + out[0])
    B0 = dict(ns['BORROW'])
    pairs = [('metal_nut_scratch', 'metal_nut_color'), ('metal_nut_bent', 'metal_nut_color'), ('metal_nut_color', 'metal_nut_scratch'),
             ('metal_nut_bent', 'metal_nut_scratch'), ('metal_nut_scratch', 'metal_nut_bent'),
             ('hazelnut_print', 'hazelnut_crack'), ('hazelnut_hole', 'hazelnut_crack'), ('hazelnut_cut', 'hazelnut_crack'),
             ('hazelnut_crack', 'hazelnut_hole'), ('hazelnut_crack', 'hazelnut_cut'),
             ('bottle_broken_large', 'bottle_broken_small'), ('bottle_broken_small', 'bottle_broken_large'),
             ('bottle_broken_small', 'bottle_contamination'), ('bottle_broken_large', 'bottle_contamination'),
             ('bottle_contamination', 'bottle_broken_small')]
    for a, b in pairs:
        p = so.CLASS_INFO[a][0]
        opts = [(None, 0)] + [('colour', v) for v in (25, 35, 50)] + ([('turn', v) for v in (3, 5, 8)] if p == 'bottle' else [])
        if (a, b) in B0:
            opts = opts[:1]
        best = (0.0, None)
        for (mn, mv), f, smin in itertools.product(opts, (0.2, 0.35, 0.5, 0.7, 1.0), (0.0, 0.02)):
            ns['BORROW'] = dict(B0)
            new = (f, mn, mv, smin)
            ns['BORROW'][(a, b)] = [B0[(a, b)], new] if (a, b) in B0 else new
            g = part_obj(ns, CAND9, p)[0] - base[p]
            if g > best[0] + 1e-9:
                best = (g, new)
        ns['BORROW'] = dict(B0)
        out.append(f'BORROW {a}->{b} {best[0]:+.4f} {best[1]}')
        report('job8 progress ' + out[-1] + f' ({time.time()-t0:.0f}s)')
    report('job8 DONE\n' + '\n'.join(out) + f'\n({time.time()-t0:.0f}s)')
except Exception:
    report('ERROR ' + traceback.format_exc()[-1500:])
