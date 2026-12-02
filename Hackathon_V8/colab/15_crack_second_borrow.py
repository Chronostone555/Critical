# v8 job15: crack misses are covered by hole/cut/print boxes with long thin dark lines (line_el high) but tiny scores.
# Add a 2nd borrow path to crack (factor up to 3x, since cut/print scores are ~0.01-0.04) and keep only gains.
import time, traceback, itertools, numpy as np
t0 = time.time()
try:
    ns = nsF
    base = part_obj(ns, CAND9, 'hazelnut')[0]; out = [f'hazelnut base {base:.4f}']
    report('job15 ' + out[0])
    for src in ('hazelnut_hole', 'hazelnut_cut', 'hazelnut_print'):
        B0 = dict(ns['BORROW']); best = (0.0, None)
        for (mn, mv), f, smin in itertools.product((('line_el', 3.0), ('line_el', 4.0), ('line_el', 5.0), ('line_el', 7.0), ('gap_elong', 2.5), ('dark_in', 0.05), ('dark_in', 0.1)),
                                                    (0.3, 0.6, 1.0, 1.5, 2.0, 3.0), (0.0, 0.03, 0.08)):
            new = (f, mn, mv, smin)
            ns['BORROW'] = dict(B0)
            ns['BORROW'][(src, 'hazelnut_crack')] = [B0[(src, 'hazelnut_crack')], new] if (src, 'hazelnut_crack') in B0 else new
            g = part_obj(ns, CAND9, 'hazelnut')[0] - base
            if g > best[0] + 1e-9: best = (g, new)
        if best[1]:
            ns['BORROW'][(src, 'hazelnut_crack')] = [B0[(src, 'hazelnut_crack')], best[1]] if (src, 'hazelnut_crack') in B0 else best[1]
            base += best[0]
        else:
            ns['BORROW'] = B0
        out.append(f'{src}->crack {best[0]:+.4f} {best[1]} (kept, base {base:.4f})' if best[1] else f'{src}->crack none')
        report('job15 progress ' + out[-1] + f' ({time.time()-t0:.0f}s)')
    report('job15 DONE\n' + '\n'.join(out) + f'\nBORROW now {ns["BORROW"]} ({time.time()-t0:.0f}s)')
except Exception:
    report('ERROR ' + traceback.format_exc()[-1500:])
