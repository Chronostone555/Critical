# v8 job13: fix the frequent errors found by job12
#   bent boxes too small (fp/answer size ~0.22) -> GROW bent to a bigger OWLv2 box that holds it
#   scratch boxes too small -> GROW scratch
#   color missed, covered only by a "bent" box or the whole-nut "a metal nut" box -> BORROW flip->color / bent->color (2nd path)
import time, traceback, itertools, numpy as np
t0 = time.time()
try:
    ns = nsF
    base = {p: part_obj(ns, CAND9, p)[0] for p in PARTS}
    out = ['base ' + ' '.join(f'{p}={v:.4f}' for p, v in base.items())]
    report('job13 ' + out[0])
    G0 = dict(ns['GROW'])
    for lab in ('metal_nut_bent', 'metal_nut_scratch', 'metal_nut_color'):
        best = (0.0, None)
        for r_, g_, most, (mn, mv) in itertools.product((0.2, 0.35, 0.5, 0.7, 0.9), (1.5, 2.5, 4.0), (0.05, 0.08, 0.12, 0.2, 0.35),
                                                         ((None, 0), ('turn', 2.0), ('turn', 3.0), ('turn', 5.0))):
            ns['GROW'] = dict(G0); ns['GROW'][lab] = (r_, g_, most, mn, mv)
            g = part_obj(ns, CAND9, 'metal_nut')[0] - base['metal_nut']
            if g > best[0] + 1e-9: best = (g, (r_, g_, most, mn, mv))
        ns['GROW'] = dict(G0)
        out.append(f'GROW {lab} {best[0]:+.4f} {best[1]}')
        report('job13 progress ' + out[-1] + f' ({time.time()-t0:.0f}s)')
    B0 = dict(ns['BORROW']); R = ns['RULE']; c0 = R['metal_nut_color']
    for hi in (0.3, 0.6, 1.01):
        R['metal_nut_color'] = c0[:2] + (hi,) + c0[3:]
        for src in ('metal_nut_flip', 'metal_nut_bent'):
            best = (-9.0, None)
            for (mn, mv), f in itertools.product((('sat_frac', 0.002), ('sat_frac', 0.005), ('sat_frac', 0.01), ('colour', 25), ('colour', 35), ('colour', 50), ('turn', 2.0), ('turn', 3.0)), (0.1, 0.2, 0.35, 0.5, 0.8)):
                ns['BORROW'] = dict(B0)
                new = (f, mn, mv, 0.0)
                ns['BORROW'][(src, 'metal_nut_color')] = [B0[(src, 'metal_nut_color')], new] if (src, 'metal_nut_color') in B0 else new
                g = part_obj(ns, CAND9, 'metal_nut')[0] - base['metal_nut']
                if g > best[0] + 1e-9: best = (g, new)
            ns['BORROW'] = dict(B0)
            out.append(f'color hi {hi} BORROW {src}->color {best[0]:+.4f} {best[1]}')
            report('job13 progress ' + out[-1] + f' ({time.time()-t0:.0f}s)')
    R['metal_nut_color'] = c0
    report('job13 DONE\n' + '\n'.join(out) + f'\n({time.time()-t0:.0f}s)')
except Exception:
    report('ERROR ' + traceback.format_exc()[-1500:])
