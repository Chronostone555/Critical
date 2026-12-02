# v8 job17: broken_small (job16): boxes kept on good bottles have a very high turn test (>19, a bright rim glint) and
# lower dark_in; the right boxes OWLv2 scores low sit in pictures where OWLv2 scores broken_small high elsewhere and are
# very dark inside (dark_in >~0.9). Try: max turn check, and PIC_RESCUE with a dark_in check.
import time, traceback, itertools, numpy as np
t0 = time.time()
try:
    ns = nsF
    base = part_obj(ns, CAND9, 'bottle')[0]; out = [f'bottle base {base:.4f}']
    report('job17 ' + out[0])
    C0 = list(ns['CHECK'].get('bottle_broken_small', []))
    best = (0.0, None)
    for mx in (12, 15, 18, 22):
        ns['CHECK']['bottle_broken_small'] = C0 + [('turn', None, mx)]
        g = part_obj(ns, CAND9, 'bottle')[0] - base
        out.append(f'turn<= {mx}: {g:+.4f}')
        if g > best[0] + 1e-9: best = (g, mx)
    if best[1]:
        ns['CHECK']['bottle_broken_small'] = C0 + [('turn', None, best[1])]; base += best[0]
    else:
        ns['CHECK']['bottle_broken_small'] = C0
        if not C0: ns['CHECK'].pop('bottle_broken_small')
    report('job17 progress ' + ' | '.join(out) + f' keep {best}')
    P0 = dict(ns['PIC_RESCUE']); bestp = (0.0, None)
    for T, f, dv in itertools.product((0.19, 0.22, 0.25, 0.28), (0.2, 0.3, 0.45, 0.6), (0.85, 0.9, 0.93)):
        ns['PIC_RESCUE'] = dict(P0); ns['PIC_RESCUE']['bottle_broken_small'] = (T, f, 'dark_in', dv)
        g = part_obj(ns, CAND9, 'bottle')[0] - base
        if g > bestp[0] + 1e-9: bestp = (g, (T, f, 'dark_in', dv))
    ns['PIC_RESCUE'] = dict(P0)
    if bestp[1]:
        ns['PIC_RESCUE']['bottle_broken_small'] = bestp[1]; base += bestp[0]
    out.append(f'PIC_RESCUE broken_small {bestp[0]:+.4f} {bestp[1]}')
    fn = ns['my_filter']; per = []
    for o in range(8):
        found = [so.check_detections(fn(img(i, o), [dict(d, box=list(d['box'])) for d in CAND9[o][i]]), '') for i in range(len(RECS0))]
        per.append(so.evaluate(RECO[o], found, CLASSES)[0])
    out.append(f'ALL o0 {per[0]:.4f} 8v {np.mean(per):.4f} | bottle {base:.4f}')
    report('job17 DONE\n' + '\n'.join(out) + f'\n({time.time()-t0:.0f}s)')
except Exception:
    report('ERROR ' + traceback.format_exc()[-1500:])
