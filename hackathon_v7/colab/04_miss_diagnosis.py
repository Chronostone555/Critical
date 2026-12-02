# v6 job4: why scratch / bent / broken_small boxes miss when OWLv2 has a matching box of the right type
import time, traceback, collections, numpy as np
t0 = time.time()
try:
    fn14 = ns14['my_filter']
    def bsz(b, W, H): return (b[2]-b[0])*(b[3]-b[1])/(W*H)
    rows = collections.defaultdict(list)
    for o in range(8):
        for i, r in enumerate(RECO[o]):
            if r['category'] not in ('metal_nut', 'bottle'): continue
            im = img(i, o); H, W = im.shape[:2]
            cands = CAND9[o][i]
            res = so.check_detections(fn14(im, [dict(d, box=list(d['box'])) for d in cands]), '')
            fh, ah = so.match(res, r['boxes'])
            for b, h in zip(r['boxes'], ah):
                if h or b['label'] not in ('metal_nut_scratch', 'metal_nut_bent', 'bottle_broken_small'): continue
                good = [d for d in cands if d['label'] == b['label'] and so.match([dict(d, box=list(d['box']))], [b])[1][0]]
                if not good: continue
                g = max(good, key=lambda d: d['score'])
                same = sorted([d for d in cands if d['label'] == b['label']], key=lambda d: -d['score'])
                rk = [id(d) for d in same].index(id(g))
                top = same[0]
                outb = [d for d in res if d['label'] == b['label']]
                dx, dy = (g['box'][0]+g['box'][2])/2/W-.5, (g['box'][1]+g['box'][3])/2/H-.5
                rows[b['label']].append(f"o{o} rank{rk} s{g['score']:.3f}/top{top['score']:.3f} thr{ns14['RULE'][b['label']][0]:.3f} gsz{bsz(g['box'],W,H):.3f} dist{(dx*dx+dy*dy)**.5:.2f} gtsz{bsz(b['box'],W,H):.3f} nout{len(outb)} ngt{len(r['boxes'])}")
    out = []
    for k, v in rows.items():
        out.append(f'== {k} ({len(v)})'); out += v[:40]
    report('job4\n' + '\n'.join(out) + f'\n({time.time()-t0:.0f}s)')
except Exception:
    report('ERROR ' + traceback.format_exc()[-1500:])
