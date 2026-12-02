# v8 job14: missed metal-nut color / hazelnut crack (train, tuning only): which OWLv2 boxes cover the answer, and their pixel measures
import time, traceback, numpy as np
t0 = time.time()
try:
    fn = nsF['my_filter']; M = nsF['measure']
    rows = []
    for o in (0, 1, 4):
        for i, r in enumerate(RECO[o]):
            if r['category'] not in ('metal_nut', 'hazelnut'): continue
            im = img(i, o); H, W = im.shape[:2]; c = CAND9[o][i]
            res = so.check_detections(fn(im, [dict(d, box=list(d['box'])) for d in c]), '')
            fh, ah = so.match(res, r['boxes'])
            for b, h in zip(r['boxes'], ah):
                if h or b['label'] not in ('metal_nut_color', 'hazelnut_crack'): continue
                hits = [d for d in c if so.match([dict(d, label=b['label'], box=list(d['box']))], [b])[1][0]]
                gx1, gy1, gx2, gy2 = b['box']
                line = f"o{o} {b['label'].split('_')[-1]} ans size {(gx2-gx1)*(gy2-gy1)/(W*H):.3f} out={[d['label'].split('_')[-1] for d in res]} tex={nsF['surface_texture'](im):.2f} |"
                for d in sorted(hits, key=lambda d: -d['score'])[:4]:
                    x1, y1, x2, y2 = d['box']; ctx = {'part': r['category']}
                    dist = (((x1+x2)/2/W-.5)**2 + ((y1+y2)/2/H-.5)**2) ** .5
                    ms = ' '.join(f"{n}={M(n, im, d['box'], ctx):.3f}" for n in ('sat_frac', 'colour', 'dark_in', 'turn', 'line_el', 'gap_elong'))
                    line += f" [{d['label'].split('_')[-1]} s{d['score']:.3f} sz{(x2-x1)*(y2-y1)/(W*H):.3f} dist{dist:.2f} {ms}]"
                rows.append(line)
    report('job14\n' + '\n'.join(rows) + f'\n({time.time()-t0:.0f}s)')
except Exception:
    report('ERROR ' + traceback.format_exc()[-1500:])
