# v8 job12: how the frequent errors look (train only, for tuning): box-off false boxes vs the answer box,
# and misses where only another type's OWLv2 box covers the defect
import time, traceback, collections, numpy as np
t0 = time.time()
try:
    fn = nsF['my_filter']
    def sz(b, W, H): return (b[2]-b[0])*(b[3]-b[1])/(W*H)
    def ins(a, b):
        ix = min(a[2], b[2]) - max(a[0], b[0]); iy = min(a[3], b[3]) - max(a[1], b[1])
        return 0.0 if ix <= 0 or iy <= 0 else ix*iy/max(1e-9, (a[2]-a[0])*(a[3]-a[1]))
    def iou(a, b):
        ix = min(a[2], b[2]) - max(a[0], b[0]); iy = min(a[3], b[3]) - max(a[1], b[1])
        if ix <= 0 or iy <= 0: return 0.0
        i = ix*iy; return i/((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i)
    rel = collections.defaultdict(collections.Counter); szr = collections.defaultdict(list)
    other = collections.defaultdict(collections.Counter); goodpic = collections.defaultdict(list)
    for o in range(8):
        for i, r in enumerate(RECO[o]):
            im = img(i, o); H, W = im.shape[:2]; c = CAND9[o][i]
            res = so.check_detections(fn(im, [dict(d, box=list(d['box'])) for d in c]), '')
            fh, ah = so.match(res, r['boxes'])
            for d, h in zip(res, fh):
                if h: continue
                gts = [b for b in r['boxes'] if b['label'] == d['label']]
                if not gts:
                    if not r['boxes']:
                        goodpic[d['label']].append(round(d['score'], 3))
                    continue
                g = max(gts, key=lambda b: iou(d['box'], b['box']))
                ov = iou(d['box'], g['box']); a = ins(g['box'], d['box']); bb = ins(d['box'], g['box'])
                k = 'too big (holds answer)' if a > 0.8 and ov < 0.5 else 'too small (inside answer)' if bb > 0.8 else 'apart' if ov == 0 else 'shifted'
                rel[d['label']][k] += 1; szr[d['label']].append(round(sz(d['box'], W, H) / sz(g['box'], W, H), 2))
            for b, h in zip(r['boxes'], ah):
                if h: continue
                if any(so.match([dict(d, box=list(d['box']))], [b])[1][0] for d in c if d['label'] == b['label']): continue
                hit = [d for d in c if d['label'] != b['label'] and so.match([dict(d, label=b['label'], box=list(d['box']))], [b])[1][0]]
                if hit:
                    d = max(hit, key=lambda d: d['score'])
                    other[b['label']][f"{d['label'].split('_')[-1]} s~{round(d['score'], 2)} out={','.join(sorted(set(x['label'].split('_')[-1] for x in res))) or '-'}"] += 1
    out = []
    for k in rel: out.append(f'BOXOFF {k}: {dict(rel[k])} size ratio fp/answer median {np.median(szr[k]):.2f} q25 {np.percentile(szr[k],25):.2f} q75 {np.percentile(szr[k],75):.2f}')
    for k in goodpic: out.append(f'GOODPIC FP {k}: n={len(goodpic[k])} scores {sorted(goodpic[k])[:20]}')
    for k in other: out.append(f'OTHERLABEL MISS {k}: ' + '; '.join(f'{a}x{n}' for a, n in other[k].most_common(12)))
    report('job12\n' + '\n'.join(out) + f'\n({time.time()-t0:.0f}s)')
except Exception:
    report('ERROR ' + traceback.format_exc()[-1500:])
