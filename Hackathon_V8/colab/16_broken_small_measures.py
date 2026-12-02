# v8 job16: bottle broken_small - pixel measures of the right-but-dropped OWLv2 boxes vs the boxes kept on good bottles
import time, traceback, numpy as np
t0 = time.time()
try:
    fn = nsF['my_filter']; M = nsF['measure']; R = nsF['RULE']
    miss, fp = [], []
    names = ('turn', 'white_ink', 'colour', 'dark_in', 'line_el')
    for o in range(8):
        for i, r in enumerate(RECO[o]):
            if r['category'] != 'bottle': continue
            im = img(i, o); H, W = im.shape[:2]; c = CAND9[o][i]
            res = so.check_detections(fn(im, [dict(d, box=list(d['box'])) for d in c]), '')
            fh, ah = so.match(res, r['boxes'])
            def desc(d):
                x1, y1, x2, y2 = d['box']; ctx = {'part': 'bottle'}
                dist = (((x1+x2)/2/W-.5)**2 + ((y1+y2)/2/H-.5)**2) ** .5
                top = max([e['score'] for e in c if e['label'] == d['label']])
                return f"s{d['score']:.3f}(top{top:.2f}) sz{(x2-x1)*(y2-y1)/(W*H):.3f} d{dist:.2f} " + ' '.join(f"{n[:4]}{M(n, im, d['box'], ctx):.2f}" for n in names)
            for b, h in zip(r['boxes'], ah):
                if h or b['label'] != 'bottle_broken_small': continue
                good = [d for d in c if d['label'] == 'bottle_broken_small' and so.match([dict(d, box=list(d['box']))], [b])[1][0]]
                if good: miss.append(f"o{o} out={[d['label'].split('_')[-1] for d in res]} " + desc(max(good, key=lambda d: d['score'])))
            if not r['boxes']:
                for d in res:
                    if d['label'] == 'bottle_broken_small': fp.append(f'o{o} ' + desc(d))
    report('job16 MISS (right box dropped)\n' + '\n'.join(miss[:40]) + '\nFP on good bottles\n' + '\n'.join(fp[:20]) + f'\n({time.time()-t0:.0f}s)')
except Exception:
    report('ERROR ' + traceback.format_exc()[-1500:])
