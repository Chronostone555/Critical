# v6 job2: v14 baseline + error analysis on 8 views (why each miss / false box happens)
import time, traceback, collections, numpy as np
t0 = time.time()
try:
    SCRIPT14 = app.script_area.value
    ns14 = fast_ns(SCRIPT14)
    def counts(ns, cands, idx=None):
        fn = ns['my_filter']
        cnt = {o: collections.defaultdict(lambda: [0, 0, 0]) for o in range(8)}
        for o in range(8):
            for i in (idx if idx is not None else range(len(RECS0))):
                res = so.check_detections(fn(img(i, o), [dict(d, box=list(d['box'])) for d in cands[o][i]]), '')
                r = RECO[o][i]
                fh, ah = so.match(res, r['boxes'])
                for d, h in zip(res, fh):
                    cnt[o][d['label']][0 if h else 1] += 1
                for b, h in zip(r['boxes'], ah):
                    if not h:
                        cnt[o][b['label']][2] += 1
        return cnt
    F1 = lambda t: 2 * t[0] / (2 * t[0] + t[1] + t[2]) if (2 * t[0] + t[1] + t[2]) else 1.0
    def summary(cnt):
        pv = [np.mean([F1(cnt[o][c]) for c in CLASSES]) for o in range(8)]
        return pv[0], float(np.mean(pv))
    cnt = counts(ns14, CAND9)
    o0, m8 = summary(cnt)
    # error analysis
    fn14 = ns14['my_filter']
    why = collections.Counter(); fpwhy = collections.Counter()
    for o in range(8):
        for i, r in enumerate(RECO[o]):
            cands = CAND9[o][i]
            res = so.check_detections(fn14(img(i, o), [dict(d, box=list(d['box'])) for d in cands]), '')
            fh, ah = so.match(res, r['boxes'])
            for b, h in zip(r['boxes'], ah):
                if h: continue
                same = [d for d in cands if d['label'] == b['label']]
                any_same = any(so.match([dict(d, box=list(d['box']))], [b])[1][0] for d in same)
                other = any(so.match([dict(d, label=b['label'], box=list(d['box']))], [b])[1][0] for d in cands if d['label'] != b['label'])
                got = sorted(set(d['label'] for d in res))
                kind = 'same-label cand dropped' if any_same else ('only other-label cand' if other else 'no OWL cand')
                kind += ' | out=' + (('wrong type' if any(l != b['label'] for l in got) else 'right type bad box') if got else 'nothing')
                why[(b['label'], kind)] += 1
            gl = set(b['label'] for b in r['boxes'])
            for d, h in zip(res, fh):
                if h: continue
                k = 'good pic' if not gl else ('wrong type' if d['label'] not in gl else 'right type, box off')
                fpwhy[(d['label'], k)] += 1
    lines = [f'v14 o0 {o0:.4f} 8v {m8:.4f}']
    lines += ['pooled F1 8v: ' + ' '.join(f"{c.split('_',1)[1][:7]}={F1([sum(cnt[o][c][k] for o in range(8)) for k in range(3)]):.2f}" for c in CLASSES)]
    lines += ['MISS ' + f'{c} :: {k} :: {n}' for (c, k), n in sorted(why.items(), key=lambda x: -x[1])]
    lines += ['FP ' + f'{c} :: {k} :: {n}' for (c, k), n in sorted(fpwhy.items(), key=lambda x: -x[1])]
    report('job2 ' + '\n'.join(lines) + f'\n({time.time()-t0:.0f}s)')
except Exception:
    report('ERROR ' + traceback.format_exc()[-1500:])
