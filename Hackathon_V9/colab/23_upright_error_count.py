# v9 job23: upright (app) view only: tp/fp/fn per type for V8, and how many fixes 0.94 would need
import traceback, numpy as np
try:
    ns = fast_ns(SCRIPT_V8); fn = ns['my_filter']
    found = [so.check_detections(fn(img(i, 0), [dict(d, box=list(d['box'])) for d in CAND9[0][i]]), '') for i in range(len(RECS0))]
    s, per, _ = so.evaluate(RECO[0], found, CLASSES)
    rows = [f"{c.split('_',1)[1][:12]:12s} tp {v['tp']:3d} fp {v['fp']:2d} fn {v['fn']:2d} f1 {v['f1']:.3f}" for c, v in per.items()]
    gain = []
    for c, v in per.items():
        tp, fp, fn_ = v['tp'], v['fp'], v['fn']
        if fp: gain.append(((2*tp/(2*tp+fp-1+fn_) - v['f1']) / len(CLASSES), c, 'remove 1 FP'))
        if fn_: gain.append(((2*(tp+1)/(2*(tp+1)+fp+fn_-1) - v['f1']) / len(CLASSES), c, 'fix 1 FN'))
    gain.sort(reverse=True)
    report(f'job23 app {s:.4f}\n' + '\n'.join(rows) + '\nbest single fixes: ' + '; '.join(f'{c.split("_",1)[1]} {k} +{g:.4f}' for g, c, k in gain[:8]))
except Exception:
    report('ERROR ' + traceback.format_exc()[-1500:])
