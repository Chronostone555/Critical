# v9 job21: prompt search for the weak types (broken_small, color, scratch, bent, crack, broken_large) on top of V8 rules.
# Each new OWLv2 prompt changes the boxes OWLv2 gives; the type's threshold is re-tuned (x0.6..1.6) and the prompt is kept
# only if the part score (0.5 x 8 views + 0.5 x upright) rises by >= 0.002. Boxes still come only from OWLv2.
import time, traceback, re, numpy as np
t0 = time.time()
try:
    ns = fast_ns(SCRIPT_V8)
    R = ns['RULE']
    def add_prompt(text, cls, p):
        lines = text.split('\n'); out = []
        for ln in lines:
            out.append(ln)
            if re.match(r'\[\s*' + cls + r'\s*\]', ln.strip()):
                out.append(p)
        return '\n'.join(out)
    def score_with(text, p, cls):
        cp = cands_part(text, p); cands = merged(CAND9, cp, p)
        base_thr = R[cls][0]; best = (-1, base_thr)
        for m in (0.6, 0.75, 0.9, 1.0, 1.15, 1.35, 1.6):
            R[cls] = (base_thr * m,) + tuple(R[cls][1:])
            v = part_obj(ns, cands, p)[0]
            if v > best[0] + 1e-9: best = (v, base_thr * m)
        R[cls] = (base_thr,) + tuple(R[cls][1:])
        return best, cands
    TEXT = PROMPTS_V7
    CANDS = CAND9
    tests = {
      'bottle_broken_small': ['a small chip', 'a chipped rim', 'a broken glass rim', 'a notch in the glass', 'a missing piece of glass', 'a cracked bottle rim', '- a smooth glass rim'],
      'bottle_broken_large': ['a broken bottle', 'shattered glass', 'a large crack in glass', 'broken glass'],
      'metal_nut_color': ['a dark stain', 'a black smudge', 'a stain', 'a dirty spot', 'a smudge', 'a blue mark', 'paint'],
      'metal_nut_scratch': ['a scratch', 'a scuff', 'a gouge', 'a scratch on metal', 'a scraped area'],
      'metal_nut_bent': ['a bent tab', 'a deformed edge', 'a bent metal tab', 'a twisted prong'],
      'hazelnut_crack': ['a crack', 'a split shell', 'a fracture', 'a broken shell'],
    }
    out = []
    for cls, ps in tests.items():
        p = so.CLASS_INFO[cls][0]
        cur = part_obj(ns, CANDS, p)[0]
        for pr in ps:
            t2 = add_prompt(TEXT, cls, pr)
            (v, thr), cands = score_with(t2, p, cls)
            line = f'{cls} + "{pr}": {v - cur:+.4f} thr {thr:.4f}'
            if v > cur + 0.002:
                TEXT, CANDS, cur = t2, cands, v; R[cls] = (thr,) + tuple(R[cls][1:]); line += ' KEEP'
            out.append(line)
            report('job21 progress ' + line + f' ({time.time()-t0:.0f}s)')
    fn = ns['my_filter']; per = []
    for o in range(8):
        found = [so.check_detections(fn(img(i, o), [dict(d, box=list(d['box'])) for d in CANDS[o][i]]), '') for i in range(len(RECS0))]
        per.append(so.evaluate(RECO[o], found, CLASSES)[0])
    TEXT21, CANDS21, ns21 = TEXT, CANDS, ns
    report('job21 DONE\n' + '\n'.join(l for l in out if 'KEEP' in l) + f'\nALL o0 {per[0]:.4f} 8v {np.mean(per):.4f}\nthr ' + str({c: round(R[c][0], 5) for c in CLASSES}) + f' ({time.time()-t0:.0f}s)')
except Exception:
    report('ERROR ' + traceback.format_exc()[-1500:])
