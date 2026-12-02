# v8 job20: build the V8 script text from v7 (same edits as build_v8.py), check it gives the same boxes as nsF
# on all 1,424 pictures, then load it into the app and Run
import time, traceback, hashlib, re, json, numpy as np
t0 = time.time()
try:
    S = SCRIPT_V7
    for old, new in json.loads('[["# SIITec Hackathon 2569 round 1 \\u00b7 script.py (hackathon v7 = rules v15, Claude)", "# SIITec Hackathon 2569 round 1 \\u00b7 script.py (Hackathon V8 = rules v16, Claude)"], ["#      when the turn test backs it), PIC_RESCUE (contamination: a weaker box counts when OWLv2 sees it strongly elsewhere)\\n", "#      when the turn test backs it), PIC_RESCUE (contamination: a weaker box counts when OWLv2 sees it strongly elsewhere)\\n#  10) V8: a \\"hole\\" box holding a long thin dark line can be a crack; broken_small: a weak box that is very dark inside\\n#      counts when OWLv2 sees \\"chipped\\" strongly somewhere in the same picture\\n"], ["(\\"hazelnut_hole\\", \\"hazelnut_crack\\"): (0.17, \'gap_elong\', 1.8, 0.03)", "(\\"hazelnut_hole\\", \\"hazelnut_crack\\"): [(0.17, \'gap_elong\', 1.8, 0.03), (0.3, \'line_el\', 4.0, 0.08)]"], ["PIC_RESCUE = {\\"bottle_contamination\\": (0.0574, 0.8, None, 0)}", "PIC_RESCUE = {\\"bottle_contamination\\": (0.0574, 0.8, None, 0), \\"bottle_broken_small\\": (0.19, 0.6, \'dark_in\', 0.85)}"]]'):
        assert S.count(old) == 1, old[:60]
        S = S.replace(old, new)
    SCRIPT_V8 = S
    nsV = {}; exec(SCRIPT_V8, nsV)
    fa, fb = nsV['my_filter'], nsF['my_filter']; diff = 0; per = []
    for o in range(8):
        found = []
        for i in range(len(RECS0)):
            im = img(i, o); c = CAND9[o][i]
            a = fa(im, [dict(d, box=list(d['box'])) for d in c]); b_ = fb(im, [dict(d, box=list(d['box'])) for d in c])
            if sorted((d['label'], tuple(round(v, 3) for v in d['box'])) for d in a) != sorted((d['label'], tuple(round(v, 3) for v in d['box'])) for d in b_):
                diff += 1
            found.append(so.check_detections(a, ''))
        per.append(so.evaluate(RECO[o], found, CLASSES)[0])
    t2 = time.time(); app.script_area.value = SCRIPT_V8; app._press()
    txt = re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', app.score_html.value)).strip()
    report(f'job20 differ {diff}/1424 | o0 {per[0]:.4f} 8v {np.mean(per):.4f} | md5 {hashlib.md5(SCRIPT_V8.encode()).hexdigest()} | app {time.time()-t2:.0f}s {txt[:120]} | err {app.script_error!r} {app.filter_error!r}')
except Exception:
    report('ERROR ' + traceback.format_exc()[-1500:])
