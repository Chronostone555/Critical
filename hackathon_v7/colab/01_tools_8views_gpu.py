# v5 job1: rebuild the tuning tools after the runtime reset (same code as before: colab_setup + job7/12/13/14)
import json as _json
from IPython.display import display, Javascript
def report(s):
    display(Javascript('window.top.postMessage(' + _json.dumps({'claude5': str(s)}) + ', "*")'))
# SIITec round 1 - v5 on GPU (Claude)
# Boxes still come only from OWLv2. This scores the v5 set on the train pictures in 8 rotations/mirrors
# with the app's own fp16 scores, nudges thresholds to those scores, then loads the result into the app.
# ---- Colab GPU version of lib.py: same numbers as the app (fp16 on GPU), 8 orientations of the train set
import sys, os, json, re, time, functools, collections, numpy as np, torch, torchvision, cv2
from pathlib import Path
from PIL import Image
import siitec_owl as so
try:
    FND = app.finder                      # reuse the app's model when it is running
except NameError:
    FND = so.Finder()
TOP, RECS0, CLASSES = so.load_set('train')
TOP = Path(TOP)
PART_OF = {c: so.CLASS_INFO[c][0] for c in CLASSES}
PARTS = sorted(set(PART_OF.values()))
IDX = {p: [i for i, r in enumerate(RECS0) if r['category'] == p] for p in PARTS}

def tbox(b, W, o):  # rotate CCW (o%4) times, then mirror if o>=4
    x1, y1, x2, y2 = b
    for _ in range(o % 4):
        x1, y1, x2, y2 = y1, W - x2, y2, W - x1
    if o >= 4:
        x1, x2 = W - x2, W - x1
    return [x1, y1, x2, y2]

def recs_for(o):
    return [dict(r, boxes=[dict(b, box=tbox(b['box'], r['width'], o)) for b in r['boxes']]) for r in RECS0]

VDIR = Path('views8')
def make_view(o):
    d = VDIR / f'o{o}'; d.mkdir(parents=True, exist_ok=True)
    for r in RECS0:
        f = d / r['file']
        if f.exists(): continue
        im = Image.open(TOP / r['file']).convert('RGB')
        if o == 0:
            import shutil; shutil.copy(TOP / r['file'], f); continue
        for _ in range(o % 4): im = im.transpose(Image.ROTATE_90)
        if o >= 4: im = im.transpose(Image.FLIP_LEFT_RIGHT)
        im.save(f, quality=95)
    return d

@functools.lru_cache(maxsize=1500)
def img(i, o=0):
    return so.read_rgb(make_view(o) / RECS0[i]['file'])

_C = {}
def cache(o):
    if o not in _C:
        d = make_view(o)
        c = FND.embed_pictures(d, RECS0)
        _C[o] = {p: {k: c[k][torch.tensor(IDX[p], device=c[k].device)] for k in c} for p in PARTS}
    return _C[o]


def parse_prompts(text_):
    prompts, cur = {c: [] for c in CLASSES}, None
    for raw in text_.split('\n'):
        line = raw.split('#', 1)[0].strip()
        if not line: continue
        m = re.fullmatch(r'\[\s*([A-Za-z0-9_]+)\s*\]', line)
        if m: cur = m.group(1); continue
        if cur: prompts[cur].append(line)
    return prompts

_CF = {}
def cache_flat(o):
    if o not in _CF:
        c = cache(o); out = {}
        order = [i for p in PARTS for i in IDX[p]]
        inv = torch.tensor(np.argsort(order), device=c[PARTS[0]]['emb'].device)
        for k in c[PARTS[0]]:
            out[k] = torch.cat([c[p][k] for p in PARTS])[inv]
        _CF[o] = out
    return _CF[o]


import copy, traceback
CLS_OF = {p: [c for c in CLASSES if so.CLASS_INFO[c][0] == p] for p in PARTS}
RECO = {o: recs_for(o) for o in range(8)}

def candidates_for(text_):
    P = parse_prompts(text_)
    out = {}
    for o in range(8):
        out[o] = FND.find(cache_flat(o), RECS0, P)
        _CF.clear()
    torch.cuda.empty_cache()
    return out

GMEAS, GTEX = {}, {}
def fast_ns(script):
    ns = {"np": np, "cv2": cv2}
    exec(compile(script, "<script>", "exec"), ns)
    om, ot = ns.get('measure'), ns.get('surface_texture')
    if om:
        def measure(name, image, box, ctx):
            k = (id(image), name, tuple(box))
            v = GMEAS.get(k)
            if v is None:
                v = GMEAS[k] = om(name, image, box, ctx)
            return v
        ns['measure'] = measure
    if ot:
        def surface_texture(image):
            k = id(image)
            v = GTEX.get(k)
            if v is None:
                v = GTEX[k] = ot(image)
            return v
        ns['surface_texture'] = surface_texture
    return ns

def part_obj(ns, cands, p, w0=0.5):
    fn = ns['my_filter']
    t8 = {c: [0, 0, 0] for c in CLS_OF[p]}
    t0_ = {c: [0, 0, 0] for c in CLS_OF[p]}
    for o in range(8):
        for i in IDX[p]:
            res = so.check_detections(fn(img(i, o), [dict(d, box=list(d['box'])) for d in cands[o][i]]), '')
            r = RECO[o][i]
            f_hit, a_hit = so.match(res, r['boxes'])
            for tot in ((t8, t0_) if o == 0 else (t8,)):
                for d, h in zip(res, f_hit):
                    if d['label'] in tot:
                        tot[d['label']][0 if h else 1] += 1
                for b, h in zip(r['boxes'], a_hit):
                    if not h:
                        tot[b['label']][2] += 1
    f = lambda t: 2 * t[0] / (2 * t[0] + t[1] + t[2]) if sum(t) else 1.0
    f8 = {c: f(t) for c, t in t8.items()}
    f0 = {c: f(t) for c, t in t0_.items()}
    return (1 - w0) * np.mean(list(f8.values())) + w0 * np.mean(list(f0.values())), f8, f0
_part_obj0 = part_obj

def cands_part(text_, p):
    P = parse_prompts(text_)
    P = {c: v for c, v in P.items() if so.CLASS_INFO[c][0] == p}
    recs = [RECS0[i] for i in IDX[p]]
    return {o: FND.find(_C[o][p], recs, P) for o in range(8)}

def merged(base, part_c, p):
    out = {o: list(base[o]) for o in range(8)}
    for o in range(8):
        for n, i in enumerate(IDX[p]):
            out[o][i] = part_c[o][n]
    return out

def tune_thr_only(ns, cands, p, rounds=1, w0=0.5):
    R = ns['RULE']
    for rnd in range(rounds):
        for c in CLS_OF[p]:
            if c == 'metal_nut_flip':
                continue
            base = R[c][0]
            vals = [base * m for m in (0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4)]
            sc = []
            for v in vals:
                R[c] = (v,) + tuple(R[c][1:])
                sc.append(part_obj(ns, cands, p, w0)[0])
            sc = np.array(sc)
            b = np.flatnonzero(sc >= sc.max() - 1e-9)
            k = b[len(b) // 2] if sc.max() > sc[3] + 1e-4 else 3
            R[c] = (vals[k],) + tuple(R[c][1:])
    return part_obj(ns, cands, p, w0)

FINAL_PROMPTS = open('prompts.txt', encoding='utf-8').read() if os.path.exists('prompts.txt') else app.prompt_area.value
t0 = time.time()
try:
    for o in range(8):
        cache(o)
        report(f'view o{o} features cached ({time.time() - t0:.0f}s)')
    CAND9 = candidates_for(FINAL_PROMPTS)
    report(f'job1 DONE: tools + 8-view OWLv2 boxes for the v13 prompts ({time.time() - t0:.0f}s), gpu mem {torch.cuda.memory_allocated() / 1e9:.1f} GB')
except Exception:
    report('ERROR ' + traceback.format_exc()[-1500:])
print('job1 ok')
