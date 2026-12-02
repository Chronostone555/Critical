"""Build Hackathon V9 script.py from the V8 script + 5 new pixel measures (ideas from ChatGPT / Gemini) + tuned checks.
usage: python build_v9.py script_v8.py script.py"""
import hashlib, sys, json
S = open(sys.argv[1] if len(sys.argv) > 1 else 'script_v8.py', encoding='utf-8').read()
CFG = json.load(open('v9_config.json', encoding='utf-8'))
NEWMEAS = open('newmeas.py', encoding='utf-8').read()
def rep(old, new):
    global S
    assert S.count(old) == 1, old[:60]
    S = S.replace(old, new)
rep('# SIITec Hackathon 2569 round 1 · script.py (Hackathon V8 = rules v16, Claude)',
    '# SIITec Hackathon 2569 round 1 · script.py (Hackathon V9 = rules v17, Claude)')
rep('''#      counts when OWLv2 sees "chipped" strongly somewhere in the same picture
''', '''#      counts when OWLv2 sees "chipped" strongly somewhere in the same picture
#  11) V9: 5 more rotation-free pixel measures on an OWLv2 box (ideas from ChatGPT and Gemini): ring_de (Lab colour
#      difference box vs a ring around it), line90 (multi-angle thin-line black-hat), edge_frac (share of the box near the
#      part's outline), lap_ratio (Laplacian energy box / ring), cvx (gap between the part and its convex hull)
''')
rep('''    line_el: thin dark lines (black-hat, 15 px) on the part: how long and narrow the biggest one is"""''',
    '''    line_el: thin dark lines (black-hat, 15 px) on the part: how long and narrow the biggest one is
    ring_de: Lab colour distance between the box and a ring around it (on the part) · lap_ratio: Laplacian energy box / ring
    line90: 98th percentile of a thin-line black-hat taken over 12 line angles · edge_frac: share of the box near the outline
    cvx: share of the box in the gap between the part and its convex hull (bent prongs, chips)"""''')
rep('"gap_elong": 0.0, "gap_solid": 1.0, "line_el": 0.0}[name]', '"gap_elong": 0.0, "gap_solid": 1.0, "line_el": 0.0}.get(name, 0.0)')
rep('    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)\n', NEWMEAS + '    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)\n')
for old, new in CFG['replace']:
    rep(old, new)
compile(S, 'script.py', 'exec')
open(sys.argv[2] if len(sys.argv) > 2 else 'script.py', 'w', encoding='utf-8').write(S)
print(hashlib.md5(S.encode()).hexdigest(), len(S))
