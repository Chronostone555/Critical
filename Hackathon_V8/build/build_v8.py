"""Build Hackathon V8 script.py from the v7 script (final/script.py of hackathon_v7) + 2 tuned changes."""
import hashlib, sys
S = open(sys.argv[1] if len(sys.argv) > 1 else 'script_v7.py', encoding='utf-8').read()
def rep(old, new):
    global S
    assert S.count(old) == 1, old[:60]
    S = S.replace(old, new)
rep('# SIITec Hackathon 2569 round 1 · script.py (hackathon v7 = rules v15, Claude)',
    '# SIITec Hackathon 2569 round 1 · script.py (Hackathon V8 = rules v16, Claude)')
rep('''#      when the turn test backs it), PIC_RESCUE (contamination: a weaker box counts when OWLv2 sees it strongly elsewhere)
''', '''#      when the turn test backs it), PIC_RESCUE (contamination: a weaker box counts when OWLv2 sees it strongly elsewhere)
#  10) V8: a "hole" box holding a long thin dark line can be a crack; broken_small: a weak box that is very dark inside
#      counts when OWLv2 sees "chipped" strongly somewhere in the same picture
''')
rep('''("hazelnut_hole", "hazelnut_crack"): (0.17, 'gap_elong', 1.8, 0.03)''',
    '''("hazelnut_hole", "hazelnut_crack"): [(0.17, 'gap_elong', 1.8, 0.03), (0.3, 'line_el', 4.0, 0.08)]''')
rep('''PIC_RESCUE = {"bottle_contamination": (0.0574, 0.8, None, 0)}''',
    '''PIC_RESCUE = {"bottle_contamination": (0.0574, 0.8, None, 0), "bottle_broken_small": (0.19, 0.6, 'dark_in', 0.85)}''')
compile(S, 'script.py', 'exec')
open(sys.argv[2] if len(sys.argv) > 2 else 'script.py', 'w', encoding='utf-8').write(S)
print(hashlib.md5(S.encode()).hexdigest(), len(S))
