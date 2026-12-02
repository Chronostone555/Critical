"""Build hackathon v7 script.py from the v14 script: patches (RANK, LOW2, PIC_RESCUE) + tuned values."""
import json, hashlib, sys
S = open('script_v14.py', encoding='utf-8').read()
pairs = json.load(open('patches_v15.json'))[:5]   # RANK sort + LOW2/PIC_RESCUE (TYPE_W and CALIB did not help: left out)
for old, new in pairs:
    assert S.count(old) == 1, old[:60]
    S = S.replace(old, new)
# patches 6-8 (TYPE_W, CALIB) are not used: they did not help
KNOBS = '''RANK = {"hazelnut_crack": ('line_el', 1.0)}  # type: (measure, alpha) - order its OWLv2 boxes by score x measure^alpha
#   crack: of two crack boxes, prefer the one holding the longer, thinner dark line
LOW2 = {"hazelnut_cut": (0.5, 0.2, 'turn', 2.2, 0.1), "metal_nut_scratch": (0.9, 0.5, 'turn', 1.6, 0.1)}
#   type: (score factor x threshold, factor x 1st box score, measure, at least, max overlap) - once a type has a kept box,
#   a 2nd/3rd OWLv2 box may score a little under the threshold if the turn test backs it up and it does not overlap
PIC_RESCUE = {"bottle_contamination": (0.0574, 0.8, None, 0)}
#   type: (best raw score of the type anywhere in the picture, score factor x threshold, measure, at least) - when OWLv2
#   sees the type strongly somewhere in the picture, a weaker box in the right place and size is kept
EXTRA = {'''
CMT = '# a 2nd/3rd box of a type must also pass this pixel check: type: (measure, at least)\nEXTRA = {'
assert S.count(CMT) == 1
S = S.replace(CMT, KNOBS.replace('EXTRA = {', CMT), 1)
S = S.replace('# SIITec Hackathon 2569 round 1 · script.py (v14, Claude)', '# SIITec Hackathon 2569 round 1 · script.py (hackathon v7 = rules v15, Claude)')
OLD_H = '''#   8) grow: a broken_small box too small for the chip area takes a bigger OWLv2 box around it (turn test backs it)
'''
NEW_H = OLD_H + '''#   9) v15: RANK (crack boxes ordered by line shape), LOW2 (2nd cut / 3rd scratch box a little under the threshold
#      when the turn test backs it), PIC_RESCUE (contamination: a weaker box counts when OWLv2 sees it strongly elsewhere)
'''
assert S.count(OLD_H) == 1
S = S.replace(OLD_H, NEW_H)
OLD_B = '''("hazelnut_cut", "hazelnut_crack"): (0.6, 'line_el', 3.2, 0.03)}
'''
NEW_B = '''("hazelnut_cut", "hazelnut_crack"): (0.6, 'line_el', 3.2, 0.03),
          ("bottle_broken_small", "bottle_contamination"): (0.7, 'colour', 50, 0.0),
          ("bottle_broken_small", "bottle_broken_large"): (0.35, None, 0, 0.0)}
#   v15: a "chipped" bottle box over a strongly coloured inside = contamination; a strong "chipped" box may be broken_large
'''
assert S.count(OLD_B) == 1
S = S.replace(OLD_B, NEW_B)
open(sys.argv[1] if len(sys.argv) > 1 else 'script.py', 'w', encoding='utf-8').write(S)
compile(S, 'script_v7.py', 'exec')
print(hashlib.md5(S.encode()).hexdigest(), len(S))
