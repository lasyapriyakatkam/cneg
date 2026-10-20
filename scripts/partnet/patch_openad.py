import sys
p = sys.argv[1]; s = open(p).read()
edits = [
 ('PAIR_RE = re.compile(r"^(?P<aff>[a-z_]+)-(?P<forb>[a-z_]+)-(?P<pt>[A-Z])_?[A-Za-z]*-q(?P<q>\\d+)$")',
  'PAIR_RE = re.compile(r"^(?P<aff>[a-z_]+)-(?P<forb>[a-z_]+)-(?P<pt>[A-Z])_?[A-Za-z]*(?:-q(?P<q>\\d+))?$")'),
 ('q=int(mt["q"]),', 'q=int(mt["q"] or 0),'),
 ('''        C = {key(r): r for r in rows if r["pt"] == "C"}
        diffs = defaultdict(list)
        for r in rows:
            if r["pt"] == "A" and key(r) in C:
                diffs[(r["forb"], r["word"])].append(r["blade_delta"] - C[key(r)]["blade_delta"])''',
  '''        CTRL = {"A": "C", "B": "D"}   # real-negation type -> its control
        ctrl = {(r["pt"],) + key(r): r for r in rows if r["pt"] in ("C", "D")}
        diffs = defaultdict(list)
        for r in rows:
            c = ctrl.get((CTRL.get(r["pt"], ""),) + key(r))
            if c is not None:
                diffs[(r["pt"], r["forb"], r["word"])].append(r["blade_delta"] - c["blade_delta"])'''),
 ('gts = np.array([r["gt_blade"] for r in rows if r["pt"] == "A"])',
  'gts = np.array([r["gt_blade"] for r in rows if r["pt"] in ("A", "B")])\n'
  '        print("   pair types:", dict(sorted(__import__("collections").Counter(r["pt"] for r in rows).items())))'),
 ('for (fb, w), x in sorted(diffs.items()):', 'for (pt, fb, w), x in sorted(diffs.items()):'),
 ('print(f"     [{fb:5s}] not the {w:10s} n={len(x)} - too few pairs"); continue',
  'print(f"     {pt} vs ctrl [{fb:5s}] not the {w:10s} n={len(x)} - too few pairs"); continue'),
 ('print(f"     [{fb:5s}] not the {w:10s} n={len(x):3d}', 'print(f"     {pt} vs ctrl [{fb:5s}] not the {w:10s} n={len(x):3d}'),
]
for old, new in edits:
    assert s.count(old) == 1, ("not found exactly once:", old[:70])
    s = s.replace(old, new)
open(p, 'w').write(s); print("patched", p)
