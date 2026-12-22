import json,sys
d=json.load(open(sys.argv[1]))
print(d["best"][:90],"|",d["best_strategy"],d["search_s"])
for f in d["finalists"]: print(f"{f['family']:14s} {f['strategy']:20s} {f['label'][:55]:55s} {f['MSE']:.5g} {f['MAE']:.4g}")
for r in d["decisions"]: print(f"  {r['challenger'][:40]:40s} {r['accepted']!s:6s} G={r['median_gain']*100:6.1f} W={r['win_rate']*100:5.1f}")
