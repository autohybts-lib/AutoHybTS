"""Zhang's series with every family of AutoHybTS 1.0.0rc5 in the automatic search.

Run: python all_families.py SERIES BUDGET OUTDIR
Same protocol as zhang.py (variant B, Zhang's split); only `include` changes.
"""
import json, sys, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from autohybts import AutoHybridExperiment
from zhang import CONFIG, load, errors

FAMILIES = ["standalone", "residual", "multistage", "decomposition",
            "combination", "dynamic", "ensemble"]

def main(name, budget, out):
    cfg = CONFIG[name]; y = load(name); t0 = time.perf_counter()
    exp = AutoHybridExperiment(
        fh=1, variant="B", test_size=cfg["test"], seasonal_period=1, session_id=42,
        profile="standard", budget=budget,
        base_models=["naive", "arima", "linear", "knn", "mlp"],
        correctors=["linear", "knn", "mlp"], residual_windows=[4, 7], alphas=[0.5, 1.0],
    ).fit(y)
    res = exp.compare_models(include=FAMILIES, sort="MAE")
    search_s = time.perf_counter() - t0
    led = pd.DataFrame([{"status": e.status, "strategy": e.strategy, "stage": e.stage}
                        for e in res.search.ledger])
    fin = []
    for f in res.selection.finalists:
        cand = f.candidate
        ext = exp.evaluate_external(exp.finalize_model(cand))
        fin.append({"family": cand.family, "label": cand.label, "strategy": cand.strategy,
                    "select_MAE": float(f.mean.get("MAE", np.nan)) if hasattr(f.mean, "get") else None,
                    **errors(ext.predictions)})
    dec = res.decisions[["challenger", "accepted", "median_gain", "win_rate"]].copy()
    summary = {"series": name, "budget": budget, "best": res.best.label,
               "best_strategy": res.best.strategy,
               "search_s": round(search_s, 1),
               "ledger": led.groupby(["strategy", "status"]).size().reset_index(name="n").to_dict("records"),
               "finalists": fin, "decisions": dec.to_dict("records")}
    json.dump(summary, open(out, "w"), indent=1, default=str)
    print(json.dumps(summary, indent=1, default=str))

if __name__ == "__main__":
    main(*sys.argv[1:4])
