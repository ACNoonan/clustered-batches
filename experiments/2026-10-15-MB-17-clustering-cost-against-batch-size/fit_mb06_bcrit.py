"""Fit S = S_min(1 + B_crit/B) to MB-06's shuffled runs (mean steps to each target, B = 16-64).

    python fit_mb06_bcrit.py    # writes fit_mb06_bcrit.json beside this file

The form is McCandlish et al. 2018 Eq. 2.11-2.12 with E = B*S (1812.06162, extraction lines 319-345).
Linear least squares in 1/B. Cited in CARD.md §1; reads MB-06's out/summary.json, writes nothing there.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "2026-10-04-MB-06-training-speed" / "out" / "summary.json"
DEFF = 1.37   # 1 + 7 * rho_doc, rho_doc about 0.053 (MB-01b, MB-06's measured path); for the prediction column only

s = json.loads(SRC.read_text())
out = {"source": str(SRC.relative_to(HERE.parent.parent)), "deff_assumed": DEFF}
for t in ("early", "late"):
    lad = s["rows"][t]["ladder_mean_steps"]
    B = np.array([float(k) for k in lad]); S = np.array(list(lad.values()))
    (a, b), *_ = np.linalg.lstsq(np.vstack([np.ones_like(B), 1 / B]).T, S, rcond=None)
    bc = b / a
    meas = {k: float(np.mean(s["rows"][t][k]["steps"]) / S[-1] - 1) for k in ("clus8", "clus16")}
    out[t] = {"S_min": float(a), "B_crit": float(bc), "residual_pct": [round(float(x), 2) for x in 100 * (S / (a + b / B) - 1)],
              "measured_extra_at_64": meas,
              "predicted_extra_clus8": {int(x): (DEFF - 1) / (1 + x / bc) for x in (16, 32, 64, 128, 256, 512)}}
(HERE / "fit_mb06_bcrit.json").write_text(json.dumps(out, indent=2))
for t in ("early", "late"):
    o = out[t]
    print(f"{t}: B_crit {o['B_crit']:.1f}, S_min {o['S_min']:.0f}, residuals {o['residual_pct']} %, "
          f"clus8 at 64 measured {100*o['measured_extra_at_64']['clus8']:.1f}% predicted {100*o['predicted_extra_clus8'][64]:.1f}%, "
          f"at 512 predicted {100*o['predicted_extra_clus8'][512]:.1f}%")
