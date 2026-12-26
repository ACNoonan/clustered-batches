# Run report — mb-athena-dose2  (2026-10-02 18:27)
- **outcome** : SUCCESS ✅
- **where**   : ssh (default gpu) · queue 'ssh-athena': waited 404m55s · run phase 245m6s · total 661m58s
- **gates**   : smoke=passed · two-strikes attempt 1
- **resources**: host RAM 31GiB (28 avail) | GPU amdgpu 96GiB VRAM (0GiB used, GTT 15GiB);  | disk 436G avail
- **params**  : model=tinyGPT-16M data=WikiText-103 steps=5000 AdamW lr=3e-4 cosine B=64 m=8 snapshots=0,1500,5000 clusters=64 K=300/arm boot=2000 math-SDPA | dose sets fam1/2/4/8 = 200 articles at 1/2/4/8 chunks per batch (~0.8/1.6/3.1/6.5 exposures) | seeds 2,3 | MB-02c control fixes: distinct-article random-group sets, SRS reference in small pools

**final signals from the log:**
```
{"step": 1500, "val_loss": 5.224, "seconds": 1806, "rho_D_heldout": 0.0647, "rho_D_fam1": 0.0624, "rho_D_fam2": 0.0601, "rho_D_fam4": 0.0576, "rho_D_fam8": 0.0548, "deff_X_heldout": 8.065, "deff_X_fam1": 8.014, "deff_X_fam2": 8.015, "deff_X_fam4": 7.99, "deff_X_fam8": 7.925}
{"step": 5000, "val_loss": 4.736, "seconds": 1810, "rho_D_heldout": 0.0518, "rho_D_fam1": 0.0492, "rho_D_fam2": 0.0443, "rho_D_fam4": 0.0407, "rho_D_fam8": 0.0364, "deff_X_heldout": 8.044, "deff_X_fam1": 7.967, "deff_X_fam2": 8.085, "deff_X_fam4": 7.975, "deff_X_fam8": 7.931}
MB-RUN-DONE
{"step": 0, "val_loss": 10.853, "seconds": 1808, "rho_D_heldout": 0.0723, "rho_D_fam1": 0.0686, "rho_D_fam2": 0.0696, "rho_D_fam4": 0.0615, "rho_D_fam8": 0.0665, "deff_X_heldout": 7.891, "deff_X_fam1": 7.962, "deff_X_fam2": 7.892, "deff_X_fam4": 8.002, "deff_X_fam8": 7.978}
{"step": 1500, "val_loss": 5.225, "seconds": 1812, "rho_D_heldout": 0.0628, "rho_D_fam1": 0.0608, "rho_D_fam2": 0.0517, "rho_D_fam4": 0.0545, "rho_D_fam8": 0.0539, "deff_X_heldout": 8.068, "deff_X_fam1": 7.96, "deff_X_fam2": 7.986, "deff_X_fam4": 7.894, "deff_X_fam8": 7.913}
```

**metrics.json:**
```json
{"mb02c-seed2": 3, "mb02c-seed3": 3}```

**run-specific:**
MB-02b familiarity dose sweep. Each unit's rho_by_snapshot.json carries five pools (heldout + 4 dose sets) and logged exposures; metrics.json counts snapshots per unit (3 each when whole).

- **artifacts**: mb02c-seed2 mb02c-seed3 metrics.json  → gpu-out/mb-athena-dose2
- **est. cost**: $0 (owned hardware)
