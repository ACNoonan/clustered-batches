# Run report — mb-athena-dose  (2026-10-01 21:58)
- **outcome** : SUCCESS ✅
- **where**   : ssh (default gpu) · queue 'ssh-athena': waited 3m27s · run phase 369m41s · total 386m20s
- **gates**   : smoke=passed · two-strikes attempt 1
- **resources**: host RAM 31GiB (20 avail) | GPU amdgpu 96GiB VRAM (0GiB used, GTT 15GiB);  | disk 432G avail
- **params**  : model=tinyGPT-16M data=WikiText-103 steps=5000 AdamW lr=3e-4 cosine B=64 m=8 snapshots=0,1500,5000 clusters=64 K=300/arm boot=2000 math-SDPA | dose sets fam1/2/4/8 = 200 articles at 1/2/4/8 chunks per batch (~0.8/1.6/3.1/6.5 exposures) | seeds 0,1

**final signals from the log:**
```
{"step": 0, "val_loss": 10.875, "seconds": 2726, "rho_D_heldout": 0.0739, "rho_D_fam1": 0.0692, "rho_D_fam2": 0.0703, "rho_D_fam4": 0.065, "rho_D_fam8": 0.0719, "deff_X_heldout": 7.96, "deff_X_fam1": 8.308, "deff_X_fam2": 8.24, "deff_X_fam4": 8.379, "deff_X_fam8": 8.422}
{"step": 1500, "val_loss": 5.215, "seconds": 2689, "rho_D_heldout": 0.0624, "rho_D_fam1": 0.06, "rho_D_fam2": 0.0578, "rho_D_fam4": 0.0553, "rho_D_fam8": 0.0542, "deff_X_heldout": 8.042, "deff_X_fam1": 8.252, "deff_X_fam2": 8.162, "deff_X_fam4": 8.168, "deff_X_fam8": 8.203}
{"step": 5000, "val_loss": 4.736, "seconds": 2707, "rho_D_heldout": 0.055, "rho_D_fam1": 0.0496, "rho_D_fam2": 0.043, "rho_D_fam4": 0.0407, "rho_D_fam8": 0.0382, "deff_X_heldout": 8.133, "deff_X_fam1": 8.209, "deff_X_fam2": 8.12, "deff_X_fam4": 8.207, "deff_X_fam8": 8.18}
MB-RUN-DONE
GPU-JOB-DONE
```

**metrics.json:**
```json
{"mb02b-seed1": 3, "mb02b-seed0": 3}```

**run-specific:**
MB-02b familiarity dose sweep. Each unit's rho_by_snapshot.json carries five pools (heldout + 4 dose sets) and logged exposures; metrics.json counts snapshots per unit (3 each when whole).

- **artifacts**: mb02b-seed0 mb02b-seed1 metrics.json  → gpu-out/mb-athena-dose
- **est. cost**: $0 (owned hardware)
