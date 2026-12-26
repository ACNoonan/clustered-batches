# Run report — mb-athena  (2026-10-01 01:48)
- **outcome** : SUCCESS ✅
- **where**   : ssh (default gpu) · queue 'ssh-athena': waited 0m2s · run phase 474m39s · total 479m17s
- **gates**   : smoke=passed · two-strikes attempt 1
- **resources**: host RAM 31GiB (26 avail) | GPU amdgpu 96GiB VRAM (0GiB used, GTT 15GiB);  | disk 441G avail
- **params**  : model=tinyGPT-16M(4L/4H/d256/ctx128,tied) data=WikiText-103(28,472 articles, 128-tok chunks) steps=5000 AdamW lr=3e-4 cosine B=64 m=8 snapshots=0,100,500,1500,5000 clusters=64 K=1000/arm boot=2000 | units: MB-01b seed1, seed2 (heldout pool) · MB-02 seed0 (familiar 200 art, 8/64 per batch; pools heldout+familiar)

**final signals from the log:**
```
{"step": 500, "val_loss": 5.93, "seconds": 2281, "rho_D_heldout": 0.0689, "rho_D_familiar": 0.0644, "deff_X_heldout": 8.011, "deff_X_familiar": 8.223}
{"step": 1500, "val_loss": 5.227, "seconds": 2280, "rho_D_heldout": 0.0616, "rho_D_familiar": 0.0526, "deff_X_heldout": 8.015, "deff_X_familiar": 8.212}
{"step": 5000, "val_loss": 4.745, "seconds": 2278, "rho_D_heldout": 0.0545, "rho_D_familiar": 0.0378, "deff_X_heldout": 8.031, "deff_X_familiar": 8.179}
MB-RUN-DONE
GPU-JOB-DONE
```

**metrics.json:**
```json
{"mb01b-seed2": 5, "mb01b-seed1": 5, "mb02-seed0": 5}```

**run-specific:**
Each unit's rho_by_snapshot.json is the artifact the cards' commitments check. metrics.json counts snapshots completed per unit (5 each when whole). Watch for the snapshot lines: rho_D per pool and the identical-copies DEFF, which must read ~8.

- **artifacts**: mb01b-seed1 mb01b-seed2 mb02-seed0 metrics.json  → gpu-out/mb-athena
- **est. cost**: $0 (owned hardware)
