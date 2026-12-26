# Run report — mb-athena-author  (2026-10-02 06:18)
- **outcome** : SUCCESS ✅
- **where**   : ssh (default gpu) · queue 'ssh-athena': waited 0m2s · run phase 301m4s · total 349m46s
- **gates**   : smoke=passed · two-strikes attempt 1
- **resources**: host RAM 31GiB (28 avail) | GPU amdgpu 96GiB VRAM (0GiB used, GTT 15GiB);  | disk 430G avail
- **params**  : model=tinyGPT-16M data=PG-19 (424 authors; 120 held out x 8 works; 1,824 training works, 1.35M chunks) steps=5000 AdamW lr=3e-4 cosine B=64 snapshots=0,1500,5000 clusters=64 K=1000/arm boot=2000 math-SDPA pseudo=10x15 | arms S(SRS), DOC 8x1x8, AUTH 8x8x1, NEST 4x4x4, X, pseudo | seeds 0,1

**final signals from the log:**
```
{"step": 0, "val_loss": 10.898, "seconds": 1901, "rho_doc": 0.0818, "rho_author": 0.0512, "nest_pred": 1.86, "nest_meas": 1.859, "deff_X": 7.322}
{"step": 1500, "val_loss": 4.797, "seconds": 1901, "rho_doc": 0.053, "rho_author": 0.0214, "nest_pred": 1.416, "nest_meas": 1.327, "deff_X": 5.713}
{"step": 5000, "val_loss": 4.435, "seconds": 1899, "rho_doc": 0.0559, "rho_author": 0.014, "nest_pred": 1.336, "nest_meas": 1.292, "deff_X": 5.653}
MB-RUN-DONE
GPU-JOB-DONE
```

**metrics.json:**
```json
{"mb03-seed0": 3, "mb03-seed1": 3}```

**run-specific:**
MB-03 author level. Snapshot lines show rho_doc, rho_author, NEST predicted (1+3rho_doc+12rho_author) vs measured DEFF, and the identical-copies DEFF (must read ~8). metrics.json counts snapshots per unit (3 each when whole).

- **artifacts**: mb03-seed0 mb03-seed1 metrics.json  → gpu-out/mb-athena-author
- **est. cost**: $0 (owned hardware)
