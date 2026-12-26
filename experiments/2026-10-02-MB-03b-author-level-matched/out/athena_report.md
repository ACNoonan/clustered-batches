# Run report — mb-athena-author2  (2026-10-02 14:09)
- **outcome** : SUCCESS ✅
- **where**   : ssh (default gpu) · queue 'ssh-athena': waited 0m3s · run phase 337m45s · total 404m38s
- **gates**   : smoke=passed · two-strikes attempt 1
- **resources**: host RAM 31GiB (28 avail) | GPU amdgpu 96GiB VRAM (0GiB used, GTT 15GiB);  | disk 427G avail
- **params**  : model=tinyGPT-16M data=PG-19 (424 authors; 120 held out x 8 works; 1,824 training works, 1.35M chunks) steps=5000 AdamW lr=3e-4 cosine B=64 snapshots=0,1500,5000 clusters=64 K=3000 (S,NEST,X) / 1000 (DOC,AUTH) boot=2000 math-SDPA pseudo=10x15 snapshots=1500,5000 | arms S(matched, authors with replacement), DOC 8x1x8, AUTH 8x8x1, NEST 4x4x4, X, pseudo | seeds 2,3

**final signals from the log:**
```
MB-RUN-DONE
{"step": 1500, "val_loss": 4.813, "seconds": 4126, "rho_doc": 0.0567, "rho_author": 0.0235, "nest_pred": 1.452, "nest_meas": 1.877, "deff_X": 8.098}
{"step": 5000, "val_loss": 4.437, "seconds": 4122, "rho_doc": 0.055, "rho_author": 0.018, "nest_pred": 1.381, "nest_meas": 2.035, "deff_X": 8.123}
MB-RUN-DONE
GPU-JOB-DONE
```

**metrics.json:**
```json
{"mb03b-seed3": 2, "mb03b-seed2": 2}```

**run-specific:**
MB-03 author level. Snapshot lines show rho_doc, rho_author, NEST predicted (1+3rho_doc+12rho_author) vs measured DEFF, and the identical-copies DEFF (must read ~8). metrics.json counts snapshots per unit (3 each when whole).

- **artifacts**: mb03b-seed2 mb03b-seed3 metrics.json  → gpu-out/mb-athena-author2
- **est. cost**: $0 (owned hardware)
