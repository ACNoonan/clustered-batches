# Run report — mb-athena-speedcheck  (2026-10-05 16:48)
- **outcome** : SUCCESS ✅
- **where**   : ssh (default gpu) · queue 'ssh-athena': waited 172m4s · run phase 317m50s · total 502m54s
- **gates**   : smoke=passed · two-strikes attempt 1
- **resources**: host RAM 31GiB (28 avail) | GPU amdgpu 96GiB VRAM (0GiB used, GTT 15GiB);  | disk 418G avail
- **params**  : pre-lock check | shuffled B=64 and B=32, seeds 90, 91, 92, constant lr 3e-4, to 6,000 / 14,000 steps | rho_doc and DEFF for 8x8 and 4x16 on the >=16-chunk held-out pool at steps 1,500 and 5,000 of shuf64 seed 90, K=600 | math attention kernel held on for measurement

**final signals from the log:**
```
{"step": 13000, "val_loss": 4.2331870794296265, "train_loss": 4.137125887870789, "train_seconds": 2443.36}
{"step": 13500, "val_loss": 4.220923185348511, "train_loss": 4.134587802886963, "train_seconds": 2537.38}
{"step": 14000, "val_loss": 4.208778262138367, "train_loss": 4.126353659629822, "train_seconds": 2631.42}
MB-SPEED-DONE {"arm": "shuf", "B": 32, "m": 8, "seed": 92, "steps_run": 14000, "train_seconds": 2631.4, "steps_to_target": {"0.0": null}}
GPU-JOB-DONE
```

**metrics.json:**
```json
["meas_1500", "meas_5000", "shuf32_s90", "shuf32_s91", "shuf32_s92", "shuf64_s90", "shuf64_s91", "shuf64_s92"]```

**run-specific:**
Sets MB-06's targets (shuf64 loss near steps 1,500 and 5,000), the seed spread of steps-to-target (power for telling B=64 from B=40), the predicted bands from this pool's rho_doc, and the training time per run. Identical copies must read ~4; random groups rho ~0.

- **artifacts**: DRIVER-DIED.md meas_1500 meas_5000 metrics.json shuf32_s90 shuf32_s91 shuf32_s92 shuf64_s90 shuf64_s91 shuf64_s92  → gpu-out/mb-athena-speedcheck
- **est. cost**: $0 (owned hardware)
