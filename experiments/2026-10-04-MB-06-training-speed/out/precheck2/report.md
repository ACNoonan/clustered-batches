# Run report — mb-athena-speedcheck2  (2026-10-06 01:08)
- **outcome** : SUCCESS ✅
- **where**   : ssh (default gpu) · queue 'ssh-athena': waited 217m19s · run phase 51m50s · total 270m42s
- **gates**   : smoke=passed · two-strikes attempt 1
- **resources**: host RAM 31GiB (28 avail) | GPU amdgpu 96GiB VRAM (0GiB used, GTT 15GiB);  | disk 414G avail
- **params**  : pre-lock check part 2 | shuffled B=64 seed 90, constant lr 3e-4, first 500 steps re-run | rho_doc and DEFF for 8x8 and 4x16 on the >=16-chunk held-out pool at steps 0, 100, 500, K=600 | math attention kernel held on for measurement

**final signals from the log:**
```
MB-MEASURE-DONE {"copies_4": 3.993}
{"m": 8, "rho": 0.0635, "pseudo": 0.0004, "measured": 1.468, "predicted": 1.444}
{"m": 16, "rho": 0.0703, "pseudo": -0.0005, "measured": 2.007, "predicted": 2.054}
MB-MEASURE-DONE {"copies_4": 4.021}
GPU-JOB-DONE
```

**metrics.json:**
```json
["meas_0", "meas_100", "meas_500", "shuf64_s90_early"]```

**run-specific:**
Completes the rho path for MB-06's predicted bands. The re-run's validation loss at step 500 must match the first pre-lock run (5.9633); identical copies must read ~4; random groups rho ~0.

- **artifacts**: meas_0 meas_100 meas_500 metrics.json shuf64_s90_early  → gpu-out/mb-athena-speedcheck2
- **est. cost**: $0 (owned hardware)
