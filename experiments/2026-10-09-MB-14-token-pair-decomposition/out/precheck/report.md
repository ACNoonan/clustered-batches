# Run report — mb-athena-pairscheck  (2026-10-11 12:45)
- **outcome** : SUCCESS ✅
- **where**   : ssh (default gpu) · queue 'ssh-athena': waited 0m3s · run phase 75m53s · total 78m30s
- **gates**   : smoke=passed · two-strikes attempt 1
- **resources**: host RAM 31GiB (28 avail) | GPU amdgpu 96GiB VRAM (0GiB used, GTT 15GiB);  | disk 334G avail
- **params**  : MB-14 pre-lock check, no training | checkpoint MB-02c seed 2 step 5,000 (outside MB-14's set) | per measurement seed: 100 groups of 2 held-out articles x 4 chunks of 127 predicted tokens (1,200 sibling tables, 1,600 stranger tables); the seeds' article draws overlap by 24-39 of 200 | measurement seeds 1, 2, 3 | float64 on cuda, math-SDPA

**final signals from the log:**
```
{"groups_done": 80, "V": 1.0981, "rho_doc": 0.0563, "seconds": 1203}
{"groups_done": 90, "V": 1.1179, "rho_doc": 0.0547, "seconds": 1353}
{"groups_done": 100, "V": 1.1228, "rho_doc": 0.0546, "seconds": 1502}
MB-PAIRS-DONE
GPU-JOB-DONE
```

**metrics.json:**
```json
{"units": ["pairs_s1", "pairs_s2", "pairs_s3"]}```

**run-specific:**
Sets MB-14's N and thresholds: the spread of V across measurement seeds beside its bootstrap SE. Checks that could fail: table means and single entries against gradients formed the ordinary way (under 1e-4); rho_doc rebuilt from the cells must reproduce this checkpoint's 0.052 (MB-08 pre-lock check); shuffled target classes must bring V down to V_shuffled_expected; the naive centring on strangers must read far from 0. Strangers scored as siblings (null) is the noise floor per class and cannot fail. The exactness checks are asserted inside the run on the first 2 groups of each seed.

- **artifacts**: metrics.json pairs_s1 pairs_s2 pairs_s3 precheck.json precheck.txt  → gpu-out/mb-athena-pairscheck
- **est. cost**: $0 (owned hardware)
