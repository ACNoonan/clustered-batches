# Run report — mb-athena-chunklen  (2026-10-07 21:02)
- **outcome** : SUCCESS ✅
- **where**   : ssh (default gpu) · queue 'ssh-athena': waited 292m38s · run phase 267m20s · total 569m39s
- **gates**   : smoke=passed · two-strikes attempt 1
- **resources**: host RAM 31GiB (28 avail) | GPU amdgpu 96GiB VRAM (0GiB used, GTT 15GiB);  | disk 340G avail
- **params**  : no training | 9 WikiText checkpoints, measurement seeds 21-29 | chunk lengths 16, 32, 64, 127 | cut chunks, evenly spaced and last-positions fixed-context arms | 160 clusters of 8 chunks, K=600, boot 2000 | DEFF_seq inputs frozen from MB-04 | math-SDPA

**final signals from the log:**
```
{"T": 64, "rho": 0.04148, "ci95": [0.03721, 0.046], "pseudo": -0.00029, "pseudo_ci95": [-0.00189, 0.00136], "measured_D": 1.303, "predicted_D": 1.29, "copies_X": 8.074, "masked": 0.04278, "last": 0.04689}
{"T": 127, "rho": 0.06958, "ci95": [0.06452, 0.07493], "pseudo": -6e-05, "pseudo_ci95": [-0.00169, 0.0016], "measured_D": 1.518, "predicted_D": 1.487, "copies_X": 8.035, "masked": null, "last": null}
MB-CHUNKLEN-DONE
 "overall": "AGGREGATES/START-SPECIAL/LEARNED"
GPU-JOB-DONE
```

**metrics.json:**
```json
["mb01_seed0_0", "mb01_seed0_100", "mb01_seed0_1500", "mb01_seed0_500", "mb01_seed0_5000", "mb01b_seed1_1500", "mb01b_seed1_5000", "mb01b_seed2_1500", "mb01b_seed2_5000"]```

**run-specific:**
MB-08 gate (analyze.py, written before the run): A fixed-context arm within 0.75-1.33 of T*r'/DEFF_seq at T=16 and 64 on >=5 of 6 trained checkpoints; B cut-chunk excess e(16) >= 2 and above e(64); C e(16) at step 0 against step 5,000. Controls: identical copies 8 +-5%, random groups |rho| < 0.003, measured DEFF within 5% of 1+7rho.

- **artifacts**: DRIVER-DIED.md mb01_seed0_0 mb01_seed0_100 mb01_seed0_1500 mb01_seed0_500 mb01_seed0_5000 mb01b_seed1_1500 mb01b_seed1_5000 mb01b_seed2_1500 mb01b_seed2_5000 metrics.json summary.json  → gpu-out/mb-athena-chunklen
- **est. cost**: $0 (owned hardware)
