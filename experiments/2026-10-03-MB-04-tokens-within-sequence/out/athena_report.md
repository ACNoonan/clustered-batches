# Run report — mb-athena-tokens  (2026-10-03 22:36)
- **outcome** : SUCCESS ✅
- **where**   : ssh (default gpu) · queue 'ssh-athena': waited 0m2s · run phase 328m46s · total 331m1s
- **gates**   : smoke=passed · two-strikes attempt 1
- **resources**: host RAM 31GiB (28 avail) | GPU amdgpu 96GiB VRAM (0GiB used, GTT 15GiB);  | disk 432G avail
- **params**  : no training | 9 WikiText checkpoints (MB-01 seed0 x5 snapshots, MB-01b seeds 1,2 x steps 1500,5000) | 256 seqs x 32 positions, 14 lag bins, windows 16,64,127, boot 1000 | SEQ vs IND K=600 | X 8x16 copies | math-SDPA

**final signals from the log:**
```
MB-MEASURE-DONE
{"check_exact": {"per_token_vs_seq": 4.177243022929155e-06, "ind_vs_seq": 1.4684543303758314e-06}}
{"ckpt": "mb01_seed0_0.pt", "T16_pred_meas": [1.06, 1.07], "T64_pred_meas": [1.22, 1.25], "T127_pred_meas": [1.37, 1.44], "rho_lag1": 0.0016, "rho_lag97_126": 0.0012, "X": 15.96, "self": 1.0, "pseudo_max": 0.0028, "seconds": 2187}
MB-MEASURE-DONE
GPU-JOB-DONE
```

**metrics.json:**
```json
["mb01_seed0_0", "mb01_seed0_100", "mb01_seed0_1500", "mb01_seed0_500", "mb01_seed0_5000", "mb01b_seed1_1500", "mb01b_seed1_5000", "mb01b_seed2_1500", "mb01b_seed2_5000"]```

**run-specific:**
MB-04: does per-token gradient correlation fade with distance (time series) or stay flat (cluster)? Each line: T16/T127 predicted vs measured DEFF, rho at lag 1 and lags 97-126, identical copies (must be ~16), random groups (|rho| < 0.01).

- **artifacts**: mb01_seed0_0 mb01_seed0_100 mb01_seed0_1500 mb01_seed0_500 mb01_seed0_5000 mb01b_seed1_1500 mb01b_seed1_5000 mb01b_seed2_1500 mb01b_seed2_5000 metrics.json  → gpu-out/mb-athena-tokens
- **est. cost**: $0 (owned hardware)
