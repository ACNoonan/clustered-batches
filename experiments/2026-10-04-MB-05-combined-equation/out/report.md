# Run report — mb-athena-combined  (2026-10-05 02:44)
- **outcome** : SUCCESS ✅
- **where**   : ssh (default gpu) · queue 'ssh-athena': waited 101m22s · run phase 665m3s · total 771m25s
- **gates**   : smoke=passed · two-strikes attempt 1
- **resources**: host RAM 31GiB (28 avail) | GPU amdgpu 96GiB VRAM (0GiB used, GTT 15GiB);  | disk 431G avail
- **params**  : no training | 9 WikiText checkpoints, measurement seeds 11-19 | A: DOCSEQ 4x4x127 vs IND 2032 tokens (with replacement) + identical-copies X, K=600 | B: 512 seqs x 64 contiguous positions, NEAR lags 1-4 vs FAR lags 33-63, boot 1000 | math-SDPA

**final signals from the log:**
```
MB-MEASURE-DONE
{"ckpt": "mb01_seed0_500.pt", "check_exact": ["3.5e-06", "1.5e-06"], "A_measured": [1.481, 0.006], "X": 16.18, "B_near_far": [0.0031, 0.0013], "B_diff_se": [0.0018, 0.0005], "pseudo_max": 0.0011, "seconds": 4383}
MB-MEASURE-DONE
{"ckpt": "mb01_seed0_100.pt", "check_exact": ["2.7e-06", "1.0e-06"], "A_measured": [1.696, 0.01], "X": 15.94, "B_near_far": [0.0014, 0.0022], "B_diff_se": [-0.0009, 0.0004], "pseudo_max": 0.001, "seconds": 4382}
MB-MEASURE-DONE
```

**metrics.json:**
```json
["mb01_seed0_0", "mb01_seed0_100", "mb01_seed0_1500", "mb01_seed0_500", "mb01_seed0_5000", "mb01b_seed1_1500", "mb01b_seed1_5000", "mb01b_seed2_1500", "mb01b_seed2_5000"]```

**run-specific:**
MB-05: A_measured is compared with predictions.json (formed from MB-01/MB-01b rho_doc and MB-04 DEFF_seq before this run). B_near_far and B_diff_se feed the pooled FADES test. X must read ~16.

- **artifacts**: mb01_seed0_0 mb01_seed0_100 mb01_seed0_1500 mb01_seed0_500 mb01_seed0_5000 mb01b_seed1_1500 mb01b_seed1_5000 mb01b_seed2_1500 mb01b_seed2_5000 metrics.json  → gpu-out/mb-athena-combined
- **est. cost**: $0 (owned hardware)
