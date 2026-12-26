# Run report — mb-athena-tokcheck  (2026-10-03 17:04)
- **outcome** : SUCCESS ✅
- **where**   : ssh (default gpu) · queue 'ssh-athena': waited 51m12s · run phase 6m14s · total 59m22s
- **gates**   : smoke=passed · two-strikes attempt 1
- **resources**: host RAM 31GiB (28 avail) | GPU amdgpu 96GiB VRAM (0GiB used, GTT 15GiB);  | disk 433G avail
- **params**  : controls only | MB-02c seed2 step5000 checkpoint | n_seq 256 -> 64 random groups x 32 positions | K=600 | windows 16,64,127 | math-SDPA

**final signals from the log:**
```
{"check_exact": {"per_token_vs_seq": 3.7887339973715974e-06, "ind_vs_seq": 1.7561982525773625e-06}}
{"pseudo_rho_bins": [-0.0003, -0.0035, -0.0006, -0.0008, 0.0001, 0.0022, 0.0008, 0.001, -0.0002, -0.0009, -0.0008, 0.0002, 0.0001, 0.0003], "pseudo_se_bins": [0.0018, 0.0014, 0.0018, 0.0016, 0.0013, 0.0011, 0.0009, 0.0008, 0.0006, 0.0005, 0.0003, 0.0003, 0.0002, 0.0002], "X": [16.334, 0.288], "seconds": 334}
MB-MEASURE-DONE
GPU-JOB-DONE
```

**metrics.json:**
```json
{"done":1}
```

**run-specific:**
MB-04 pre-lock check. Sets the random-groups threshold and the identical-copies band from measured noise, before MB-04's card is locked.

- **artifacts**: metrics.json precheck  → gpu-out/mb-athena-tokcheck
- **est. cost**: $0 (owned hardware)
