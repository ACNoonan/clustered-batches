# Run report — mb-athena-formula  (2026-10-03 02:53)
- **outcome** : SUCCESS ✅
- **where**   : ssh (default gpu) · queue 'ssh-athena': waited 357m12s · run phase 390m6s · total 749m14s
- **gates**   : smoke=passed · two-strikes attempt 1
- **resources**: host RAM 31GiB (28 avail) | GPU amdgpu 96GiB VRAM (0GiB used, GTT 15GiB);  | disk 434G avail
- **params**  : no training | MB-03b checkpoints seeds 2,3 x steps 1500,5000 | pool 119 authors / 952 books (Louis Tracy dropped: PG-19 id 41859 is 61% null bytes) | rho_doc all books x2 passes, rho_author all authors x4 passes, boot 2000 | K=3000 for S,DOC,AUTH,NEST,X | math-SDPA

**final signals from the log:**
```
{"ckpt": "seed2_ckpt_1500.pt", "rho_doc": 0.0655, "rho_author": 0.0291, "DOC_meas_pred": [1.436, 1.458], "AUTH_meas_pred": [1.179, 1.204], "NEST_meas_pred": [1.518, 1.546], "X_meas_pred": [8.021, 8.0], "pseudo": -0.0012, "seconds": 5840}
MB-MEASURE-DONE
{"ckpt": "seed3_ckpt_1500.pt", "rho_doc": 0.0712, "rho_author": 0.0285, "DOC_meas_pred": [1.458, 1.498], "AUTH_meas_pred": [1.179, 1.199], "NEST_meas_pred": [1.527, 1.555], "X_meas_pred": [8.008, 8.0], "pseudo": -0.0005, "seconds": 5837}
MB-MEASURE-DONE
GPU-JOB-DONE
```

**metrics.json:**
```json
["seed2_1500", "seed2_5000", "seed3_1500", "seed3_5000"]```

**run-specific:**
MB-03c: does 1 + 3 rho_doc + 12 rho_author predict the nested batch once rho is a population value and the corrupted book is gone? Each line shows measured vs predicted DEFF per arm; identical copies must read ~8.

- **artifacts**: metrics.json seed2_1500 seed2_5000 seed3_1500 seed3_5000  → gpu-out/mb-athena-formula
- **est. cost**: $0 (owned hardware)
