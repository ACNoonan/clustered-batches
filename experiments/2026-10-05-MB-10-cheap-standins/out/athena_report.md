# Run report — mb-athena-groups  (2026-10-06 09:42)
- **outcome** : SUCCESS ✅
- **where**   : ssh (default gpu) · queue 'ssh-athena': waited 451m35s · run phase 27m42s · total 705m34s
- **gates**   : smoke=passed · two-strikes attempt 1
- **resources**: host RAM 31GiB (27 avail) | GPU amdgpu 96GiB VRAM (0GiB used, GTT 15GiB);  | disk 411G avail
- **params**  : no training | 15 checkpoints, 27 conditions (9 Wikipedia, 10 familiarity pools, 8 PG-19 doc/author) | 128 clusters x 8 chunks (PG-19: all 119 held-out authors) | 25 parameter groups (untied output head, tied sum) + 2 text-only | measurement seeds 201-215 | math-SDPA

**final signals from the log:**
```
{"ckpt": "seed3_ckpt_1500.pt", "corpus": "pg19", "conditions": ["pg19_DOC", "pg19_AUTH"], "seconds": 108}
MB-MEASURE-DONE
{"ckpt": "seed3_ckpt_5000.pt", "corpus": "pg19", "conditions": ["pg19_DOC", "pg19_AUTH"], "seconds": 108}
MB-MEASURE-DONE
GPU-JOB-DONE
```

**metrics.json:**
```json
{"npz": 27}```

**run-specific:**
MB-10: which cheap stand-in keeps a constant ratio to the full-model rho? metrics.json counts npz files (27 when whole). Analysis is offline (experiments/2026-10-05-MB-10-cheap-standins/analyze.py).

- **artifacts**: dose_mb02c_seed2_5000 dose_mb02c_seed3_5000 metrics.json pg19_seed2_ckpt_1500 pg19_seed2_ckpt_5000 pg19_seed3_ckpt_1500 pg19_seed3_ckpt_5000 wiki_mb01_seed0_0 wiki_mb01_seed0_100 wiki_mb01_seed0_1500 wiki_mb01_seed0_500 wiki_mb01_seed0_5000 wiki_mb01b_seed1_1500 wiki_mb01b_seed1_5000 wiki_mb01b_seed2_1500 wiki_mb01b_seed2_5000  → gpu-out/mb-athena-groups
- **est. cost**: $0 (owned hardware)
