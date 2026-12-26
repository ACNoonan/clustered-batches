# Run report — mb-athena-genmeasure  (2026-10-10 18:41)
- **outcome** : SUCCESS ✅
- **where**   : ssh (default gpu) · queue 'ssh-athena': waited 1811m36s · run phase 1407m40s · total 3222m58s
- **gates**   : smoke=passed · two-strikes attempt 2
- **resources**: host RAM 31GiB (28 avail) | GPU amdgpu 96GiB VRAM (0GiB used, GTT 15GiB);  | disk 334G avail
- **params**  : MB-07 part A, card locked 2026-10-07, no training | 8 generators + human, 984 held-out openings x 2 samples, each chunk screened alone, raw text and WikiText spacing | measuring model: 16M Wikipedia GPT, steps 1,500 and 5,000 of seeds 0, 1, 2 | 24 bootstrap blocks of 41 prompts, boot 2000, measurement seeds 1-6, one per checkpoint | variance arms: batches of 64, K = 600, one generator against generators drawn independently against identical copies | split-source control on llama31_8b | twins: crossed estimate without the 20 openings a training article shares (24 blocks of 40), WikiText spacing, step 5,000 | dose: qwen25_3b at T = 0.7 and 1.3 in qwen25_3b's place, WikiText spacing, step 5,000 | math-SDPA

**final signals from the log:**
```
{"stage": "anchor", "seconds": 4937}
{"stage": "variance", "seconds": 5607}
{"ckpt": "mb01b_seed2_1500.pt", "prompts_kept": 984, "rho_gen": 0.0158, "rho_gen_se": 0.0004, "rho_prompt": 0.0635, "shuffled": -0.0, "split_within_minus_between": [0.0004, -0.0003, 0.0015], "human": -0.0498, "anchor_h_o_minus_o_o": [0.0029, 0.0, 0.0058], "variance_n": 64, "one_meas_pred": [2.076, 1.994], "copies": 62.634}
MB-MEASURE-DONE
GPU-JOB-DONE
```

**metrics.json:**
```json
{
 "runs": 21,
 "human_chunks_unchanged_by_spacing": 952,
 "rho_gen": {
  "dose/norm_t07_mb01_seed0_5000": [
   0.009579235314095734,
   [
    0.009148723190408823,
    0.010029408494672102
   ],
   0.04974715987389422
  ],
  "dose/norm_t07_mb01b_seed1_5000": [
   0.009414479963225957,
   [
    0.008990386930706577,
    0.009814759787476247
   ],
   0.04971776685397879
  ],
  "dose/norm_t07_mb01b_seed2_5000": [
   0.009153377401062587,
   [
    0.008784514161657266,
    0.009566896323433634
   ],
   0.049066553008660654
  ],
  "dose/norm_t13_mb01_seed0_5000": [
   0.03831526786809887,
   [
    0.037078287034347686,
    0.039665363276638124
   ],
   0.036896884687652315
  ],
  "dose/norm_t13_mb01b_seed1_5000": [
   0.03792611098334504,
   [
    0.036604122562881446,
    0.03923827470576626
   ],
   0.036367210153263434
  ],
  "dose/norm_t13_mb01b_seed2_5000": [
   0.038777770170330225,
   [
    0.037425097393124454,
    0.040182942547261985
   ],
   0.0358747779535388
  ],
  "meas/norm_mb01_seed0_1500": [
   0.008487959912609542,
   [
    0.008012922831496974,
    0.00901970202202133
   ],
   0.05357933064672832
  ],
  "meas/norm_mb01_seed0_5000": [
   0.008531485949608985,
   [
    0.008123219367075406,
    0.008960909444058581
   ],
   0.04593726895000816
  ],
  "meas/norm_mb01b_seed1_1500": [
   0.00836971317443625,
   [
    0.007932423986508685,
    0.008788384886344997
   ],
   0.05501638143212893
  ],
  "meas/norm_mb01b_seed1_5000": [
   0.008471904865210473,
   [
    0.008068857416833438,
    0.008879771154998056
   ],
   0.046060801167057526
  ],
  "meas/norm_mb01b_seed2_1500": [
   0.009021281106084734,
   [
    0.008547163722904151,
    0.009583169635074667
   ],
   0.05376955398167957
  ],
  "meas/norm_mb01b_seed2_5000": [
   0.008209407085189928,
   [
    0.007877038509486055,
    0.008569629777323829
   ],
   0.045102448002206134
  ],
  "meas/raw_mb01_seed0_1500": [
   0.017258444857798278,
   [
    0.016200914012348463,
    0.018322205133394682
   ],
   0.06154080869814355
  ],
  "meas/raw_mb01_seed0_5000": [
   0.014174487850633893,
   [
    0.013439693404626949,
    0.01498129668302499
   ],
   0.05387586061878359
  ],
  "meas/raw_mb01b_seed1_1500": [
   0.017292283546831662,
   [
    0.01667514438818338,
    0.017914742042404123
   ],
   0.06606207845497025
  ],
  "meas/raw_mb01b_seed1_5000": [
   0.013849726911531104,
   [
    0.01287746201696985,
    0.014825793209748115
   ],
   0.05502305151985077
  ],
  "meas/raw_mb01b_seed2_1500": [
   0.015785489768925656,
   [
    0.014944373781470925,
    0.016629226630605457
   ],
   0.06353418928980652
  ],
  "meas/raw_mb01b_seed2_5000": [
   0.013343082386117413,
   [
    0.012812033834284935,
    0.01384231097600628
   ],
   0.054461894708328934
  ],
  "twins/norm_mb01_seed0_5000": [
   0.008534387837326443,
   [
    0.008139929746870108,
    0.008930352232896382
   ],
   0.04599508838351053
  ],
  "twins/norm_mb01b_seed1_5000": [
   0.008470400902630492,
   [
    0.00816191636313281,
    0.0088014194355218
   ],
   0.046046986102467255
  ],
  "twins/norm_mb01b_seed2_5000": [
   0.008213956080692695,
   [
    0.007887752204950239,
    0.008557906995277973
   ],
   0.04518178278021674
  ]
 }
}```

**run-specific:**
MB-07 part A. The gate is emit_mb07a.py: pooled rho_gen at step 5,000 on WikiText-spaced text, the variance ratio against 1 + 63 rho_gen within 10%, and the VOID controls (shuffled labels, split source, copies at 64, the human anchor). metrics.json counts result files (21 when whole). A finished run is skipped on a retry.

- **artifacts**: a_norm dose gen_metrics.json meas metrics.json twins  → gpu-out/mb-athena-genmeasure
- **est. cost**: $0 (owned hardware)
