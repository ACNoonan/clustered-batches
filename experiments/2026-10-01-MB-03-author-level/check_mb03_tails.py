import numpy as np, torch, json
from mbde.model import GPT
from mbde.run_author import PG19, rho_clusters
from mbde.grads import per_example_grads
from mbde.run import device
dev = device(); torch.manual_seed(0); model = GPT().to(dev); data = PG19(); rng = np.random.default_rng(11)
ps = rho_clusters(model, data, rng, "pseudo", 300, 500, dev)["all"]   # 20 sets of 15
r = np.array(ps["rho_per_set"])
print("20 sets: mean %+.4f  se_of_mean %.4f  sd_per_set %.4f" % (r.mean(), r.std(ddof=1) / np.sqrt(len(r)), r.std(ddof=1)), flush=True)
norms = []
rows = rng.choice(data.held_idx, 512)
for i in range(0, 512, 8):
    g = per_example_grads(model, data.tensor(rows[i:i + 8], dev))
    n2 = (g["embed"].float().pow(2).sum(1) + g["blocks"].float().pow(2).sum(1)).cpu().numpy()
    norms.extend(n2.tolist())
n2 = np.array(norms)
q = np.percentile(n2, [50, 90, 99, 100])
print("per-chunk |g|^2 quantiles 50/90/99/max: %.3g %.3g %.3g %.3g ; max/median %.1f ; top-5 share of sum %.3f" % (*q, q[3] / q[0], np.sort(n2)[-5:].sum() / n2.sum()), flush=True)
top = rows[np.argsort(n2)[-3:]]
import tiktoken; enc = tiktoken.get_encoding("gpt2")
for t in top:
    print("TOP:", repr(enc.decode(data.chunks[t].tolist())[:160]))
