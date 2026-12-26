import numpy as np, torch, time, json
from mbde.model import GPT
from mbde.run_author import PG19, measured_var, rho_clusters
from mbde.run import device, deff
dev = device(); torch.manual_seed(0); model = GPT().to(dev); data = PG19(); rng = np.random.default_rng(1)
t = time.time()
ps = rho_clusters(model, data, rng, "pseudo", 64, 2000, dev)["all"]
print("pseudo sets", ps["sets"], "rho %+.4f" % ps["rho"], "ci", [round(x, 4) for x in ps["ci95"]], "se %.4f" % ps["se_boot"], "per set", [round(x, 4) for x in ps["rho_per_set"]], "%.0fs" % (time.time() - t), flush=True)
vS = measured_var(model, data, rng, data.arm_S, 300, dev)
vX = measured_var(model, data, rng, data.arm_X, 300, dev)
d = deff(vX[0], vS[0], vX[1], vS[1])
print("X DEFF %.3f  block se %.3f" % (d["deff"], d["block_se"]), "%.0fs" % (time.time() - t), flush=True)
