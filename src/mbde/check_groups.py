"""MB-10 exactness checks for the parameter-group gradients (run in the athena smoke). Each can fail:
1 the tied wte gradient equals the original code's; 2 the forward-only output-head formula equals autograd;
3 the full-model rho rebuilt from the groups equals the original GramStats estimator on the same clusters."""
import numpy as np, torch
from .model import GPT
from .run import Data, device, M
from .grads import GramStats, per_example_grads
from .groups import GroupGram, SUBSETS, analytic_head_grad, group_names, per_example_group_grads, rho_of_subset, subset
dev=device(); data=Data(0); model=GPT().to(dev)
model.load_state_dict(torch.load(str(__import__('pathlib').Path(__file__).resolve().parents[2] / 'data/mb06_ckpts/mb02c_seed2_1500.pt'), map_location=dev))
rng=np.random.default_rng(9); held=data.pools["heldout"]; names=group_names(model)
arts=rng.choice(held, 6, replace=False)
gs=GramStats(6, M); gg=GroupGram(names, 6, M); e1=e2=0
for i,a in enumerate(arts):
    rows=rng.choice(data.by_article[a], M, replace=False); x=data.tensor(rows, dev)
    old=per_example_grads(model, x); new=per_example_group_grads(model, x)
    if i==0:
        e1=float((new["wte_tied"].float().cpu()-old["embed"][:, :new["wte_tied"].shape[1]].float().cpu()).norm()/old["embed"][:, :new["wte_tied"].shape[1]].float().cpu().norm())
        ah=analytic_head_grad(model, x[0]).reshape(-1).float().cpu(); e2=float((ah-new["wte_out"][0].float().cpu()).norm()/ah.norm())
    gs.add(old); gg.add(new)
r_old=gs.estimate("all", np.ones(6))[0]
G=sum(gg.gram[g] for g in subset(names,"all")); g2=sum(gg.g2[g] for g in subset(names,"all"))
r_new=rho_of_subset(G,g2,M)[0]
print(f"1 tied wte grad vs original embed-group wte part: rel err {e1:.1e}", "PASS" if e1<1e-5 else "FAIL")
print(f"2 analytic forward-only head grad vs autograd untied head: rel err {e2:.1e}", "PASS" if e2<1e-4 else "FAIL")
print(f"3 rho_all rebuilt from groups {r_new:.8f} vs GramStats {r_old:.8f}: diff {abs(r_new-r_old):.1e}", "PASS" if abs(r_new-r_old)<1e-6 else "FAIL")
print({k: round(rho_of_subset(sum(gg.gram[g] for g in subset(names,k)), sum(gg.g2[g] for g in subset(names,k)), M)[0],4) for k in SUBSETS})
