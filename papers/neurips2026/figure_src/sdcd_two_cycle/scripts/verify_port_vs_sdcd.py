"""Check SDCDPowerIteration (this folder) against the real sdcd PowerIterationGradient + dag_reg_power_grad.
Feeds both the same sequence of 200 random-walk-perturbed two-cycle gate matrices (float64)."""
import sys, importlib.util, types, torch
sys.path.insert(0, "/tmp/claude-757400943/-home-local-ASURITE-hyan46-Causal-closure/4055dbca-6ed3-4d4d-8535-f176659f7568/scratchpad/sdcd_vs_smnc/two-cycle-dynamics/scripts")
S = "/tmp/claude-757400943/-home-local-ASURITE-hyan46-Causal-closure/4055dbca-6ed3-4d4d-8535-f176659f7568/scratchpad/adversarial_sdcd/math/sdcd_src"
# load sdcd/models/modules.py as a standalone module (avoids package __init__ side effects)
# stub parent packages so the relative import resolves without running sdcd/__init__.py
for name, path in (("sdcd", S + "/sdcd"), ("sdcd.models", S + "/sdcd/models")):
    pkg = types.ModuleType(name); pkg.__path__ = [path]; sys.modules[name] = pkg
spec = importlib.util.spec_from_file_location("sdcd.models.modules", S + "/sdcd/models/modules.py")
m = importlib.util.module_from_spec(spec); sys.modules["sdcd.models.modules"] = m; spec.loader.exec_module(m)
import two_cycle_sdcd_probe as port
torch.set_default_dtype(torch.float64)
p = port.build_problem(64, (8, 32), 0.8, 0.8, 0.2)
z = torch.logit(p.target).clone()
G0 = p.matrices(z, 1.0)[1]
ref = m.PowerIterationGradient(G0, 64, n_iter=15)
mine = port.SDCDPowerIteration(G0, 64, 15)
g = torch.Generator().manual_seed(0); maxd = 0.0; maxh = 0.0
for t in range(200):
    z = z - 0.05 * torch.rand(z.shape, generator=g)
    G = p.matrices(z, 1.0)[1].requires_grad_(True)
    gr_ref, A = ref.compute_gradient(G); h_ref = (gr_ref.detach() * A).sum()
    gr_me = mine.compute_gradient(G.detach()); h_me = (gr_me.detach() * G).sum()
    maxd = max(maxd, float((gr_ref - gr_me).abs().max())); maxh = max(maxh, abs(float(h_ref - h_me)))
print({"max_abs_grad_diff": maxd, "max_abs_penalty_diff": maxh})
