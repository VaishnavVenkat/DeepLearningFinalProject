"""Phase 1 check: do two identical short training runs give identical weights on this machine?

Writes results/reproducibility_check.json. Uses the real carpet data, 3 epochs, vae_1, seed 0.
"""
import json, sys, tempfile
from pathlib import Path
import torch
from mvtec_vae.config import TrainingConfig, resolve_paths
from mvtec_vae.training import train
from mvtec_vae.utils import available_devices

paths = resolve_paths()
cfg = TrainingConfig(epochs=3, warmup_epochs=2, patience=5, checkpoint_selection="post_warmup", free_bits=0.1)
out = {"torch": torch.__version__, "devices_tested": {}}
for dev in [d for d in available_devices() if d in ("cpu", "mps")]:
    states, hist = [], []
    with tempfile.TemporaryDirectory() as t:
        for name in ("a", "b"):
            train("vae_1", 0, paths.category_root("carpet"), paths.manifest("carpet"), Path(t) / name, cfg, device=dev)
            states.append(torch.load(Path(t) / name / "vae_1_seed0/best.pt", weights_only=True)["model_state"])
            hist.append(json.loads((Path(t) / name / "vae_1_seed0/history.json").read_text()))
    maxdiff = max((states[0][k].float() - states[1][k].float()).abs().max().item() for k in states[0])
    out["devices_tested"][dev] = {"weights_bit_identical": all(torch.equal(states[0][k], states[1][k]) for k in states[0]),
        "max_abs_weight_diff": maxdiff,
        "history_identical": hist[0] == hist[1],
        "max_val_mse_diff": max(abs(a["validation_reconstruction_mse"] - b["validation_reconstruction_mse"]) for a, b in zip(*hist))}
Path("results/reproducibility_check.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
