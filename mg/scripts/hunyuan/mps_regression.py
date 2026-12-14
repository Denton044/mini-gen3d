"""MPS scheduler regression check for the paladin face study.

1. Raw reproducer: MPS tensor / 0-dim CPU view (sig[1]) vs the CPU answer. May fail on torch 2.11 (that is the bug).
2. Patched path: the scheduler configured exactly as hy3dgen's Multiview_Diffusion_Net does on MPS
   (EulerAncestral from the paint-v2-0 config, trailing spacing, _keep_scheduler_sigmas_on_device), set_timesteps
   called twice, then several non-initial scale_model_input + step outputs compared against a CPU scheduler on
   identical materialized inputs. Must pass before any fresh paint inference.

Usage: <hunyuan venv python> mps_regression.py OUT.json
"""
import glob
import json
import os
import sys
from pathlib import Path

import torch

HY = Path(os.environ.get("MG_HUNYUAN", Path.home() / "personal/gen3d/hunyuan3d-mlx"))  # set by mg (config tools.hunyuan)
sys.path.insert(0, str(HY))
from diffusers import DDIMScheduler, EulerAncestralDiscreteScheduler  # noqa: E402
import diffusers.schedulers.scheduling_euler_ancestral_discrete as EM  # noqa: E402
from hy3dgen.texgen.utils import multiview_utils as MU  # noqa: E402

ATOL, RTOL = 1e-3, 1e-3  # fp32 math on both devices; observed bug errors are O(1e2)
out = {"torch": torch.__version__, "tolerance": {"atol": ATOL, "rtol": RTOL}, "patched_module": MU.__file__}

# 1. raw reproducer
sig = torch.tensor([4096.0, 63.552, 29.043])
a = torch.full((4,), 100.0, device="mps")
raw = (a / sig[1]).cpu()[0].item()
out["raw_reproducer"] = {"mps": raw, "cpu": 100.0 / 63.552,
                         "pass": abs(raw - 100.0 / 63.552) < 1e-3}

# 2. patched scheduler vs CPU scheduler
ckpt = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--tencent--Hunyuan3D-2/snapshots/*/hunyuan3d-paint-v2-0"))[0]
base = DDIMScheduler.from_pretrained(ckpt, subfolder="scheduler")


def make(dev):
    s = EulerAncestralDiscreteScheduler.from_config(base.config, timestep_spacing="trailing")
    if dev == "mps":
        MU._keep_scheduler_sigmas_on_device(s, "mps")
    return s


g = torch.Generator("cpu").manual_seed(0)
lat0 = torch.randn(6, 4, 64, 64, generator=g)
vs = [torch.randn(6, 4, 64, 64, generator=g) * 0.7 for _ in range(8)]
ns = [torch.randn(6, 4, 64, 64, generator=g) for _ in range(8)]


def run(dev):
    s = make(dev)
    s.set_timesteps(30, device=dev)   # called twice, as the pipeline may
    s.set_timesteps(30, device=dev)
    it = iter(ns)
    EM.randn_tensor = lambda shape, dtype=None, device=None, generator=None: next(it).to(device=device, dtype=dtype)
    lat = lat0.to(dev) * s.init_noise_sigma  # latents live on the device first, as in prepare_latents
    scaled, prev = [], []
    for i, t in enumerate(s.timesteps[:8]):
        scaled.append(s.scale_model_input(lat.clone(), t).float().cpu())
        lat = s.step(vs[i].to(dev), t, lat, return_dict=False)[0]
        prev.append(lat.float().cpu())
    return s, scaled, prev


_, cs, cp = run("cpu")
sm, ms, mp = run("mps")
steps = []
ok = True
for i in range(8):
    e_in = (cs[i] - ms[i]).abs().max().item()
    e_out = (cp[i] - mp[i]).abs().max().item()
    p = torch.allclose(cs[i], ms[i], atol=ATOL, rtol=RTOL) and torch.allclose(cp[i], mp[i], atol=ATOL, rtol=RTOL * 10)
    ok &= p
    steps.append({"step": i, "max_abs_err_scale_model_input": e_in, "max_abs_err_step_out": e_out,
                  "cpu_out_std": cp[i].std().item(), "mps_out_std": mp[i].std().item(), "pass": p})
out["patched_scheduler"] = {"sigmas_device": str(sm.sigmas.device), "steps": steps, "pass": ok}
out["pass"] = ok
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
print(json.dumps({"raw_reproducer_pass": out["raw_reproducer"]["pass"], "patched_pass": ok,
                  "sigmas_device": str(sm.sigmas.device),
                  "max_err": max(s["max_abs_err_step_out"] for s in steps)}))
