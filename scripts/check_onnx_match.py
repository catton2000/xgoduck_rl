"""Compare the torch policy against the exported ONNX on identical observations."""
import argparse
from dataclasses import asdict

import numpy as np
import onnxruntime as ort
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from rsl_rl.runners import OnPolicyRunner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="Mjlab-SingleLeg-Flat-XgoDuck")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--num-envs", type=int, default=32)
    args = ap.parse_args()

    configure_torch_backends()
    cfg = load_env_cfg(args.task, play=True)
    cfg.scene.num_envs = args.num_envs
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    wrapped = RslRlVecEnvWrapper(env, clip_actions=load_rl_cfg(args.task).clip_actions)
    runner = (load_runner_cls(args.task) or OnPolicyRunner)(
        wrapped, asdict(load_rl_cfg(args.task)), device="cuda:0")
    runner.load(args.checkpoint, map_location="cuda:0")
    policy = runner.get_inference_policy(device="cuda:0")

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name

    obs, _ = wrapped.reset()
    obs = obs if not isinstance(obs, tuple) else obs[0]
    worst, rows = 0.0, []
    for _ in range(50):
        with torch.no_grad():
            a_t = policy(obs)
        ks = list(obs.keys()) if hasattr(obs, "keys") else []
        if rows == []:
            print("obs type:", type(obs).__name__, "keys:", ks)
            for k in ks:
                v = obs[k]
                print("   ", k, type(v).__name__, tuple(v.shape) if hasattr(v, "shape") else "")
        if ks:
            grab = "policy" if "policy" in ks else None
            if grab is None:
                for k in ks:
                    if tuple(obs[k].shape)[-1] == 61:
                        grab = k
                        break
            if grab is None:
                raise SystemExit(f"no 61-dim obs group; keys={ks} shapes=" +
                                 str({k: tuple(obs[k].shape) for k in ks}))
            flat = obs[grab]
        else:
            flat = obs
        x = np.ascontiguousarray(flat.detach().cpu().numpy(), dtype=np.float32)
        a_on = np.concatenate([sess.run(None, {iname: x[i:i + 1]})[0]
                               for i in range(x.shape[0])], axis=0)
        a_o = torch.tensor(a_on, device=a_t.device)
        d = (a_t - a_o).abs()
        worst = max(worst, float(d.max()))
        rows.append((float(d.mean()), float(d.max()), float(a_t.abs().mean())))
        obs, _, _, _ = wrapped.step(a_t)
        obs = obs[0] if isinstance(obs, tuple) else obs

    r = np.array(rows)
    print(f"steps=50 envs={args.num_envs}")
    print(f"  action |torch| mean      : {r[:, 2].mean():.4f}")
    print(f"  |torch - onnx| mean      : {r[:, 0].mean():.2e}")
    print(f"  worst single element diff : {worst:.2e}")
    print("VERDICT:", "MATCH" if worst < 1e-3 else "MISMATCH")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
