"""Print the actor observation group exactly as the training env builds it.

For every term: function, scale, clip, history length, params and noise, so the
local sim's obs builder can be compared definition-by-definition instead of by
eyeballing one sample.
"""
import json

from mjlab.tasks.registry import load_env_cfg

TASK = "Mjlab-SingleLeg-Flat-XgoDuck"


def main():
    cfg = load_env_cfg(TASK, play=True)
    grp = cfg.observations["actor"]
    out = {"group": "actor", "history_length": getattr(grp, "history_length", None),
           "concatenate_terms": getattr(grp, "concatenate_terms", None), "terms": {}}
    for name, t in grp.terms.items():
        d = {"func": getattr(t.func, "__name__", str(t.func)),
             "scale": t.scale, "clip": list(t.clip) if t.clip is not None else None,
             "history_length": t.history_length,
             "params": {k: (v if isinstance(v, (int, float, str, bool, type(None)))
                            else str(v)) for k, v in (t.params or {}).items()}}
        noise = getattr(t, "noise", None)
        if noise is not None:
            d["noise"] = {k: getattr(noise, k, None) for k in
                          ("n_min", "n_max", "operation", "mean", "std")}
        out["terms"][name] = d
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
