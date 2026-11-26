"""Copy a trained running policy into the network that also sees jump_obs.

    uv run --frozen scripts/warm_start_jump.py --src_run Nov23_21-23-18_
    uv run --frozen scripts/train.py --task go2trot --resume \
        --load_run warmstart_jump --checkpoint 0 ...

For the true-velocity baseline add --experiment go2trot_truevel.
"""

import argparse
import os

import torch

from gym import GYM_ROOT_DIR

N_NEW = 3  # jump_obs: countdown, in-window flag, window progress
OLD_OBS = 141  # actor/estimator observations before jump_obs
OLD_CRITIC = 81  # critic observations before jump_obs


def widen(state, prefix, at):
    """Insert N_NEW zero-weight inputs at column `at` of the first layer."""
    w = state[f"{prefix}NN.0.weight"]
    state[f"{prefix}NN.0.weight"] = torch.cat(
        (w[:, :at], torch.zeros(w.shape[0], N_NEW), w[:, at:]), dim=1
    )
    if f"{prefix}obs_rms.running_mean" in state:  # new inputs: mean 0, var 1
        for key, fill in (("running_mean", 0.0), ("running_var", 1.0)):
            v = state[f"{prefix}obs_rms.{key}"]
            state[f"{prefix}obs_rms.{key}"] = torch.cat(
                (v[:at], torch.full((N_NEW,), fill), v[at:])
            )


def fresh_optimizer(opt_state):
    """Adam moments no longer match the widened layer: start them at zero."""
    return {"state": {}, "param_groups": opt_state["param_groups"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src_experiment", default="go2trot")
    p.add_argument("--src_run", default="Nov23_21-23-18_")
    p.add_argument("--src_checkpoint", type=int, default=750)
    p.add_argument("--experiment", default="go2trot", help="where train.py will look")
    p.add_argument("--out_run", default="warmstart_jump")
    a = p.parse_args()

    src = os.path.join(GYM_ROOT_DIR, "logs", a.src_experiment, a.src_run)
    model = torch.load(os.path.join(src, f"model_{a.src_checkpoint}.pt"),
                       map_location="cpu", weights_only=True)
    est = torch.load(os.path.join(src, f"estimator_{a.src_checkpoint}.pt"),
                     map_location="cpu", weights_only=True)
    assert model["actor_state_dict"]["NN.0.weight"].shape[1] == OLD_OBS + 11, \
        "source run already has jump_obs (or is a different network)"

    # Actor input = [141 obs | jump_obs | 11 estimates]; critic = [81 | jump_obs]
    widen(model["actor_state_dict"], "", OLD_OBS)
    widen(model["critic_state_dict"], "", OLD_CRITIC)
    widen(est["state_estimator_state_dict"], "", OLD_OBS)
    for key in ("optimizer_state_dict", "critic_optimizer_state_dict"):
        model[key] = fresh_optimizer(model[key])
    est["optimizer_state_dict"] = fresh_optimizer(est["optimizer_state_dict"])
    model["iter"] = est["iter"] = 0

    out = os.path.join(GYM_ROOT_DIR, "logs", a.experiment, a.out_run)
    os.makedirs(out, exist_ok=True)
    torch.save(model, os.path.join(out, "model_0.pt"))
    torch.save(est, os.path.join(out, "estimator_0.pt"))
    print(f"saved {out} (from {a.src_run} model_{a.src_checkpoint})")


if __name__ == "__main__":
    main()