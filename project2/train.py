"""Smoke test + 4 full PPO runs (entropy coef {0, 0.01} x seed {0, 1}).

Usage: python train.py   (~ a few minutes on CPU)
Writes models/preprocessing.json, models/train_config.json, models/history.json, models/ppo_ent*_seed*.zip
"""
import json, platform

import gymnasium, numpy as np, pandas as pd, stable_baselines3, torch
from stable_baselines3 import PPO

from trading import (ROOT, PREPROC, TradingEnv, fit_normalization, load_data, longest, segments)

MODELS = ROOT / "models"
TOTAL, ROLLOUT, EVAL_EVERY = 51_200, 2_048, 10_240
REWARD_SCALE = 100.0
ENT_COEFS, SEEDS = (0.0, 0.01), (0, 1)
PPO_KW = dict(n_steps=ROLLOUT, batch_size=64, n_epochs=10, learning_rate=3e-4, gamma=0.99, gae_lambda=0.95,
              clip_range=0.2, policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]), activation_fn=torch.nn.Tanh),
              device="cpu", verbose=0)


class LoggedPPO(PPO):
    """PPO that keeps the scalar training losses of every update."""

    def train(self):
        super().train()
        self.loss_log.append({k: float(v) for k, v in self.logger.name_to_value.items() if k.startswith("train/")})


def actor_params(model):
    p = model.policy
    return [t.detach().clone() for t in [*p.mlp_extractor.policy_net.parameters(), *p.action_net.parameters()]]


def evaluate(model, env):
    """Greedy pass over the whole validation segment; unscaled financial log return + probability diagnostics."""
    obs, _ = env.reset()
    total, done, all_obs = 0.0, False, []
    while not done:
        all_obs.append(obs)
        obs, _, done, _, info = env.step(int(model.predict(obs, deterministic=True)[0]))
        total += info["logret"]
    with torch.no_grad():
        probs = model.policy.get_distribution(torch.as_tensor(np.array(all_obs))).distribution.probs.numpy()
    params_finite = all(torch.isfinite(t).all().item() for t in model.policy.parameters())
    return {"val_log_return": total, "val_transitions": len(all_obs), "probs_finite": bool(np.isfinite(probs).all()),
            "probs_min": float(probs.min()), "probs_max": float(probs.max()),
            "probs_sum_max_dev": float(np.abs(probs.sum(1) - 1).max()), "params_finite": params_finite}


def run(df, norm, train_segs, val_seg, ent, seed):
    name = f"ppo_ent{ent:g}_seed{seed}"
    env = TradingEnv(df, norm, train_segs, reward_scale=REWARD_SCALE)
    val_env = TradingEnv(df, norm, [val_seg], episode_len=None)       # separate env: never touches training env
    model = LoggedPPO("MlpPolicy", env, ent_coef=ent, seed=seed, **PPO_KW)
    model.loss_log = []
    init = actor_params(model)
    evals, best = [], None
    for _ in range(TOTAL // EVAL_EVERY):                                # same model/optimizer/counter across calls
        model.learn(EVAL_EVERY, reset_num_timesteps=False)
        e = {"step": int(model.num_timesteps), **evaluate(model, val_env)}
        evals.append(e)
        print(f"{name}  step={e['step']:6d}  val_log_return={e['val_log_return']:+.5f}")
        if best is None or e["val_log_return"] > best["val_log_return"]:  # strict: earlier checkpoint wins ties
            best = e
            model.save(MODELS / f"{name}.zip")
    diff = max((a - b).abs().max().item() for a, b in zip(actor_params(model), init))
    losses = model.loss_log
    return {"name": name, "ent_coef": ent, "seed": seed, "train_transitions": int(model.num_timesteps),
            "n_updates_rollouts": len(losses), "evals": evals, "selected_step": best["step"],
            "selected_val_log_return": best["val_log_return"], "actor_max_abs_diff_from_init": diff,
            "losses_finite": bool(all(np.isfinite(list(l.values())).all() for l in losses)), "losses": losses}


def smoke_test(df, norm, train_segs, val_seg):
    env = TradingEnv(df, norm, train_segs, reward_scale=REWARD_SCALE)
    m = PPO("MlpPolicy", env, seed=123, **{**PPO_KW, "n_steps": 256, "batch_size": 64, "n_epochs": 1})
    m.learn(512)
    e = evaluate(m, TradingEnv(df, norm, [val_seg], episode_len=None))
    assert np.isfinite(e["val_log_return"]) and e["probs_finite"], e
    print("smoke test ok:", {k: e[k] for k in ("val_log_return", "val_transitions")})


def main():
    MODELS.mkdir(exist_ok=True)
    df, cfg = load_data()
    norm = fit_normalization(df, cfg)
    PREPROC.write_text(json.dumps({"normalization": norm, "features": "20 close-to-close log returns of candles "
                                   "k-20..k-1 (standardised with ret_mean/ret_std), their population std "
                                   "(standardised with vol_mean/vol_std), actual asset weight at O_k (raw, [0,1])",
                                   "actions": {"0": 0.0, "1": 0.5, "2": 1.0}, "transaction_cost": 0.001}, indent=2))
    train_segs = segments(df, cfg, "train")
    val_seg = longest(segments(df, cfg, "validation"))
    (MODELS / "train_config.json").write_text(json.dumps({
        "algorithm": "stable-baselines3 PPO, MlpPolicy, 1 DummyVecEnv training env",
        "training_transitions_per_run": TOTAL, "evaluate_every": EVAL_EVERY, "reward_scale": REWARD_SCALE,
        "entropy_coefs": ENT_COEFS, "seeds": SEEDS,
        "ppo": {**{k: v for k, v in PPO_KW.items() if k != "policy_kwargs"},
                "net_arch": "pi [64, 64], vf [64, 64] (separate), Tanh",
                "sb3_defaults_used": {"vf_coef": 0.5, "max_grad_norm": 0.5, "normalize_advantage": True,
                                      "clip_range_vf": None, "ortho_init": True, "optimizer": "Adam (eps 1e-5)"}},
        "episode": "random 256-step episodes inside contiguous train segments, terminated=True on last step",
        "validation_segment": {"opening_indices": val_seg, "transitions": val_seg[1] - val_seg[0],
                               "start": str(df.time[val_seg[0]]), "final_valuation": str(df.time[val_seg[1]])},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "torch": torch.__version__, "gymnasium": gymnasium.__version__,
                     "stable_baselines3": stable_baselines3.__version__},
    }, indent=2))
    smoke_test(df, norm, train_segs, val_seg)
    history = [run(df, norm, train_segs, val_seg, ent, seed) for ent in ENT_COEFS for seed in SEEDS]
    (MODELS / "history.json").write_text(json.dumps(history, indent=1))


if __name__ == "__main__":
    main()
