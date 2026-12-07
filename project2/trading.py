"""Data segments, features, portfolio accounting, TradingEnv, baselines and backtest."""
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "btcusdt_1h.csv"
CONFIG = ROOT / "data" / "config.json"
PREPROC = ROOT / "models" / "preprocessing.json"

C = 0.001                      # proportional transaction cost
N_RET = 20                     # returns in the observation
HIST = N_RET + 1               # completed candles needed before the decision candle
EP_LEN = 256                   # training episode length (transitions)
MOM = 10                       # momentum window
WEIGHTS = np.array([0.0, 0.5, 1.0])
SPLITS = ("train", "validation", "test")


# ---------------------------------------------------------------- data
def load_data(path=DATA, config=CONFIG):
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df.time, utc=True)
    cfg = json.loads(Path(config).read_text())
    return df, cfg


def split_labels(df, cfg):
    """Split index per row (0 train, 1 validation, 2 test, -1 outside)."""
    lab = np.full(len(df), -1)
    for i, s in enumerate(SPLITS):
        a, b = (pd.Timestamp(x) for x in cfg["splits"][s])
        lab[((df.time >= a) & (df.time < b)).to_numpy()] = i
    return lab


def run_ids(df):
    """Contiguous-run id per row: a new run starts after every missing hour."""
    gap = df.time.diff().ne(pd.Timedelta(hours=1)).to_numpy()
    return np.cumsum(gap)


def segments(df, cfg, split):
    """Maximal contiguous usable segments (a, b) of opening-price indices inside `split`.

    Transitions are a -> a+1 -> ... -> b (b - a of them). Every trading interval [O_k, O_{k+1}] lies in the
    split; feature history (HIST candles before a) may come from the previous split but never crosses a gap.
    """
    lab, run = split_labels(df, cfg), run_ids(df)
    i = SPLITS.index(split)
    n = len(df)
    k = np.arange(n - 1)
    ok = (k >= HIST) & (lab[k] == i) & (lab[k + 1] == i) & (run[k + 1] == run[k])
    ok &= run[np.maximum(k - HIST, 0)] == run[k]
    segs, start = [], None
    for j, good in enumerate(np.append(ok, False)):
        if good and start is None:
            start = j
        if not good and start is not None:
            segs.append((start, j))  # last trading step j-1, final valuation price index j
            start = None
    return segs


def longest(segs):
    """Longest segment; ties -> earliest (selected by length only, before looking at any results)."""
    return max(segs, key=lambda s: (s[1] - s[0], -s[0]))


# ---------------------------------------------------------------- features
def raw_returns(df):
    """r[j] = log(C_j / C_{j-1}); NaN at index 0 and right after a gap."""
    c = df.close.to_numpy(np.float64)
    r = np.full(len(c), np.nan)
    r[1:] = np.log(c[1:] / c[:-1])
    r[np.r_[True, df.time.diff().ne(pd.Timedelta(hours=1)).to_numpy()[1:]]] = np.nan
    return r


def window_features(df):
    """For every row k: the 20 returns of completed candles k-20..k-1 and their (population) std."""
    r = raw_returns(df)
    R = np.full((len(df), N_RET), np.nan)
    for k in range(N_RET, len(df)):
        R[k] = r[k - N_RET:k]
    return R, R.std(axis=1)


def fit_normalization(df, cfg):
    """Mean/std of returns and of the rolling std, using only data whose whole history lies in the train split."""
    lab = split_labels(df, cfg)
    r = raw_returns(df)
    tr = (lab == 0) & np.r_[False, lab[:-1] == 0] & np.isfinite(r)
    R, V = window_features(df)
    k = np.arange(len(df))
    vk = (lab == 0) & (lab[np.maximum(k - HIST, 0)] == 0) & (k >= HIST) & np.isfinite(V)
    return {"ret_mean": float(r[tr].mean()), "ret_std": float(r[tr].std()),
            "vol_mean": float(V[vk].mean()), "vol_std": float(V[vk].std()),
            "fitted_on": "train split only", "n_returns": int(tr.sum()), "n_windows": int(vk.sum())}


# ---------------------------------------------------------------- accounting
def rebalance(W, w_minus, w, o0, o1, c=C):
    """One step of the Mini-Project accounting. Returns (W_next, w_minus_next, cost, turnover)."""
    turnover = abs(w - w_minus)
    cost = W * c * turnover
    g = o1 / o0
    gross = (1.0 - w) + w * g
    return W * (1.0 - c * turnover) * gross, w * g / gross, cost, turnover


def simulate(opens, weights, c=C):
    """Accounting-only run used for the numerical tests (same `rebalance` as TradingEnv.step)."""
    W, wm, cost, turn = 1.0, 0.0, 0.0, 0.0
    for k, w in enumerate(weights):
        W, wm, ck, tk = rebalance(W, wm, w, opens[k], opens[k + 1], c)
        cost, turn = cost + ck, turn + tk
    return W, turn, cost


# ---------------------------------------------------------------- environment
class TradingEnv(gym.Env):
    """Cash + one asset, target weights {0, .5, 1}, rebalance at O_k, mark to O_{k+1}.

    segments: list of (a, b) opening-price index ranges.
    episode_len=EP_LEN -> random 256-step episodes inside segments (training);
    episode_len=None   -> one pass over segments[0] without resets (evaluation / backtest).
    """

    def __init__(self, df, norm, segs, episode_len=EP_LEN, reward_scale=1.0, c=C):
        super().__init__()
        self.o = df.open.to_numpy(np.float64)
        self.R, self.V = window_features(df)
        self.norm, self.segs, self.L, self.scale, self.c = norm, segs, episode_len, reward_scale, c
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (N_RET + 2,), np.float32)
        self.action_space = gym.spaces.Discrete(3)
        if episode_len is not None:
            self.starts = np.concatenate([np.arange(a, b - episode_len + 1) for a, b in segs if b - a >= episode_len])
            assert len(self.starts) > 0, "no segment supports a full episode"

    def obs(self):
        n = self.norm
        f = np.empty(N_RET + 2, np.float64)
        f[:N_RET] = (self.R[self.k] - n["ret_mean"]) / n["ret_std"]
        f[N_RET] = (self.V[self.k] - n["vol_mean"]) / n["vol_std"]
        f[N_RET + 1] = self.w_minus
        return f.astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.L is None:
            self.k, self.end = self.segs[0]
        else:
            self.k = int(self.starts[self.np_random.integers(len(self.starts))])
            self.end = self.k + self.L
        self.W, self.w_minus = 1.0, 0.0
        return self.obs(), {}

    def step(self, action):
        w = float(WEIGHTS[int(action)])
        k = self.k
        W1, wm1, cost, turnover = rebalance(self.W, self.w_minus, w, self.o[k], self.o[k + 1], self.c)
        logret = float(np.log(W1 / self.W))
        info = {"k": k, "w": w, "w_minus": self.w_minus, "cost": cost, "turnover": turnover, "W": W1, "logret": logret}
        self.W, self.w_minus, self.k = W1, wm1, k + 1
        terminated = self.k == self.end   # intrinsic finite horizon: zero bootstrap beyond the last step
        return self.obs(), self.scale * logret, terminated, False, info


# ---------------------------------------------------------------- policies and backtest
def cash(env, obs):
    return 0


def buy_and_hold(env, obs):
    return 2


def momentum(env, obs):
    # raw (un-normalised) returns: sign of the sum must not depend on centering
    return 2 if env.R[env.k][-MOM:].sum() > 0 else 0


def sb3_policy(model):
    def act(env, obs):
        return int(model.predict(obs, deterministic=True)[0])
    return act


def backtest(env, policy):
    """Sequential run over env.segs[0]; returns per-step arrays incl. W_0."""
    obs, _ = env.reset()
    rows, done = [], False
    while not done:
        obs, _, done, _, info = env.step(policy(env, obs))
        rows.append(info)
    h = pd.DataFrame(rows)
    W = np.r_[1.0, h.W.to_numpy()]
    return {"W": W, "w": h.w.to_numpy(), "w_minus": h.w_minus.to_numpy(), "cost": h.cost.to_numpy(),
            "turnover": h.turnover.to_numpy(), "logret": h.logret.to_numpy(), "k": h.k.to_numpy()}


def metrics(bt):
    W = bt["W"]
    return {"final_capital": W[-1], "return_pct": 100 * (W[-1] / W[0] - 1),
            "max_drawdown_pct": 100 * np.max(1 - W / np.maximum.accumulate(W)),
            "turnover": bt["turnover"].sum(), "costs": bt["cost"].sum(), "log_return": bt["logret"].sum()}


def load_norm():
    return json.loads(PREPROC.read_text())["normalization"]
