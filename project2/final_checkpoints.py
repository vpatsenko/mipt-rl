"""Final Checkpoints 1-4, consolidated results table and the three figures. No downloading, no training.

Usage: python final_checkpoints.py
Writes results/final_checkpoints.md, results/financial_results.csv, results/fig_*.png and prints the tables.
"""
import hashlib, json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from trading import (C, DATA, EP_LEN, HIST, ROOT, SPLITS, TradingEnv, backtest, buy_and_hold, cash,
                     fit_normalization, load_data, load_norm, longest, metrics, momentum, run_ids, sb3_policy,
                     segments, simulate, split_labels)

MODELS, OUT = ROOT / "models", ROOT / "results"
TOL = 1e-6
out_lines = []


def table(title, df):
    df = df.copy()
    cols = [str(c) for c in df.columns]
    rows = [[f"{v:.8g}" if isinstance(v, float) else str(v) for v in r] for r in df.itertuples(index=False)]
    md = [f"\n### {title}\n", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    out_lines.extend(md)
    print("\n".join(md))


def status(ok):
    return "PASS" if ok else "FAIL"


def checkpoint1(df, cfg):
    sha = hashlib.sha256(DATA.read_bytes()).hexdigest()
    lab, run = split_labels(df, cfg), run_ids(df)
    t = df.time
    segs = {s: segments(df, cfg, s) for s in SPLITS}
    sel = {"validation": longest(segs["validation"]), "test": longest(segs["test"])}
    hours = {s: int((pd.Timestamp(cfg["splits"][s][1]) - pd.Timestamp(cfg["splits"][s][0])) / pd.Timedelta(hours=1))
             for s in SPLITS}
    total = sum(hours.values())
    months = (pd.Timestamp(cfg["period"][1]).tz_localize(None).to_period("M") - pd.Timestamp(cfg["period"][0]).tz_localize(None).to_period("M")).n

    # trading intervals used: every training episode lies inside a train segment; val/test: the selected segment
    used = {"train": segs["train"], "validation": [sel["validation"]], "test": [sel["test"]]}
    intervals = {s: set(k for a, b in used[s] for k in range(a, b)) for s in SPLITS}  # interval k = [O_k, O_k+1]
    overlap = sum(len(intervals[x] & intervals[y]) for i, x in enumerate(SPLITS) for y in SPLITS[i + 1:])
    # every interval endpoint inside its own split
    outside = sum(int(lab[k] != i or lab[k + 1] != i) for i, s in enumerate(SPLITS) for k in intervals[s])
    # no gap inside any used segment including its feature history
    gaps = sum(int(run[a - HIST] != run[b]) for s in SPLITS for a, b in used[s])
    longest_train = max(b - a for a, b in segs["train"])

    norm_saved = load_norm()
    norm_refit = fit_normalization(df, cfg)
    # refit on a copy where everything after the train split is destroyed: must give identical statistics
    cut = df.copy()
    after = lab > 0
    cut.loc[after, ["open", "high", "low", "close"]] *= np.random.default_rng(0).uniform(0.5, 2.0, (after.sum(), 1))
    norm_cut = fit_normalization(cut, cfg)
    keys = ("ret_mean", "ret_std", "vol_mean", "vol_std")
    norm_ok = all(abs(norm_saved[k] - norm_refit[k]) <= 1e-12 and abs(norm_saved[k] - norm_cut[k]) <= 1e-12 for k in keys)

    v = df[["open", "high", "low", "close", "volume"]]
    invalid = int((~np.isfinite(v).all(axis=1) | (v[["open", "high", "low", "close"]] <= 0).any(axis=1) | (v.volume < 0)
                   | (df.low > np.minimum(df.open, df.close)) | (np.maximum(df.open, df.close) > df.high)).sum())
    dups = int(df.time.duplicated().sum())

    rows = [
        ["Data coverage and split",
         f"{months} months; hours {hours['train']}/{hours['validation']}/{hours['test']} = "
         + "/".join(f"{100 * hours[s] / total:.1f}%" for s in SPLITS),
         ">= 24 consecutive months; chronological 60/20/20",
         status(months >= 24 and all(abs(hours[s] / total - p) < 1e-3 for s, p in zip(SPLITS, (0.6, 0.2, 0.2)))
                and cfg["splits"]["train"][1] == cfg["splits"]["validation"][0]
                and cfg["splits"]["validation"][1] == cfg["splits"]["test"][0])],
        ["Usable contiguous data",
         f"train longest segment {longest_train} transitions; val {sel['validation'][1] - sel['validation'][0]}; "
         f"test {sel['test'][1] - sel['test'][0]} (history {HIST} candles each)",
         f"train >= {EP_LEN}; val, test >= {EP_LEN}",
         status(longest_train >= EP_LEN and all(sel[s][1] - sel[s][0] >= EP_LEN and sel[s][0] >= HIST for s in sel))],
        ["Duplicate timestamps after cleaning", dups, 0, status(dups == 0)],
        ["Invalid OHLCV rows or NaN/Inf after cleaning", invalid, 0, status(invalid == 0)],
        ["Overlapping trading intervals between splits", overlap, 0, status(overlap == 0)],
        ["Trading intervals outside their split", outside, 0, status(outside == 0)],
        ["Unhandled time gaps within episodes / evaluation segments", gaps, 0, status(gaps == 0)],
        ["Feature normalization", "train-only fit; saved == refit == refit with val/test destroyed" if norm_ok else "mismatch",
         "fitted on train only, frozen", status(norm_ok)],
        ["Prepared file SHA-256 matches config", sha[:16] + "...", cfg["prepared_sha256"][:16] + "...",
         status(sha == cfg["prepared_sha256"])],
    ]
    table("Checkpoint 1: Data", pd.DataFrame(rows, columns=["Check", "Actual", "Expected", "Status"]))

    diag = []
    for i, s in enumerate(SPLITS):
        m = lab == i
        a, b = pd.Timestamp(cfg["splits"][s][0]), pd.Timestamp(cfg["splits"][s][1])
        missing = hours[s] - int(m.sum())
        r = {"Split": s, "Date range [start, end)": f"{a:%Y-%m-%d %H:%M} – {b:%Y-%m-%d %H:%M} UTC",
             "Usable rows": int(m.sum()), "Missing hours": missing,
             "Contiguous segments": len(segs[s])}
        if s in sel:
            sa, sb = sel[s]
            r["Selected evaluation dates"] = f"{t[sa]:%Y-%m-%d %H:%M} – {t[sb]:%Y-%m-%d %H:%M} UTC"
            r["Trading transitions"] = sb - sa
            r["Fraction of split used"] = f"{100 * (sb - sa) / (hours[s] - 1):.2f}%"
        else:
            r["Selected evaluation dates"] = f"random {EP_LEN}-step episodes"
            r["Trading transitions"] = sum(b - a for a, b in segs[s])
            r["Fraction of split used"] = f"{100 * r['Trading transitions'] / (hours[s] - 1):.2f}%"
        diag.append(r)
    excl = cfg["cleaning_stats"]
    table("Checkpoint 1: split diagnostics (excluded rows in cleaning: "
          f"{excl['incomplete_or_bad_close_time'] + excl['duplicate_timestamps_removed'] + excl['invalid_rows_removed']})",
          pd.DataFrame(diag))
    return sel


def checkpoint2(df, cfg, norm, sel):
    tests = [("Cash", [100, 110], [0], 1.0, 0.0, 0.0),
             ("Buy & Hold, rising price", [100, 110], [1], 1.0989, 1.0, 0.001),
             ("Buy & Hold, falling price", [100, 90], [1], 0.8991, 1.0, 0.001),
             ("Rebalancing at a constant price", [100, 100, 100, 100], [1, 0.5, 0], 0.99800124975, 2.0, 0.00199875025),
             ("Drift in the actual asset weight", [100, 110, 110], [0.5, 0.5], 1.0494500125, 0.52380952381, 0.0005249875)]
    rows, passed = [], 0
    for name, o, w, eW, eT, eC in tests:
        W, T, Cc = simulate(np.array(o, float), w, C)
        ok = abs(W - eW) <= TOL and abs(T - eT) <= TOL and abs(Cc - eC) <= TOL
        passed += ok
        rows.append([name, f"{W:.11f}", f"{T:.11f}", f"{Cc:.11f}", f"{eW:.11f} / {eT:.11f} / {eC:.11f}", status(ok)])
    rows.append(["Total", "", "", "", "5/5 tests passed", f"{passed}/5 " + status(passed == 5)])
    table("Checkpoint 2: numerical accounting tests (same `rebalance` used by TradingEnv.step)",
          pd.DataFrame(rows, columns=["Test", "Final capital", "Total turnover", "Total costs",
                                      "Expected (capital / turnover / costs)", "Status"]))

    # look-ahead leakage: identical action history, modified future / unfinished candle to same observation at k
    a = sel["validation"][0]
    k = a + 100
    actions = np.random.default_rng(1).integers(0, 3, k - a)
    rng = np.random.default_rng(2)

    def obs_at(frame):
        env = TradingEnv(frame, norm, [(a, k + 1)], episode_len=None)
        env.reset()
        for act in actions:
            obs, *_ = env.step(act)
        assert env.k == k
        return obs

    base = obs_at(df)
    fut = df.copy()
    n_after = len(df) - k - 1
    fut.loc[k + 1:, ["open", "high", "low", "close", "volume"]] *= rng.uniform(0.5, 2.0, (n_after, 5))
    cur = df.copy()
    cur.loc[k, ["high", "low", "close", "volume"]] *= rng.uniform(0.5, 2.0, 4)
    d1, d2 = np.abs(obs_at(fut) - base).max(), np.abs(obs_at(cur) - base).max()
    table("Checkpoint 2: look-ahead leakage", pd.DataFrame([
        [f"Change all candles after k ({df.time[k]:%Y-%m-%d %H:%M}), O_k kept", f"{d1:.3g}", "<= 1e-6", status(d1 <= TOL)],
        ["Change high/low/close/volume of unfinished candle k", f"{d2:.3g}", "<= 1e-6", status(d2 <= TOL)],
    ], columns=["Test", "Max abs obs difference", "Expected", "Status"]))



def checkpoint3(history, df, norm, sel):
    val_env = TradingEnv(df, norm, [sel["validation"]], episode_len=None)
    rows = []
    expected_steps = [10_240, 20_480, 30_720, 40_960, 51_200]
    for h in history:
        steps = [e["step"] for e in h["evals"]]
        vals = [e["val_log_return"] for e in h["evals"]]
        best_i = int(np.argmax(vals))  # argmax returns the first (earliest) maximum
        stable = (h["losses_finite"] and all(e["params_finite"] and e["probs_finite"] and e["probs_min"] >= 0
                                               and e["probs_max"] <= 1 and e["probs_sum_max_dev"] <= TOL
                                               for e in h["evals"]))
        model = PPO.load(MODELS / f"{h['name']}.zip", device="cpu")
        bt = backtest(val_env, sb3_policy(model))
        reproduced = abs(bt["logret"].sum() - h["selected_val_log_return"]) <= TOL
        rows.append([h["name"], h["ent_coef"], h["seed"], h["train_transitions"], len(steps),
                     status(h["train_transitions"] == 51_200 and steps == expected_steps),
                     status(stable), f"{h['actor_max_abs_diff_from_init']:.3g}",
                     status(h["actor_max_abs_diff_from_init"] > 0),
                     h["selected_step"], f"{h['selected_val_log_return']:+.5f}",
                     status(h["selected_step"] == steps[best_i] and reproduced)])
    table("Checkpoint 3: training", pd.DataFrame(rows, columns=[
        "Run", "Entropy coef", "Seed", "Training transitions", "Validation evals", "Budget & eval steps",
        "No NaN/Inf, valid probs", "Actor max |Δθ|", "Actor updated", "Selected step", "Selected val log return",
        "Selected checkpoint (incl. reload)"]))
    combos = sorted((h["ent_coef"], h["seed"]) for h in history)
    table("Checkpoint 3: variants", pd.DataFrame([["PPO variants and seeds", str(combos),
                                                   "[(0,0),(0,1),(0.01,0),(0.01,1)]",
                                                   status(combos == [(0.0, 0), (0.0, 1), (0.01, 0), (0.01, 1)])]],
                                                 columns=["Check", "Actual", "Expected", "Status"]))



def checkpoint4(history, df, norm, sel):
    seg = sel["test"]
    env = TradingEnv(df, norm, [seg], episode_len=None)
    methods = {"Cash": cash, "Buy & Hold": buy_and_hold, "Momentum": momentum}
    models = {h["name"]: PPO.load(MODELS / f"{h['name']}.zip", device="cpu") for h in history}
    before = {n: torch.cat([p.flatten() for p in m.policy.parameters()]).clone() for n, m in models.items()}
    methods.update({n: sb3_policy(m) for n, m in models.items()})
    bts = {n: backtest(env, p) for n, p in methods.items()}
    unchanged = all(torch.equal(before[n], torch.cat([p.flatten() for p in m.policy.parameters()]))
                    for n, m in models.items())
    res = {n: metrics(b) for n, b in bts.items()}
    o = df.open.to_numpy()
    bh_expected = (1 - C) * o[seg[1]] / o[seg[0]]

    def acct_ok(b):
        W = b["W"]
        return (abs(b["logret"].sum() - np.log(W[-1] / W[0])) <= TOL and (W > 0).all()
                and (b["w"] >= -TOL).all() and (b["w"] <= 1 + TOL).all()
                and (b["w_minus"] >= -TOL).all() and (b["w_minus"] <= 1 + TOL).all() and (b["cost"] >= 0).all()
                and all(np.isfinite(b[x]).all() for x in ("W", "w", "w_minus", "cost", "turnover", "logret")))

    c, bh = res["Cash"], res["Buy & Hold"]
    same = len({(b["k"][0], b["k"][-1], len(b["k"])) for b in bts.values()}) == 1
    rows = [
        ["Cash", f"W_T={c['final_capital']:.10f}, ret={c['return_pct']:.3g}, MDD={c['max_drawdown_pct']:.3g}, "
                 f"turnover={c['turnover']:.3g}, costs={c['costs']:.3g}", "1, 0, 0, 0, 0",
         status(abs(c["final_capital"] - 1) <= TOL and all(abs(c[x]) <= TOL for x in
                                                            ("return_pct", "max_drawdown_pct", "turnover", "costs")))],
        ["Buy & Hold", f"W_T={bh['final_capital']:.10f}, turnover={bh['turnover']:.10f}, costs={bh['costs']:.10f}",
         f"W_T=(1-c)O_last/O_first={bh_expected:.10f}, 1, 0.001",
         status(abs(bh["final_capital"] / bh_expected - 1) <= TOL and abs(bh["turnover"] - 1) <= TOL
                and abs(bh["costs"] - C) <= TOL)],
        ["Portfolio accounting (all methods)",
         ", ".join(f"{n}:{'ok' if acct_ok(b) else 'BAD'}" for n, b in bts.items()),
         "Σ log rewards = log(W_T/W_0); W>0; w∈[0,1]; costs>=0; finite", status(all(acct_ok(b) for b in bts.values()))],
        ["Fair evaluation",
         f"all {len(bts)} methods: {df.time[seg[0]]:%Y-%m-%d %H:%M} – {df.time[seg[1]]:%Y-%m-%d %H:%M} UTC, "
         f"{seg[1] - seg[0]} transitions; model params unchanged: {unchanged}",
         "same dates & transitions; no updates on test", status(same and unchanged)],
    ]
    table("Checkpoint 4: backtest validation", pd.DataFrame(rows, columns=["Check", "Actual", "Expected", "Status"]))

    fin = pd.DataFrame([{"Method": n, "Final capital": r["final_capital"], "Return %": r["return_pct"],
                         "Max drawdown %": r["max_drawdown_pct"], "Total turnover": r["turnover"],
                         "Total costs": r["costs"],
                         "PPO − B&H (pp)": r["return_pct"] - bh["return_pct"] if n.startswith("ppo") else np.nan}
                        for n, r in res.items()])
    for ent in (0, 0.01):
        sub = fin[fin.Method.str.startswith(f"ppo_ent{ent:g}_")]
        fin.loc[len(fin)] = {"Method": f"mean ppo_ent{ent:g} (2 seeds)", **sub.drop(columns="Method").mean().to_dict()}
    fin.to_csv(OUT / "financial_results.csv", index=False)
    table(f"Financial results on test ({df.time[seg[0]]:%Y-%m-%d %H:%M} – {df.time[seg[1]]:%Y-%m-%d %H:%M} UTC, "
          f"{seg[1] - seg[0]} transitions, c = {C})", fin.fillna("—"))
    return bts


def figures(history, df, sel, bts):
    plt.figure(figsize=(8, 4.5))
    for h in history:
        plt.plot([e["step"] for e in h["evals"]], [e["val_log_return"] for e in h["evals"]], marker="o",
                 label=f"ent={h['ent_coef']:g}, seed={h['seed']}")
    plt.xlabel("training transitions"); plt.ylabel("validation log return"); plt.grid(alpha=.3); plt.legend()
    plt.title("Validation learning curves"); plt.tight_layout(); plt.savefig(OUT / "fig_validation_curves.png", dpi=130)

    a, b = sel["test"]
    times = df.time.iloc[a:b + 1].to_numpy()
    plt.figure(figsize=(10, 5))
    for n, bt in bts.items():
        plt.plot(times, bt["W"], label=n, lw=1)
    plt.ylabel("portfolio value (W_0 = 1)"); plt.grid(alpha=.3); plt.legend(fontsize=8)
    plt.title("Test equity curves"); plt.tight_layout(); plt.savefig(OUT / "fig_test_equity.png", dpi=130)

    bt = bts["ppo_ent0.01_seed0"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(times, df.open.iloc[a:b + 1], lw=.8); ax1.set_ylabel("BTC/USDT open"); ax1.grid(alpha=.3)
    ax2.step(times[:-1], bt["w"], where="post", lw=.8, color="tab:orange"); ax2.set_ylabel("target weight")
    ax2.set_ylim(-.05, 1.05); ax2.grid(alpha=.3)
    ax1.set_title("Test: asset price and target weight of PPO (entropy 0.01, seed 0)")
    fig.tight_layout(); fig.savefig(OUT / "fig_test_price_weight.png", dpi=130)


def main():
    OUT.mkdir(exist_ok=True)
    df, cfg = load_data()
    norm = load_norm()
    history = json.loads((MODELS / "history.json").read_text())
    out_lines.append("# Final Checkpoints — Mini-Project 2 (PPO on BTC/USDT 1h)")
    sel = checkpoint1(df, cfg)
    checkpoint2(df, cfg, norm, sel)
    checkpoint3(history, df, norm, sel)
    bts = checkpoint4(history, df, norm, sel)
    figures(history, df, sel, bts)
    out_lines.append("\nFigures: fig_validation_curves.png, fig_test_equity.png, fig_test_price_weight.png")
    (OUT / "final_checkpoints.md").write_text("\n".join(out_lines) + "\n")
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
