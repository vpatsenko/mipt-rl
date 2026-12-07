# Final Checkpoints — Mini-Project 2 (PPO on BTC/USDT 1h)

### Checkpoint 1: Data

| Check | Actual | Expected | Status |
|---|---|---|---|
| Data coverage and split | 24 months; hours 10512/3504/3504 = 60.0%/20.0%/20.0% | >= 24 consecutive months; chronological 60/20/20 | PASS |
| Usable contiguous data | train longest segment 10490 transitions; val 3503; test 3503 (history 21 candles each) | train >= 256; val, test >= 256 | PASS |
| Duplicate timestamps after cleaning | 0 | 0 | PASS |
| Invalid OHLCV rows or NaN/Inf after cleaning | 0 | 0 | PASS |
| Overlapping trading intervals between splits | 0 | 0 | PASS |
| Trading intervals outside their split | 0 | 0 | PASS |
| Unhandled time gaps within episodes / evaluation segments | 0 | 0 | PASS |
| Feature normalization | train-only fit; saved == refit == refit with val/test destroyed | fitted on train only, frozen | PASS |
| Prepared file SHA-256 matches config | c06c64cd1546f209... | c06c64cd1546f209... | PASS |

### Checkpoint 1: split diagnostics (excluded rows in cleaning: 0)

| Split | Date range [start, end) | Usable rows | Missing hours | Contiguous segments | Selected evaluation dates | Trading transitions | Fraction of split used |
|---|---|---|---|---|---|---|---|
| train | 2024-11-01 00:00 – 2026-01-13 00:00 UTC | 10512 | 0 | 1 | random 256-step episodes | 10490 | 99.80% |
| validation | 2026-01-13 00:00 – 2026-06-08 00:00 UTC | 3504 | 0 | 1 | 2026-01-13 00:00 – 2026-06-07 23:00 UTC | 3503 | 100.00% |
| test | 2026-06-08 00:00 – 2026-11-01 00:00 UTC | 3504 | 0 | 1 | 2026-06-08 00:00 – 2026-10-31 23:00 UTC | 3503 | 100.00% |

### Checkpoint 2: numerical accounting tests (same `rebalance` used by TradingEnv.step)

| Test | Final capital | Total turnover | Total costs | Expected (capital / turnover / costs) | Status |
|---|---|---|---|---|---|
| Cash | 1.00000000000 | 0.00000000000 | 0.00000000000 | 1.00000000000 / 0.00000000000 / 0.00000000000 | PASS |
| Buy & Hold, rising price | 1.09890000000 | 1.00000000000 | 0.00100000000 | 1.09890000000 / 1.00000000000 / 0.00100000000 | PASS |
| Buy & Hold, falling price | 0.89910000000 | 1.00000000000 | 0.00100000000 | 0.89910000000 / 1.00000000000 / 0.00100000000 | PASS |
| Rebalancing at a constant price | 0.99800124975 | 2.00000000000 | 0.00199875025 | 0.99800124975 / 2.00000000000 / 0.00199875025 | PASS |
| Drift in the actual asset weight | 1.04945001250 | 0.52380952381 | 0.00052498750 | 1.04945001250 / 0.52380952381 / 0.00052498750 | PASS |
| Total |  |  |  | 5/5 tests passed | 5/5 PASS |

### Checkpoint 2: look-ahead leakage

| Test | Max abs obs difference | Expected | Status |
|---|---|---|---|
| Change all candles after k (2026-01-17 04:00), O_k kept | 0 | <= 1e-6 | PASS |
| Change high/low/close/volume of unfinished candle k | 0 | <= 1e-6 | PASS |

### Checkpoint 3: training

| Run | Entropy coef | Seed | Training transitions | Validation evals | Budget & eval steps | No NaN/Inf, valid probs | Actor max |Δθ| | Actor updated | Selected step | Selected val log return | Selected checkpoint (incl. reload) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ppo_ent0_seed0 | 0 | 0 | 51200 | 5 | PASS | PASS | 0.221 | PASS | 20480 | -1.14206 | PASS |
| ppo_ent0_seed1 | 0 | 1 | 51200 | 5 | PASS | PASS | 0.239 | PASS | 10240 | -1.12191 | PASS |
| ppo_ent0.01_seed0 | 0.01 | 0 | 51200 | 5 | PASS | PASS | 0.187 | PASS | 51200 | -1.02259 | PASS |
| ppo_ent0.01_seed1 | 0.01 | 1 | 51200 | 5 | PASS | PASS | 0.209 | PASS | 10240 | -1.10088 | PASS |

### Checkpoint 3: variants

| Check | Actual | Expected | Status |
|---|---|---|---|
| PPO variants and seeds | [(0.0, 0), (0.0, 1), (0.01, 0), (0.01, 1)] | [(0,0),(0,1),(0.01,0),(0.01,1)] | PASS |

### Checkpoint 4: backtest validation

| Check | Actual | Expected | Status |
|---|---|---|---|
| Cash | W_T=1.0000000000, ret=0, MDD=0, turnover=0, costs=0 | 1, 0, 0, 0, 0 | PASS |
| Buy & Hold | W_T=1.2232433802, turnover=1.0000000000, costs=0.0010000000 | W_T=(1-c)O_last/O_first=1.2232433802, 1, 0.001 | PASS |
| Portfolio accounting (all methods) | Cash:ok, Buy & Hold:ok, Momentum:ok, ppo_ent0_seed0:ok, ppo_ent0_seed1:ok, ppo_ent0.01_seed0:ok, ppo_ent0.01_seed1:ok | Σ log rewards = log(W_T/W_0); W>0; w∈[0,1]; costs>=0; finite | PASS |
| Fair evaluation | all 7 methods: 2026-06-08 00:00 – 2026-10-31 23:00 UTC, 3503 transitions; model params unchanged: True | same dates & transitions; no updates on test | PASS |

### Financial results on test (2026-06-08 00:00 – 2026-10-31 23:00 UTC, 3503 transitions, c = 0.001)

| Method | Final capital | Return % | Max drawdown % | Total turnover | Total costs | PPO − B&H (pp) |
|---|---|---|---|---|---|---|
| Cash | 1 | 0 | 0 | 0 | 0 | — |
| Buy & Hold | 1.2232434 | 22.324338 | 13.375186 | 1 | 0.001 | — |
| Momentum | 0.54241739 | -45.758261 | 46.034719 | 551 | 0.40618637 | — |
| ppo_ent0_seed0 | 0.54412585 | -45.587415 | 47.721456 | 782.08823 | 0.61610615 | -67.911753 |
| ppo_ent0_seed1 | 0.55217502 | -44.782498 | 45.09346 | 634.81015 | 0.47183463 | -67.106836 |
| ppo_ent0.01_seed0 | 0.53585892 | -46.414108 | 46.919538 | 635.18898 | 0.46979362 | -68.738446 |
| ppo_ent0.01_seed1 | 0.55631224 | -44.368776 | 44.576423 | 656.77451 | 0.48307335 | -66.693114 |
| mean ppo_ent0 (2 seeds) | 0.54815044 | -45.184956 | 46.407458 | 708.44919 | 0.54397039 | -67.509294 |
| mean ppo_ent0.01 (2 seeds) | 0.54608558 | -45.391442 | 45.74798 | 645.98175 | 0.47643348 | -67.71578 |

Figures: fig_validation_curves.png, fig_test_equity.png, fig_test_price_weight.png
