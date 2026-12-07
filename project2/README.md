# Mini-Project 2: PPO on Historical Market Data (BTC/USDT 1h, Binance spot)

**Notebook: `project2.ipynb`.** It contains the same code and runs top to bottom with the Final Checkpoints section
at the end. It uses the prepared data and the saved models, so it needs neither the network nor retraining. The scripts below produce the same results.

```
python download.py            # 1. download + clean -> data/btcusdt_1h.csv, data/config.json (already done; needs network)
python train.py               # 2. smoke test + 4 PPO runs -> models/ (already done; ~minutes on CPU)
python final_checkpoints.py   # 3. Final Checkpoints 1-4, results table, figures -> results/  (CPU, no download, no training)
```

Requirements: `numpy pandas matplotlib torch gymnasium==1.4.0 stable-baselines3` (exact versions in `models/train_config.json`).

| Path | Content |
|---|---|
| `project2.ipynb` | the whole project as one notebook, saved with outputs |
| `download.py` | Binance Public Data download (SHA-256 verified), cleaning, split boundaries |
| `trading.py` | segments, features, normalization, accounting (`rebalance`), `TradingEnv`, Cash / Buy & Hold / Momentum, backtest |
| `train.py` | PPO (stable-baselines3), entropy {0, 0.01} x seed {0, 1}, validation every 10,240 steps, best-checkpoint selection |
| `final_checkpoints.py` | Checkpoints 1–4 with PASS/FAIL, consolidated financial table, three figures |
| `data/` | prepared dataset, `config.json` (source, dates, cleaning rules, splits, SHA-256), raw monthly zips |
| `models/` | four selected checkpoints, `preprocessing.json` (shared frozen normalization), `train_config.json`, `history.json` |
| `results/` | `final_checkpoints.md`, `financial_results.csv`, `fig_*.png` |
