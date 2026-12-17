# LLM-Assisted Quant Research and Paper-Trading System

An end-to-end Python system for testing whether large language models can turn financial news into a tradable signal. It does this without letting the model place trades or leak future information into backtests.

It covers the whole loop: data ingestion, feature engineering, an event-driven backtester, an LLM news-scoring pipeline with leakage controls, pre-registered out-of-sample evaluation, a deterministic risk layer, and an automated **paper-trading** runner on Alpaca.

> **Disclaimer:** This is a personal research and engineering project. It is not investment advice. It trades only in paper (simulated) accounts and refuses to create a live-trading client. No market data, news text, or account data is included in this repository.

## Highlights

| Area | What it shows | Where to look |
|---|---|---|
| **LLM pipeline** | Converts news articles into structured features (event type, sentiment, severity) with OpenAI or Anthropic models. It uses batch scoring, response caching, a hard USD spend cap, and per-call cost accounting. | `quant/llm/` |
| **Leakage control** | Anonymizes companies, tickers, people, and dates before scoring, so the model cannot recognize a historical event and "remember" how the stock moved. | `quant/llm/anonymize.py` |
| **LLM evaluation** | Checks scorer consistency against a fixed reference sample, scores signal quality with rank IC and Brier score, and holds out an untouched post-training-cutoff period. | `quant/llm/calibrate.py`, `kalshi/llm_eval.py` |
| **Backtesting** | Simulates next-open execution with costs, slippage, and borrow fees. The test suite uses hand-computed cases, and the engine was cross-checked against an independent simulator. | `quant/backtest/` |
| **Risk and execution** | A deterministic risk layer with veto power covers daily-loss halts, drawdown circuit breakers, position, sector, and leverage limits, and duplicate-order guards. Execution uses limit orders and supports extended hours. | `quant/risk/limits.py`, `quant/execution/` |
| **Operations** | A scheduler runs health checks, daily reports, one-command flatten and halt, and Docker deployment. | `quant/live/`, `Dockerfile` |
| **Testing** | 480+ pytest cases, including no-lookahead tests that truncate future data and assert past decisions do not change. | `tests/` |

## Architecture

```
 Data layer        prices (yfinance/Alpaca) · FRED macro with release-lag guards · SEC fundamentals · earnings · news
      │
 Understanding     LLM scorers turn anonymized news into structured features (never trade decisions)
      │
 Features/Models   price, fundamental and news features → strategies (trend, regime, earnings drift, stock selection)
      │
 Backtest/Research event-driven backtester · train / validation / test splits · pre-registered hypotheses
      │
 Risk (veto)       deterministic limits and circuit breakers; no LLM in this layer
      │
 Execution         Alpaca paper broker · limit orders · idempotent submission · scheduler · daily reports
```

**Design rule:** the LLM reads the world, statistics learn the relationship between features and returns, and deterministic code handles money and risk. The model never submits an order.

## Research methodology

- **Pre-registration:** each hypothesis, metric, and pass/fail threshold is written down before the test period is opened (`quant/research/*_prereg.md`).
- **Single-use holdout:** validation and test periods are opened once. Variants tried after seeing results are logged as new hypotheses, not adopted.
- **Clean LLM sample:** news signals are judged only on articles published after the model's training cutoff.
- **Honest accounting:** the number of configurations tried is recorded and used to raise significance thresholds.

## Selected results

| Experiment | Result |
|---|---|
| LLM daily news signal, S&P 500 (60,524 articles scored for $3.27) | Next-day rank IC −0.004 (t = −0.4) out of sample. **Rejected:** news is priced in by the next open. |
| LLM news signal, small and mid caps (76,022 articles) | No edge after costs. A mild post-news reversal was logged as a new hypothesis for forward testing. |
| LLM probabilities on prediction markets (2,060 events, 5,457 contracts) | Brier 0.202 for the model vs. 0.110 for market prices. The model added no information beyond price. **Rejected.** |
| Price and volume stock selection, S&P 500 | Single-factor |IC| < 0.016; costs exceed gross returns. **Rejected.** |

Negative results are kept on purpose. The main deliverable is the evaluation framework, which kept these ideas away from real money.

## Repository layout

```
quant/
  data/        ingestion, storage (Parquet/DuckDB), data-quality checks and repairs
  features/    price, fundamental and news features
  llm/         anonymization, LLM scorers (OpenAI/Anthropic), calibration, real-time scoring
  strategies/  trend, regime, earnings drift, stock selection
  backtest/    engine, metrics, baselines, reports
  portfolio/   strategy combination
  risk/        deterministic limits and circuit breakers
  execution/   Alpaca paper broker and order models
  live/        scheduler, health checks, daily reports, runner
  research/    pre-registered studies and their write-ups
kalshi/        prediction-market feasibility study (fees, pricing bias, LLM evaluation)
tests/         pytest suite
config/        settings.yaml (no secrets)
```

## Running locally

```bash
uv sync
cp .env.example .env          # add your own Alpaca paper / OpenAI / Anthropic keys
uv run python -m quant.data.pipeline                         # build the local data cache
uv run python -m quant.live.runner --dry-run --strategy demo # print orders without submitting
```

## Testing

```bash
uv run pytest -q
```

Tests that need the local data cache are skipped automatically when it is not present.

## Data and third-party services

This repository contains code only. Market data, news articles, and model outputs are not redistributed. If you rebuild the cache, you are responsible for following the terms of each provider (Alpaca, Yahoo Finance, FRED, SEC EDGAR, Kalshi, OpenAI, Anthropic). This project is not affiliated with any of them.

Some internal notes and code comments are in Chinese.

## License

MIT. See [LICENSE](LICENSE).
