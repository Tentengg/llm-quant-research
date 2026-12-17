# 研究规范（所有研究代理必须遵守）

项目：美股全天候自动量化系统。在仓库根目录用 `uv run python ...` 运行。
总体设计见 `PLAN.md`。目标：收益尽量高、风险尽量低（最大化夏普，回撤 < 15%），暴跌期也要尽量赚钱。

## 1. 数据纪律（违反任何一条，结果作废）
- **设计和调参只能用 2019-12-31 及以前的数据**（开发期）。不准看 2020 年以后的任何回测结果来做决定。
- 配置定稿后，**只允许跑一次验证期（2020-01-01 – 2022-12-31）**。跑完不准再改参数。
- **绝对禁止使用 2023-01-01 以后的数据**（测试集，留到 P7）。构建信号前先把输入截断到 `quant.strategies.common.research_end()`（2022-12-31）。
- 记录你一共试了多少个配置（包括被否决的），在报告里如实写出。
- 每个信号在第 t 天只能用第 t 天收盘及以前的数据。用 `shift(-k)`、居中窗口、全样本统计量（全样本均值/分位数/标准化）都属于作弊。
  需要估计参数时，只用 ≤2019 的数据估计，或者用滚动/扩展窗口。
- 写一个"截断测试"：用截至某天 t 的数据算一遍、用全部（≤2022）数据算一遍，t 当天的仓位必须完全相同。参考 `tests/test_strategies.py`。

## 2. 可以用的工具（只读使用，不要修改这些共享模块）
- 行情面板：`from quant.backtest.data import load_panel, benchmark_returns`
  - `load_panel(tickers or None, kind="etf"|"stock")` → `Panel(open, close, close_raw, dollar_volume, rf_annual_pct)`，都是 日期 × 代码 宽表，已复权；`rf_annual_pct` 是年化 %。
  - ETF 列表见 `config/settings.yaml` 的 `etfs`（含 `^VIX`、`^VIX3M`、`^VIX9D` 指数，指数不能交易）。
  - 需要额外代码（如 SVXY、VIXY、行业 ETF 以外的品种）：`from quant.data.prices import download` → `download(tickers, start)` 返回长表；
    存成你自己的文件 `storage.save(df, "prices_extra_<你的方向>")`，**不要覆盖** `prices_etfs` / `prices_stocks`。用 `df.pivot(index="date", columns="ticker", values=...)` 自己拼面板。
- 回测引擎：`from quant.backtest.engine import run_backtest, CostModel`
  - `run_backtest(target_weights, open_px, close_px, rf_annual_pct=..., costs=CostModel.from_settings(), execution="next_open", start=..., end=...)`
  - `target_weights`：行 = 信号日（用当天收盘及以前的信息算出），列 = 代码，值 = 占净值比例（负为空头）。不在行索引里的日子不调仓。
    默认 `next_open`：第 t 天的信号在第 t+1 天开盘成交。成本：滑点 5bp、融券 0.3%/年、融资利差 1%、空头卖出所得不计息。
  - 流动性差的品种（如波动率 ETP）请用 `CostModel(slippage_bps=10, ...)` 或更保守。
- 指标与报告：`from quant.backtest import metrics as M, report`
  - `M.summary(returns, bench, rf_daily, turnover, gross_returns)`、`M.crisis_table(returns, bench)`、`report.save(name, {名称: 结果}, bench, rf_daily)`
- 现有策略（可用于计算相关性）：`quant.strategies.trend.target_weights(close)`（策略 C 趋势）、`quant.strategies.regime`（压力分 `stress_score`、`vol_managed`）。
  `quant.strategies.run_p3.build_sleeves(etf_close)` 一次性给出 C / D 的仓位。
- 研究期保护：`from quant.strategies.common import guard_period, research_end`

## 3. 文件约定
- 你的代码只写在 `quant/research/<方向名>.py`（可以多个文件），测试写在 `tests/test_research_<方向名>.py`，报告存到 `reports/research_<方向名>/`。
- 不要修改 `quant/backtest/`、`quant/data/`、`quant/features/`、`quant/strategies/` 下已有文件。

## 4. 报告格式（回给主线，600 字以内）
1. 思路与经济学依据（为什么这个收益应该存在，谁在亏钱给我们）
2. 试过的配置数量和被否决的原因
3. 定稿配置的开发期结果（2005 或数据起点 – 2019）：年化、波动、夏普、最大回撤、Beta、换手、成本拖累、各危机窗口
4. 与 SPY、与策略 C 的日收益相关系数
5. 验证期（2020–2022，只跑一次）结果，同样指标，含 2020 闪崩、2022 熊市
6. 结论：值得纳入组合 / 不值得，以及主要风险（尤其是尾部风险）
7. 代码与报告路径

## 5. 第二轮研究规范（2026-11-21 起，P7 测试集已打开之后）—— 覆盖第 1 节的区间规定
- **开发期仍是 ≤ 2019-12-31**：设计、调参、选配置只能看这段。
- 开发期定稿后，先把定稿配置、采用标准写进 `quant/research/<方向>_prereg.md`（登记时间 + 配置 + 采用标准），**然后**只跑一次
  **留出期 2020-01-01 – 2026-11-20**（分段报告 2020–22 与 2023–26），跑完不准再改。留出期脚本要写锁文件 `reports/research_<方向>/HOLDOUT_DONE.json`，再次运行拒绝。
- 通用采用标准（各方向可以更严，不能更松）：留出期扣费后夏普 > 0.5 **且** 日收益均值 t 值 > 2；
  另外报告：与 core_hedge v1（`quant.portfolio.core_hedge.weights`）日收益相关系数，以及"core_hedge 80% 资金 + 本策略 20% 资金"的组合 vs core_hedge 单独的夏普/回撤。
- 如实报告试过的配置数量；开发期试了 k 个配置时，开发期 t 值要 > 2 + 0.1·k 才可以进入留出期（简易的多重检验惩罚）。
- 成本默认 5bp/边；指数 ETF（SPY、QQQ、IWM）可用 2bp/边，但必须同时报告 5bp 的结果。
- 资金约束要报告：只做多版本的结果（小额现金账户不能做空和加杠杆）。

## 6. 加密货币研究规范（2026-11-21 起，用户同意把范围扩大到加密货币）
- 执行券商仍是 Alpaca：**加密货币只能做多，不能做空、不能加杠杆**（Alpaca 现货限制，也符合小额现金账户的限制）。只研究 Alpaca 上可交易的币（先用 alpaca-py 的 `TradingClient.get_all_assets(asset_class=crypto)` 查清单，密钥从 .env 读，绝不打印密钥）。
- 成本：Alpaca 加密货币手续费 taker 约 0.25%、maker 约 0.15%（请查官方当前费率并在报告中写明），另加点差。**主口径 30bp/边**，同时报告 15bp 和 50bp。加密货币 7×24 交易：日线用 UTC 00:00 收盘，信号在 t 日收盘后算，t+1 日成交（用 t+1 日开盘 ≈ t 日收盘价时要说明）。
- 区间：**开发期 ≤ 2019-12-31**（数据起点到 2019），定稿并登记 prereg 后，**留出期 2020-01-01 – 2026-11-20 只跑一次**（锁文件 `reports/research_<方向>/HOLDOUT_DONE.json`），分段报告 2020–21（牛市）、2022（熊市）、2023–26。开发期门槛 t > 2 + 0.1k 才可进入留出期。
- 基准：BTC 买入持有、等权（BTC+ETH）买入持有。采用标准：留出期扣费后夏普 > 0.5 且 t > 2，**并且**（夏普高于 BTC 买入持有，或最大回撤不到 BTC 买入持有的一半）。
- 组合层面必须报告：core_hedge v1 90% + 本策略 10% vs core_hedge 单独（夏普、回撤、2022 年）。
- 数据来源：可用 yfinance（如 BTC-USD、ETH-USD，2014 起）、Alpaca 加密历史行情（看可追溯到哪年）、CoinMetrics Community API 等免费无需注册的来源；存到 `storage.save(df, "prices_crypto_<方向>")`。注意**幸存者偏差**：今天还在 Alpaca 上的币是"活下来的"，截面研究必须说明或用当时的市值排名纠正。

## 7. 第四轮起的风险标准（2026-12-04，用户："不要怕风险大，如果多年验证下来都不亏那就是风险不大"）—— 覆盖前面的回撤上限
- 不再用固定的最大回撤上限（如 −15%、−45%）作为采用条件，改用"多年一致性"：
  (a) 开发期 + 留出期所有滚动 36 个月窗口（加密货币 24 个月）扣费后收益为正——任何时候买入、拿满 3 年（加密 2 年）都不亏；
  (b) 留出期日历年至少 5/7 为正；
  (c) 防爆仓线：开发期和留出期最大回撤都好于 −70%。
- 验证区间必须覆盖真实危机：股票类 2000–02、2008、2018-02、2020-03、2022；加密 2018、2022。品种历史不够长时用合成序列补齐，并报告合成误差。
- 开发期的优化目标可以是"满足 (a)(c) 的前提下年化收益最大"，不再要求夏普最大。
- 其余纪律不变：≤2019 开发、事先登记、留出期只跑一次（锁文件）、k 惩罚、截断测试、如实报告。
- **2026-12-14 用户同意放宽 (a)**：overnight_lev、macro_lev 两族改用 (a′)——开发期 + 留出期全部滚动 36 个月的最差收益
  不比标普 1× 买入持有同一组窗口的最差收益差（见 quant/research/relaxed_a_prereg.md）。其他方向仍按原 (a)，
  要改用 (a′) 必须先另行登记。
