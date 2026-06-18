# quant-strategy-research

> **"Is this trading strategy genuinely good — or did it just get lucky?"**

A quantitative strategy research platform that validates, stress-tests, and produces a structured research report on any trading strategy — the way an actual quant fund would.

---

## Table of Contents

- [What This Project Does](#what-this-project-does)
- [Why This Is Different From a Typical Backtester](#why-this-is-different-from-a-typical-backtester)
- [Trading 101 — For Non-Finance Readers](#trading-101--for-non-finance-readers)
- [The Five Core Modules](#the-five-core-modules)
  - [1. Strategy Engine](#1-strategy-engine)
  - [2. Execution Simulator](#2-execution-simulator)
  - [3. Walk-Forward Validation](#3-walk-forward-validation)
  - [4. Regime Detection (HMM)](#4-regime-detection-hmm)
  - [5. Monte Carlo Simulation](#5-monte-carlo-simulation)
- [Performance Metrics](#performance-metrics)
- [Statistical Tests](#statistical-tests)
- [AI / ML Concepts Used](#ai--ml-concepts-used)
- [Sample Report Output](#sample-report-output)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Configuration](#configuration)
- [Tech Stack](#tech-stack)
- [References & Further Reading](#references--further-reading)

---

## What This Project Does

**Input:** A stock ticker, a date range, a strategy type, and its parameters.

**Output:** A structured PDF research report containing:
- In-sample and out-of-sample performance metrics
- Overfitting assessment
- Statistical significance test
- Monte Carlo risk simulation (10,000 paths)
- Regime-based performance breakdown
- Transaction cost sensitivity analysis
- Final verdict on whether to deploy the strategy

This is not a tutorial or toy project. Every component mirrors what a quantitative analyst at a hedge fund or proprietary trading desk would actually do before deploying capital.

---

## Why This Is Different From a Typical Backtester

Most backtesting tools show you a profit/loss curve and stop there. That curve answers exactly one question: *"Did this strategy make money on historical data?"*

That is the **wrong question**.

The right questions are:

| Question | Module That Answers It |
|---|---|
| Is the performance real, or did we overfit parameters to past data? | Walk-Forward Validation |
| Would this strategy survive bad luck? | Monte Carlo Simulation |
| Does it work in all market conditions, or only in bull markets? | Regime Detection |
| Does it survive real trading costs? | Transaction Cost Sensitivity |
| Are the returns statistically meaningful, or just noise? | t-Test on Returns |

This platform asks and answers all five questions, then compiles the results into a research report that gives a final **verdict**.

---

## Trading 101 — For Non-Finance Readers

If you have never traded stocks before, here is the minimum you need to understand this project.

### What is a stock?

A **stock** (also called a share or equity) represents partial ownership of a company. When a company like Reliance Industries lists on a stock exchange, it divides itself into millions of shares. Buying one share means you own a tiny fraction of the company.

The **price** of a share moves up and down every trading day based on supply and demand — how many people want to buy vs. how many want to sell.

### What is a trading strategy?

A trading strategy is a set of rules that tells you **when to buy and when to sell** a stock. Instead of guessing or acting on emotion, a strategy uses objective signals derived from price data.

Example (plain English version of MA Crossover):
> "Buy the stock when the average price over the last 20 days rises above the average price over the last 50 days. Sell when it falls back below."

The idea is that this signals a shift in momentum — the stock is gaining strength.

### What is backtesting?

**Backtesting** means applying your strategy rules to *historical* price data to see how it *would have* performed in the past. It is the primary way traders validate a strategy before risking real money.

The problem: just because a strategy worked in the past does not mean it will work in the future. This is the core challenge that this platform addresses.

### What is overfitting?

Imagine you study every exam ever given in a course and memorise all the answers. You will ace those past exams. But if the questions are slightly different on the real test, you will fail.

**Overfitting** in trading is the same thing. If you tune a strategy's parameters specifically to look good on past data, it may have "memorised" historical noise rather than learned genuine market patterns. The strategy will look brilliant on paper and fail catastrophically in live trading.

Walk-Forward Validation is designed specifically to catch this.

### What is risk?

In finance, **risk** does not mean "bad outcome." It means **uncertainty of outcome**. A strategy that sometimes returns +40% and sometimes -30% is riskier than one that consistently returns +10%, even though the first has a higher best-case.

The Sharpe Ratio is the most widely used measure of risk-adjusted return: how much return do you earn per unit of risk?

---

## The Five Core Modules

### 1. Strategy Engine

**Notebook:** `01_data_and_strategies.ipynb`

Implements three classic technical trading strategies. Each strategy generates **buy signals** and **sell signals** by analysing historical price data.

#### MA Crossover (Moving Average Crossover)

**Core idea:** Prices tend to have momentum. If the short-term average price rises above the long-term average, it signals that recent buying pressure is outpacing the longer trend — a potential entry point.

- **Buy signal:** Short-term moving average (e.g. 20-day) crosses *above* the long-term moving average (e.g. 50-day) → this is called a **Golden Cross**
- **Sell signal:** Short-term crosses *below* long-term → **Death Cross**

```
Price
  │        ╭── SMA20
  │    ╭───┤        ← Golden Cross: Buy
  │────┤   ╰── SMA50
  │    ╰─── (later: Death Cross: Sell)
  └──────────────────────────────── Time
```

> **Reference:** [Investopedia — Golden Cross](https://www.investopedia.com/terms/g/goldencross.asp)

#### RSI Mean Reversion (Relative Strength Index)

**Core idea:** Prices tend to revert to the mean. If a stock falls sharply, it may be *oversold* and due for a bounce. If it rises sharply, it may be *overbought* and due for a pullback.

RSI is an oscillator between 0 and 100 that measures the speed and magnitude of recent price changes.

- **RSI < 30** → Stock is oversold → **Buy signal**
- **RSI > 70** → Stock is overbought → **Sell signal**

> **Reference:** [Investopedia — RSI](https://www.investopedia.com/terms/r/rsi.asp)

#### MACD (Moving Average Convergence Divergence)

**Core idea:** MACD measures the difference between two exponential moving averages (fast minus slow). When this difference crosses above its own average (the "signal line"), it signals upward momentum.

- **Buy signal:** MACD line crosses *above* signal line
- **Sell signal:** MACD line crosses *below* signal line

> **Reference:** [Investopedia — MACD](https://www.investopedia.com/terms/m/macd.asp)

---

### 2. Execution Simulator

**Notebook:** `02_execution_and_metrics.ipynb`

Converts raw buy/sell signals into a realistic trade history. In the real world, trading is not free — every trade incurs costs that erode returns.

**What it simulates:**
- **Brokerage:** A percentage fee charged per trade (default: 0.1%)
- **Slippage:** The difference between the price you *expect* to trade at and the price you *actually* get (default: 0.05%). This happens because large orders move the market.

**What it tracks:**
- Portfolio value each day (cash + current position marked to market)
- Complete trade log: entry date, exit date, entry price, exit price, P&L, return %
- Benchmark: How a simple "buy and hold Nifty 50" strategy performed over the same period

**Why compare to Nifty 50?**
If your strategy only returned 8% per year but simply buying the Nifty 50 index returned 12%, your strategy *underperformed* even before accounting for the stress of active trading. Beating the benchmark is the minimum bar.

---

### 3. Walk-Forward Validation

**Notebook:** `03_walk_forward_validation.ipynb`

This is the most important module for avoiding the overfitting trap.

**The core problem:** If you optimise strategy parameters on the same data you test on, you will always find parameters that look great. But they are tuned to historical noise, not genuine patterns.

**The solution — Rolling Windows:**

```
Full Period: Jan 2021 ──────────────────────────── Jun 2026

Window 1:   [Train: Jan 2021–Jun 2022] [Test: Jul 2022–Dec 2022]
Window 2:            [Train: Jul 2021–Dec 2022] [Test: Jan 2023–Jun 2023]
Window 3:                     [Train: Jan 2022–Jun 2023] [Test: Jul 2023–Dec 2023]
...
```

**On each window:**
1. Use the training period to find the best parameters (never touching the test period)
2. Apply those parameters to the test period — this is genuine *out-of-sample* performance
3. Roll forward by one test period and repeat

**What it produces:**
- **In-sample Sharpe:** How good the strategy looks when tuned on the same data
- **Out-of-sample Sharpe:** How it actually performs on unseen data
- **Sharpe Degradation:** `(IS_Sharpe - OOS_Sharpe) / IS_Sharpe × 100%`

If degradation > 40%, the strategy is likely overfitting.

> **Reference:** [QuantStart — Walk-Forward Optimisation](https://www.quantstart.com/articles/walk-forward-analysis/)

---

### 4. Regime Detection (Hidden Markov Model)

**Notebook:** `04_regime_detection.ipynb`

#### The Problem

A strategy that works brilliantly in a calm bull market may collapse in a volatile or bearish environment. Overall performance metrics hide this — they average across all conditions.

Regime detection asks: **When does this strategy work?**

#### What is a Market Regime?

A **market regime** is a distinct state of market behaviour characterised by a combination of return and volatility. Intuitively, three regimes exist:

| Regime | Returns | Volatility | Example |
|---|---|---|---|
| Bull / Low-Vol | Positive | Low | Steady uptrend, 2021 Indian market |
| Choppy / High-Vol | Near zero | High | Sideways market with sharp swings |
| Bear / Crash | Negative | High | COVID crash, March 2020 |

#### The ML Concept: Hidden Markov Model (HMM)

A **Hidden Markov Model** is an unsupervised machine learning algorithm that finds hidden patterns in sequential data.

**"Hidden"** — the regime a market is in on any given day is not directly observable. We can only see prices.

**"Markov"** — the probability of tomorrow's regime depends only on today's regime, not the entire history.

**How it works here:**
1. We feed the model two features for every trading day: daily return and 20-day rolling volatility
2. The HMM learns 3 hidden states that best explain the observed data
3. It assigns each trading day to one of these states
4. We label each state by its characteristics (high/low return, high/low volatility)

**Crucially — the model discovers regime boundaries from data. We never tell it what a "bull market" looks like.** This is unsupervised learning.

**What it produces:**
```
Low-volatility bull:   Sharpe 1.8 | Win Rate 67%  ✓ Deploy here
High-volatility:       Sharpe 0.3 | Win Rate 42%  ⚠ Reduce position size
Bear/crash:            Sharpe -0.4 | Win Rate 31% ✗ Avoid entirely
```

This tells you *when* to use the strategy, not just *whether* it works.

> **Reference:** [Towards Data Science — Hidden Markov Models for Market Regimes](https://towardsdatascience.com/hidden-markov-model-implemented-from-scratch-72865bda430e)

> **Library:** [hmmlearn](https://hmmlearn.readthedocs.io/)

---

### 5. Monte Carlo Simulation

**Notebook:** `05_monte_carlo.ipynb`

#### The Problem

A strategy's average return hides enormous variation in *path*. Consider two strategies with identical average trade returns:

- **Strategy A:** Big losses early, recoveries later → Portfolio nearly wiped out early on
- **Strategy B:** Returns spread evenly throughout → Smooth equity curve

Both look identical on a simple return metric. But Strategy A is far more dangerous — a bad run early can force you to stop trading before the recoveries arrive.

#### What Monte Carlo Simulation Does

1. Take the sequence of actual trade returns from the backtest
2. Shuffle it randomly **10,000 times** — each shuffle is a plausible alternative history where the same trades happened in a different order
3. Simulate a portfolio for each of the 10,000 shuffled sequences
4. Build a distribution of outcomes

**What it reveals:**
- **Median outcome:** The "expected" result across all simulations
- **90th percentile:** Lucky scenario (good sequence of returns)
- **10th percentile:** Unlucky scenario (bad sequence of returns)
- **Probability of ruin:** Percentage of simulations where the portfolio dropped below 50% of starting capital

A strategy where 20% of random simulations result in ruin is a *very different strategy* from one where 2% do — even if the average return is identical.

> **Reference:** [Quantopian — Monte Carlo for Trading Strategies](https://blog.quantopian.com/a-tear-sheet-approach-to-algorithmic-trading/)

---

## Performance Metrics

| Metric | What It Measures | Good Value |
|---|---|---|
| **Total Return** | Raw % gain/loss over full period | Positive, beats benchmark |
| **CAGR** | Compounded Annual Growth Rate — annualised return | Higher = better |
| **Sharpe Ratio** | Return per unit of risk (vs 6% India risk-free rate) | > 1.0 acceptable, > 1.5 strong |
| **Sortino Ratio** | Like Sharpe but only penalises downside volatility | Higher = better |
| **Max Drawdown** | Worst peak-to-trough loss the portfolio experienced | Smaller (less negative) = better |
| **Win Rate** | % of individual trades that were profitable | > 50% is positive but not sufficient alone |
| **Avg Trade Return** | Mean return per trade | Positive |
| **Calmar Ratio** | CAGR ÷ Max Drawdown — return per unit of drawdown risk | > 1.0 good |
| **vs Nifty 50** | Outperformance vs passive buy-and-hold index | Positive outperformance required |

---

## Statistical Tests

### Overfitting Detection
Compares in-sample vs out-of-sample Sharpe from walk-forward validation. Flags if degradation > 40%.

```
Output: "Moderate overfitting risk. Out-of-sample Sharpe degraded by 37%."
```

### Return Significance (t-Test)
Tests whether the strategy's daily returns are **statistically different from zero** using a one-sample t-test.

If p-value > 0.05, the returns could be random noise at 95% confidence — a red flag.

```
Output: "Returns are statistically significant at 95% confidence (p=0.021, t=2.31)."
```

> **Why it matters:** Even a "working" strategy could have returns that are statistically indistinguishable from noise over a short history. The t-test quantifies this uncertainty.

> **Reference:** [Khan Academy — Hypothesis Testing](https://www.khanacademy.org/math/statistics-probability/significance-tests-one-sample)

### Transaction Cost Sensitivity
Sweeps brokerage from 0% to 0.5% in small steps. Finds the **break-even cost** where the strategy stops being profitable.

```
Output: "Strategy breaks even at 0.22% per trade. Current est. cost: 0.12%. Alpha margin: 10 bps."
```

A strategy with a break-even cost of 0.22% and realistic costs of 0.12% has a thin margin. A strategy that breaks even only at 0.50% is far more robust to cost changes.

---

## AI / ML Concepts Used

| Concept | Where Used | Library | Type |
|---|---|---|---|
| **Hidden Markov Models** | Regime detection — unsupervised discovery of market states | `hmmlearn` | Unsupervised ML |
| **Bayesian Optimisation** | Parameter search — learns which parameter regions are promising | `optuna` | Black-box optimisation |
| **Monte Carlo Simulation** | Risk modelling — builds outcome distributions via random sampling | `numpy` | Stochastic simulation |
| **Statistical Hypothesis Testing** | Return significance — tests if returns differ from zero | `scipy.stats` | Frequentist statistics |
| **Time Series Cross-Validation** | Walk-forward — prevents look-ahead bias | `pandas` | CV methodology |

### Deep Dive: Bayesian Optimisation vs Grid Search

Most strategy optimisers use **grid search**: try every combination of parameters on a fixed grid. With 3 parameters each having 10 values, that's 1,000 evaluations.

**Bayesian optimisation** (via Optuna) is smarter:
1. Start with a few random evaluations
2. Build a **surrogate model** (a cheap approximation) of the objective function
3. Use the surrogate to decide which region of parameter space to explore next
4. Focus trials on promising regions, ignore poor ones

This finds good parameters in 150 trials instead of 1,000+ — and does so intelligently rather than blindly.

> **Reference:** [Towards Data Science — Bayesian Hyperparameter Optimisation](https://towardsdatascience.com/a-conceptual-explanation-of-bayesian-model-based-hyperparameter-optimization-for-machine-learning-b8172278050f)

> **Reference:** [Optuna Documentation](https://optuna.readthedocs.io/)

---

## Sample Report Output

```
STRATEGY RESEARCH REPORT
════════════════════════════════════════════
Strategy:    RSI Mean Reversion
Instrument:  RELIANCE.NS
Period:      Jan 2021 – Jun 2026
Generated:   [date]

EXECUTIVE SUMMARY
────────────────
Strategy shows positive but fragile alpha. Performs well in
low-volatility bull regimes. Breaks down significantly in
high-volatility periods. Not recommended without regime filter.

IN-SAMPLE PERFORMANCE
─────────────────────
CAGR: 18.3% | Sharpe: 1.42 | Max Drawdown: -14.2%
Win Rate: 61% | Total Trades: 34

OUT-OF-SAMPLE PERFORMANCE (Walk-Forward)
─────────────────────────────────────────
CAGR: 11.1% | Sharpe: 0.89 | Max Drawdown: -19.7%
Win Rate: 52% | Sharpe Degradation: 37%

OVERFITTING ASSESSMENT
──────────────────────
Moderate overfitting risk detected.
Out-of-sample Sharpe degraded by 37%.

STATISTICAL SIGNIFICANCE
─────────────────────────
Returns are statistically significant at 95% confidence.
t-statistic: 2.31 | p-value: 0.021

MONTE CARLO ANALYSIS (10,000 simulations)
──────────────────────────────────────────
Median outcome:       +89%
90th percentile:      +167%
10th percentile:      -8%
Probability of ruin:  4.2%

REGIME ANALYSIS
───────────────
Low-volatility bull:  Sharpe 1.8 | Win Rate 67%  ✓ Deploy
High-volatility:      Sharpe 0.3 | Win Rate 42%  ⚠ Reduce
Bear/crash:           Sharpe -0.4 | Win Rate 31%  ✗ Avoid

TRANSACTION COST SENSITIVITY
─────────────────────────────
Break-even cost:      0.22% per trade
Current est. cost:    0.12% per trade
Alpha margin:         10 basis points

vs BENCHMARK (Nifty 50 buy-and-hold)
──────────────────────────────────────
Strategy CAGR:        11.1%
Nifty 50 CAGR:        9.3%
Outperformance:       +1.8% annualized

VERDICT
───────
Viable with regime filter applied. Deploy only in
low-volatility bull regimes. Reduce or exit during
high-volatility and bear regimes.
════════════════════════════════════════════
```

---

## Project Structure

```
quant-strategy-research/
│
├── config.py                          ← Single shared config file
├── requirements.txt                   ← Python dependencies
├── README.md
├── .gitignore
│
├── 01_data_and_strategies.ipynb       ← Phase 1: Data & Signal Generation
├── 02_execution_and_metrics.ipynb     ← Phase 2: Trade Simulation & Metrics
├── 03_walk_forward_validation.ipynb   ← Phase 3: Overfitting Detection
├── 04_regime_detection.ipynb          ← Phase 4: HMM Regime Tagging
├── 05_monte_carlo.ipynb               ← Phase 5: Monte Carlo Risk Simulation
├── 06_parameter_optimization.ipynb    ← Phase 6: Bayesian Optimization
├── 07_statistical_tests.ipynb         ← Phase 7: Significance & Cost Tests
├── 08_report_generation.ipynb         ← Phase 8: PDF Research Report
│
├── data/                              ← Generated artifacts (gitignored)
│   ├── prices.pkl
│   ├── signals.pkl
│   ├── trade_log.pkl
│   ├── portfolio.pkl
│   ├── metrics.pkl
│   ├── wf_results.pkl
│   ├── regimes.pkl
│   ├── regime_metrics.pkl
│   ├── mc_results.pkl
│   ├── best_params.pkl
│   ├── stat_results.pkl
│   └── cost_sensitivity.pkl
│
└── report/                            ← Generated charts & PDF (gitignored)
    └── strategy_research_report.pdf
```

**Data flow:** Each notebook saves `.pkl` artifacts to `data/`. The next notebook loads them. This means you can run notebooks independently without re-running everything from scratch.

---

## Getting Started

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/quant-strategy-research.git
cd quant-strategy-research

# (Optional) Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # macOS / Linux

# Install dependencies
pip install -r requirements.txt
```

### Running the Notebooks

Open Jupyter:

```bash
jupyter notebook
```

Run notebooks **in order**, one phase at a time:

1. `01_data_and_strategies.ipynb` → verifies signal generation visually
2. `02_execution_and_metrics.ipynb` → produces trade log and performance metrics
3. `03_walk_forward_validation.ipynb` → overfitting assessment
4. `04_regime_detection.ipynb` → HMM regime tagging
5. `05_monte_carlo.ipynb` → Monte Carlo risk simulation
6. `06_parameter_optimization.ipynb` → Bayesian parameter search
7. `07_statistical_tests.ipynb` → statistical significance and cost analysis
8. `08_report_generation.ipynb` → final PDF report

---

## Configuration

All settings are controlled from a single file: **`config.py`**

```python
TICKER         = "RELIANCE.NS"    # Stock ticker (Yahoo Finance format)
BENCHMARK      = "^NSEI"          # Nifty 50
START_DATE     = "2021-01-01"
END_DATE       = "2026-06-01"
STRATEGY       = "RSI"            # "MA" | "RSI" | "MACD"
INITIAL_CAPITAL = 100_000         # Starting capital in INR
BROKERAGE      = 0.001            # 0.1% per trade
SLIPPAGE       = 0.0005           # 0.05% per trade
RISK_FREE_RATE = 0.06             # 6% India risk-free rate
```

Change `TICKER` and `STRATEGY` to analyse any stock with any strategy. No other files need to be modified.

**Example:** To analyse TCS with MACD:
```python
TICKER   = "TCS.NS"
STRATEGY = "MACD"
```

---

## Tech Stack

| Layer | Tool | Purpose |
|---|---|---|
| Environment | Jupyter Notebook | Interactive research workflow |
| Data | `yfinance` | Free OHLCV historical price data |
| Data manipulation | `pandas`, `numpy` | DataFrames, numerical computation |
| Strategy logic | Pure Python | Signal generation |
| Regime detection | `hmmlearn` | Gaussian HMM — unsupervised ML |
| Parameter optimisation | `optuna` | Bayesian optimisation |
| Statistical tests | `scipy.stats` | t-test, hypothesis testing |
| Visualisation | `matplotlib`, `plotly` | Charts and signal plots |
| Report generation | `fpdf2` | PDF research report generation |

No database. No cloud. No API keys. Everything runs locally.

---

## References & Further Reading

### Trading & Backtesting
- [Investopedia — Backtesting Definition](https://www.investopedia.com/terms/b/backtesting.asp)
- [QuantStart — Introduction to Quantitative Trading](https://www.quantstart.com/articles/Beginners-Guide-to-Quantitative-Trading/)
- [Ernie Chan — Quantitative Trading (Book)](https://www.amazon.com/Quantitative-Trading-Build-Algorithmic-Business/dp/0470284889)

### Overfitting & Walk-Forward Validation
- [QuantStart — Walk-Forward Analysis](https://www.quantstart.com/articles/walk-forward-analysis/)
- [Marcos Lopez de Prado — Advances in Financial Machine Learning (Book)](https://www.amazon.com/Advances-Financial-Machine-Learning-Marcos/dp/1119482089)

### Hidden Markov Models
- [Towards Data Science — HMM for Market Regimes](https://towardsdatascience.com/hidden-markov-model-implemented-from-scratch-72865bda430e)
- [Wikipedia — Hidden Markov Model](https://en.wikipedia.org/wiki/Hidden_Markov_model)
- [hmmlearn Documentation](https://hmmlearn.readthedocs.io/)

### Monte Carlo Simulation
- [Investopedia — Monte Carlo Simulation](https://www.investopedia.com/terms/m/montecarlosimulation.asp)
- [Khan Academy — Random Variables and Probability Distributions](https://www.khanacademy.org/math/statistics-probability/random-variables-stats-library)

### Bayesian Optimisation
- [Towards Data Science — Bayesian Hyperparameter Optimisation](https://towardsdatascience.com/a-conceptual-explanation-of-bayesian-model-based-hyperparameter-optimization-for-machine-learning-b8172278050f)
- [Optuna Documentation](https://optuna.readthedocs.io/)

### Performance Metrics
- [Investopedia — Sharpe Ratio](https://www.investopedia.com/terms/s/sharperatio.asp)
- [Investopedia — Maximum Drawdown](https://www.investopedia.com/terms/m/maximum-drawdown.asp)
- [Investopedia — Sortino Ratio](https://www.investopedia.com/terms/s/sortinoratio.asp)

### Statistical Testing
- [Khan Academy — Hypothesis Testing](https://www.khanacademy.org/math/statistics-probability/significance-tests-one-sample)
- [scipy.stats Documentation](https://docs.scipy.org/doc/scipy/reference/stats.html)

---

## Disclaimer

This project is for **educational purposes only**. Nothing in this repository constitutes financial advice. Past performance of any strategy, even rigorously validated, does not guarantee future results. Always consult a qualified financial advisor before making investment decisions.
