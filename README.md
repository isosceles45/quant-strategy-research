# quant-strategy-research

> **"Is this trading strategy genuinely good — or did it just get lucky?"**

A quantitative strategy research platform that validates, stress-tests, and produces a structured research report on any trading strategy — the way an actual quant fund would.

---

## Table of Contents

- [What This Project Does](#what-this-project-does)
- [What This Project Found](#what-this-project-found)
- [Why This Is Different From a Typical Backtester](#why-this-is-different-from-a-typical-backtester)
- [Trading 101 — For Non-Finance Readers](#trading-101--for-non-finance-readers)
- [The Five Core Modules](#the-five-core-modules)
  - [1. Strategy Engine](#1-strategy-engine)
  - [2. Execution Simulator](#2-execution-simulator)
  - [3. Walk-Forward Validation](#3-walk-forward-validation)
  - [4. Regime Detection (HMM)](#4-regime-detection-hidden-markov-model)
  - [5. Monte Carlo Simulation](#5-monte-carlo-simulation)
- [Performance Metrics](#performance-metrics)
- [Statistical Tests](#statistical-tests)
- [AI / ML Concepts Used](#ai--ml-concepts-used)
- [How the Verdict Is Decided](#how-the-verdict-is-decided)
- [Sample Report Output](#sample-report-output)
- [Project Structure](#project-structure)
- [The `backtest.py` Engine](#the-backtestpy-engine)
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

## What This Project Found

The honest answer, for the strategies implemented here, is **none of them work**. That is the
result, and it is worth stating up front rather than burying.

Running the full validation across five liquid NSE large caps (RELIANCE, TCS, INFY, HDFCBANK, ITC)
against all three strategies — 15 combinations:

| Measure | Result |
|---|---|
| Positive full-sample Sharpe | **1 of 15** |
| Positive walk-forward out-of-sample Sharpe | **4 of 15** |
| Profitable after 0.1% brokerage | **2 of 15** |

**The single most instructive row in that sweep:**

| Ticker | Strategy | CAGR | Sharpe | Out-of-sample Sharpe |
|---|---|---|---|---|
| ITC.NS | MA Crossover | **+12.6%** | **+0.50** | **-1.44** |

ITC with a moving-average crossover is the *best-looking* configuration in the entire sweep — the
only one with a positive Sharpe, a healthy 12.6% CAGR. It also has the **worst out-of-sample
Sharpe of all fifteen**. A conventional backtester would have shown you that equity curve and
stopped, and you would have deployed it.

That inversion is the whole point of this repository. The strategies are textbook and
well-arbitraged; the value here is in the machinery that proves it, rather than in any signal.

**Why the default example fails.** MACD on RELIANCE generates **+10.75%** before costs and
**-0.45%** after them. The gross edge is real. It is simply smaller than the brokerage required to
harvest it across 53 round trips — a conclusion no equity curve alone would have surfaced.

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
| Did we only find this by trying hundreds of variations? | Deflated Sharpe Ratio |

This platform asks and answers all six questions, then compiles the results into a research report that gives a final **verdict**.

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

These five cover the analytical core, implemented in notebooks 01–05. The remaining three phases
are documented in their own sections: **parameter optimisation (06)** under
[AI / ML Concepts Used](#ai--ml-concepts-used), **statistical tests and cost sensitivity (07)**
under [Statistical Tests](#statistical-tests), and **report generation (08)** under
[How the Verdict Is Decided](#how-the-verdict-is-decided).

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

> **A caveat the implementation handles.** That ratio is only meaningful when the in-sample Sharpe
> is positive and not near zero. If it is negative the denominator flips the sign, and severe
> degradation prints as a *negative* percentage. If it is near zero the ratio explodes toward
> infinity on an economically trivial difference. Notebook 03 therefore computes the percentage
> only when in-sample Sharpe exceeds 0.1, and otherwise reports the **absolute drop**
> (`IS - OOS`), which stays interpretable in every case. The overfitting verdict never depends
> on the ratio.

**Also checked — does tuning beat not tuning?** Each test window is additionally evaluated using
the untouched default parameters from `config.py`. If the parameter search cannot beat the untuned
defaults out of sample, the search is fitting noise rather than finding signal. This control turns
out to be the single most informative diagnostic in the whole pipeline.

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

> **Expectation-Maximisation needs restarts.** An HMM is fitted by EM, which converges to a *local*
> optimum determined by where it starts. This is not a numerical footnote. On this dataset a single
> fixed seed converges to a degenerate solution that reports `converged: True` while two of its
> three states have a self-transition probability near 0.06 — meaning they flip almost every day.
> That is not a regime, it is a relabelling of individual days, and it silently corrupts every
> number downstream. Notebook 04 fits from 20 starting points, keeps the highest log-likelihood,
> and plots seed against likelihood so the failure mode is visible rather than assumed away. The
> diagnostic to watch is the **transition matrix diagonal**: real regimes persist for weeks.

> **A look-ahead caveat.** The model is fitted on the full sample, so the regime assigned to any
> given day is informed by data from after that day. That is fine for the diagnostic question
> *"when did this strategy work?"*, but it does **not** license the conclusion *"deploy only in
> bull regimes"* — in live trading you would not know today's regime today. Notebook 04 quantifies
> the gap by refitting on the first 60% of history and comparing labels: they agree on only 83.5%
> of subsequent days. A tradeable regime filter would need the HMM refitted walk-forward, exactly
> as notebook 03 does for parameters.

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

#### Two Questions, Two Methods

These are easy to conflate, and they are not interchangeable:

| Question | Method | What varies |
|---|---|---|
| Could a bad run have wiped me out before the good trades arrived? | **Permutation** — reshuffle the actual trades | The *path* |
| How different could the final outcome plausibly have been? | **Bootstrap** — resample trades with replacement | The *outcome* |

**Why reshuffling alone is not enough.** It is tempting to shuffle the trade sequence 10,000 times
and report percentiles of the final equity. That cannot work. Compounding is commutative — the
terminal value is `initial × Π(1 + rᵢ)`, and a product does not depend on order — so *every*
reshuffle of the same trades ends on exactly the same number. The percentile table would print
one value three times. Notebook 05 demonstrates this empirically rather than asserting it, and
reports the measured spread across all permutations (`Rs 0.000000`).

So the two methods split the work:

1. **Permutation** — reshuffle the realised trades 10,000 times. Terminal value is invariant, but
   the *route* is not, so this is the correct tool for **path risk**: maximum drawdown, and the
   probability of ruin.
2. **Bootstrap** — resample the trades *with replacement* 10,000 times. Each run draws a different
   multiset, so some histories contain more winners than actually occurred and some fewer. This is
   what produces genuine dispersion, and it is the basis for the **outcome percentiles**.

**What it reveals:**
- **Median outcome** and the **10th / 90th percentiles** — from bootstrap
- **Probability of a loss** — share of bootstrap runs finishing below starting capital
- **Probability of ruin** — share of runs whose equity dropped below 50% of starting capital
- **Percentile rank of the actual backtest** — was the realised history a lucky draw or an ordinary one?

A strategy where 20% of simulations end in ruin is a *very different strategy* from one where 2% do,
even if the average return is identical.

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
Compares in-sample vs out-of-sample Sharpe from walk-forward validation, and checks whether the
parameter search beat the untuned defaults out of sample.

```
Output: "Mean out-of-sample Sharpe is negative (-0.565) — the tuned strategy
         underperformed the risk-free rate."
```

### Multiple-Comparisons Correction (Deflated Sharpe Ratio)

Every result above treats the strategy as though it were the only one ever examined. It was not —
the pipeline evaluates a parameter grid on each walk-forward window and runs Optuna studies on top.
Searching many configurations and reporting the best one **inflates the winner**, because the
maximum of many noisy estimates is biased upward even when every candidate is worthless.

The **Deflated Sharpe Ratio** (Bailey & López de Prado) computes the highest Sharpe you would
expect from `N` trials of a strategy with no edge at all. A result only counts as evidence if it
clears that bar.

```
Output: "Across 1,389 configurations, chance alone would produce Sharpe 1.75.
         Best observed: 0.99. No evidence of a genuine edge."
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
| **Monte Carlo Simulation** | Path risk — permutation of the realised trade sequence | `numpy` | Stochastic simulation |
| **Bootstrap Resampling** | Outcome dispersion — resampling trades with replacement | `numpy` | Non-parametric inference |
| **Statistical Hypothesis Testing** | Return significance — tests if returns differ from zero | `scipy.stats` | Frequentist statistics |
| **Deflated Sharpe Ratio** | Multiple-comparisons correction across all configurations tried | `scipy.stats` | Selection-bias adjustment |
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

## How the Verdict Is Decided

The report ends in a verdict, and that verdict is **computed, not written**. Notebook 08 evaluates
eight criteria against the saved artifacts and counts how many pass. Change the ticker or strategy
and the conclusion recomputes — no prose is edited by hand.

| # | Criterion | Passes when |
|---|---|---|
| 1 | Beats the benchmark | Strategy CAGR exceeds Nifty 50 CAGR |
| 2 | Positive out-of-sample Sharpe | Walk-forward mean OOS Sharpe > 0 |
| 3 | Survives without material degradation | OOS Sharpe positive **and** absolute drop < 0.3 |
| 4 | Distinguishable from noise | t-test on daily returns gives p < 0.05 |
| 5 | Clears the multiple-testing threshold | Best Sharpe found exceeds the deflated-Sharpe bar |
| 6 | Profitable at realistic costs | Break-even brokerage above the rate actually paid |
| 7 | Acceptable probability of ruin | Bootstrap probability of ruin < 5% |
| 8 | Tuning adds out-of-sample value | Tuned OOS Sharpe beats untuned defaults |

**How the count maps to a verdict:**

| Criteria passed | Verdict |
|---|---|
| 7–8 | `DEPLOY` |
| 5–6 | `DEPLOY WITH CONDITIONS` |
| 3–4 | `DO NOT DEPLOY - FURTHER RESEARCH` |
| 0–2 | `DO NOT DEPLOY` |

Criteria 5 and 8 are the two most projects omit, and they are the two that most often fail.
Criterion 8 is deliberately adversarial: it asks whether all the optimisation machinery earned its
keep, and answers honestly when it did not.

---

## Sample Report Output

The report below is the **actual output** of running this pipeline on the default configuration
(`STRATEGY = "MACD"`, `TICKER = "RELIANCE.NS"`, Jan 2021 – Jun 2026). Nothing here is illustrative
— every figure is produced by notebooks 01–08 and regenerates if you change `config.py`.

The verdict is negative. That is the platform working as intended: it was built to answer whether
a strategy is genuinely good, and the honest answer for this one is no.

```
STRATEGY RESEARCH REPORT
════════════════════════════════════════════
Strategy:    MACD Signal Crossover
Instrument:  RELIANCE.NS
Benchmark:   ^NSEI (Nifty 50)
Period:      2021-01-01 to 2026-05-29

VERDICT: DO NOT DEPLOY                (0 of 8 criteria satisfied)
────────────────────────────────────────────
No evidence of an edge that survives out-of-sample
testing and real transaction costs.

FULL-SAMPLE PERFORMANCE
────────────────────────────────────────────
                    Strategy      Nifty 50
Total return          -0.45%       +67.98%
CAGR                  -0.08%       +10.07%
Sharpe                -0.282         0.349
Max drawdown         -32.95%       -17.23%
Win rate              26.42%             -
Total trades              53             -
Total costs       Rs 12,154             -

WALK-FORWARD VALIDATION (7 windows, 18mo/6mo)
────────────────────────────────────────────
Mean in-sample Sharpe          0.057
Mean out-of-sample Sharpe     -0.565
Absolute drop                  0.621
Degradation %              undefined  (IS Sharpe near zero)
Stitched OOS CAGR             -1.94%
Windows with positive OOS      3 / 7
Grid search beat defaults      2 / 7

REGIME ANALYSIS (Gaussian HMM, 3 states)
────────────────────────────────────────────
Bull / High-Vol      21.5% of days   Sharpe  1.07   Win 46.7%
Sideways / Low-Vol   44.6% of days   Sharpe -0.31   Win 20.0%
Bear / Mid-Vol       33.9% of days   Sharpe -1.39   Win 17.6%

The edge is real but concentrated: it exists only in high-volatility
bull runs and is given back entirely elsewhere.

MONTE CARLO (10,000 simulations, 53 trades)
────────────────────────────────────────────
90th percentile        Rs 164,989      +64.99%
Median                 Rs  98,670       -1.33%
10th percentile        Rs  61,155      -38.84%
Actual backtest        Rs  99,553       -0.45%  (51st pctile)
Probability of a loss      51.40%
Probability of ruin         5.11%
Permutation spread     Rs 0.000000  (order cannot change the total)

PARAMETER OPTIMISATION (Optuna, 150 trials/study)
────────────────────────────────────────────
                    Mean IS      Mean OOS
Untuned defaults          -        -0.510
Grid search           0.057        -0.565
Bayesian (Optuna)     0.444        -0.677

The better optimiser found better in-sample parameters and
converted none of it out of sample. Extra search power went
entirely into fitting noise.

STATISTICAL SIGNIFICANCE
────────────────────────────────────────────
Daily returns      t =  0.175   p = 0.8608   not significant
Trade returns      t =  0.173   p = 0.8631   not significant
Bootstrap 95% CI on mean trade return: [-1.281%, +1.631%]

Configurations evaluated                    1,389
Best in-sample Sharpe found                 0.987
Sharpe expected from chance alone           1.748

TRANSACTION COST SENSITIVITY
────────────────────────────────────────────
Return at zero brokerage      +10.75%
Break-even brokerage           0.0959% per leg
Brokerage actually applied     0.1000% per leg
Alpha margin                      -0.4 basis points

A genuine gross edge exists and is consumed entirely by
trading friction, with 0.4 bps to spare against the trader.
════════════════════════════════════════════
```

> **Reading this result.** Three independent lines of evidence agree: the walk-forward shows the
> edge does not survive out of sample, the deflated Sharpe shows the best result found across 1,389
> configurations is below what chance would produce, and the cost analysis shows the gross edge is
> smaller than the brokerage. A backtester that stopped at the equity curve would have shown a
> roughly flat line and left the question open.

---

## Project Structure

```
quant-strategy-research/
│
├── config.py                          ← Single shared config file
├── backtest.py                        ← Shared engine: signals, execution, metrics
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
    ├── equity_curve.png
    ├── drawdown.png
    ├── walk_forward_equity.png
    ├── regimes.png
    ├── monte_carlo.png
    ├── optuna_comparison.png
    ├── cost_sensitivity.png
    └── strategy_research_report.pdf
```

**Data flow:** Each notebook saves `.pkl` artifacts to `data/`. The next notebook loads them. This means you can run notebooks independently without re-running everything from scratch.

**Why `backtest.py` is a module and not notebook code.** Walk-forward validation (03) re-runs the
backtest once per parameter set per window, and Bayesian optimisation (06) runs it 150 times per
study — together well over a thousand invocations of identical logic. Keeping signal generation,
the execution simulator, and the metric calculations in one importable module means that logic is
written once and cannot drift between notebooks. The notebooks stay readable: each one is the
narrative of a single research question, not a re-implementation of the engine.

**Execution convention.** A signal computed from a bar's *close* is filled at the *next* bar's
**open**. Filling at the same close would assume knowledge of a price not yet observed when the
decision was made — the look-ahead bias this project exists to detect.

---

## The `backtest.py` Engine

Everything the notebooks share lives here. You can use it directly without touching a notebook:

```python
import config, backtest as bt
import yfinance as yf, pandas as pd

raw = yf.download("TCS.NS", start="2021-01-01", end="2026-06-01",
                  auto_adjust=True, progress=False)
if isinstance(raw.columns, pd.MultiIndex):
    raw.columns = raw.columns.get_level_values(0)
df = raw[['Open', 'High', 'Low', 'Close', 'Volume']].ffill().dropna()

result = bt.run_backtest(df, strategy="MACD", params={'fast': 12, 'slow': 26, 'signal': 9})
print(result['metrics']['sharpe'], result['metrics']['total_return'])
print(result['trades'].head())
```

### Main entry points

| Function | Purpose |
|---|---|
| `run_backtest(df, strategy, params, signals=None, bench=None, ...)` | Signals → trades → metrics in one call. Returns `{signals, portfolio, trades, metrics}`. |
| `generate_signals(df, strategy, params)` | Dispatch to a strategy by name with an arbitrary parameter dict. Returns `(signals, indicators)`. |
| `simulate(df, signals, ...)` | Execution simulator. Returns `(portfolio, trades)` DataFrames. |
| `compute_metrics(portfolio, trades, bench, ...)` | The full metric set as a dict. |

### Walk-forward helpers

| Function | Purpose |
|---|---|
| `walk_forward_windows(index, train_months, test_months)` | Rolling train/test date bounds. Only complete windows are returned. |
| `param_combinations(strategy)` | Every valid parameter dict from the grid, invalid combinations excluded. |
| `signal_cache(df, strategy, combos)` | Pre-generate signals per parameter set over full history. |
| `optimize_params(df, cache, lo, hi, objective)` | Grid-search one window. Returns `(best_params, best_score, table, best_index)`. |
| `evaluate_window(df, signals, lo, hi, bench)` | Backtest one date-bounded slice; returns the metrics dict. |

### Two behaviours worth knowing

**Pass `signals=` when backtesting a slice.** Generating signals on a short window restarts
indicator warmup and silently drops early trades. Generate over full history, then slice — every
indicator here is backward-looking, so this is mathematically identical and avoids the gap.

**Metrics return `NaN`, not exceptions, when no trades close.** Short walk-forward windows routinely
contain zero trades. The engine treats that as a legitimate result so a sweep never dies partway.

---

## Getting Started

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/isosceles45/quant-strategy-research.git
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

The final notebook writes `report/strategy_research_report.pdf`.

### Running the whole pipeline headless

```bash
for nb in 0*.ipynb; do
  jupyter nbconvert --to notebook --execute --inplace "$nb" || break
done
```

The full run takes roughly two to three minutes. `data/` and `report/` are gitignored and are
regenerated from scratch every time, so deleting them is always safe — there is no dataset to
download and nothing to lose.

### Three things that will trip you up

**1. After changing `TICKER`, re-run notebook 01 first.** Every downstream notebook reads
`data/prices.pkl`. If you change the ticker and jump straight to 02, you will silently analyse the
*old* instrument's prices.

**2. Low-turnover configurations produce meaningless statistics.** RSI generates only 2–6 trades on
most large caps over five years. With that few, walk-forward windows contain zero or one trade,
Monte Carlo resamples the same handful repeatedly, and the t-test has no power. The notebooks warn
you when the sample is under 30 trades, but prefer a configuration with 30+ before drawing
conclusions. MACD (roughly 50 trades) is the safest default.

**3. An internet connection is required.** Prices are fetched live from Yahoo Finance via
`yfinance` at runtime. There is no API key and no stored dataset, but there is also no offline mode.

---

## Configuration

All settings are controlled from a single file: **`config.py`**

```python
# --- Instrument & Period ---
TICKER          = "RELIANCE.NS"   # Any Yahoo Finance symbol
BENCHMARK       = "^NSEI"         # Nifty 50
START_DATE      = "2021-01-01"
END_DATE        = "2026-06-01"

# --- Execution ---
INITIAL_CAPITAL = 100_000         # INR
BROKERAGE       = 0.001           # 0.1% per leg
SLIPPAGE        = 0.0005          # 0.05% per leg
RISK_FREE_RATE  = 0.06            # 6% annualised (India)

# --- Strategy Selection ---
STRATEGY        = "MACD"          # "MA" | "RSI" | "MACD"

# --- Strategy Parameters ---
MA_SHORT, MA_LONG              = 20, 50
RSI_PERIOD                     = 14
RSI_OVERSOLD, RSI_OVERBOUGHT   = 30, 70
MACD_FAST, MACD_SLOW, MACD_SIGNAL = 12, 26, 9

# --- Walk-Forward Validation ---
WF_TRAIN_MONTHS = 18
WF_TEST_MONTHS  = 6

# --- Regime Detection (HMM) ---
HMM_STATES      = 3               # Bull / Choppy / Bear
HMM_VOL_WINDOW  = 20              # Rolling window for the volatility feature
HMM_ITERATIONS  = 1000            # Max EM iterations
RANDOM_SEED     = 42              # Fixes HMM init — EM is stochastic

# --- Monte Carlo ---
MC_SIMULATIONS    = 10_000
MC_RUIN_THRESHOLD = 0.50          # Below 50% of starting capital counts as ruin

# --- Parameter Optimization ---
OPTUNA_TRIALS   = 150
```

Change `TICKER` and `STRATEGY` to analyse any stock with any strategy. No other files need to be modified.

**Note on `RANDOM_SEED`.** It fixes the HMM's initialisation for reproducibility, but notebook 04
does *not* rely on it alone — it fits from 20 different starting points and keeps the best
log-likelihood, because a single seed can land on a degenerate solution. See
[Regime Detection](#4-regime-detection-hidden-markov-model).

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
