# ============================================================
# SHARED BACKTEST ENGINE
# Imported by notebooks 02 (metrics), 03 (walk-forward), 06 (Optuna).
#
# Signals are generated from a bar's CLOSE and filled at the NEXT
# bar's OPEN. Filling at the same close would use information not
# available at decision time — the look-ahead bias this project
# exists to detect.
# ============================================================

import numpy as np
import pandas as pd

import config

TRADING_DAYS = 252


# ─────────────────────────────────────────────
# Indicators
# ─────────────────────────────────────────────
def compute_rsi(close, period=config.RSI_PERIOD):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def compute_macd(close, fast=config.MACD_FAST, slow=config.MACD_SLOW,
                 signal=config.MACD_SIGNAL):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, signal_line, macd_line - signal_line


# ─────────────────────────────────────────────
# Signal generation
#   +1 = enter long, -1 = exit long, 0 = hold
# ─────────────────────────────────────────────
def _crossover_positions(fast_line, slow_line, index):
    """Shared long-only alternating crossover walk (MA and MACD)."""
    position = pd.Series(0, index=index)
    in_trade = False
    diff = (fast_line - slow_line).to_numpy(dtype=float)

    for i in range(1, len(index)):
        prev, curr = diff[i - 1], diff[i]
        if np.isnan(prev) or np.isnan(curr):
            continue
        if not in_trade and prev < 0 and curr > 0:
            position.iloc[i] = 1
            in_trade = True
        elif in_trade and prev > 0 and curr < 0:
            position.iloc[i] = -1
            in_trade = False
    return position


def ma_crossover_signals(df, short=config.MA_SHORT, long=config.MA_LONG):
    """Buy on golden cross (short SMA above long SMA), sell on death cross."""
    short, long = int(short), int(long)
    close = df['Close']
    sma_short = close.rolling(short).mean()
    sma_long = close.rolling(long).mean()
    position = _crossover_positions(sma_short, sma_long, df.index)
    indicators = pd.DataFrame(
        {'SMA_Short': sma_short, 'SMA_Long': sma_long}, index=df.index)
    return position, indicators


def rsi_signals(df, period=config.RSI_PERIOD,
                oversold=config.RSI_OVERSOLD,
                overbought=config.RSI_OVERBOUGHT):
    """Buy when RSI falls below oversold, sell when it rises above overbought."""
    period = int(period)
    rsi = compute_rsi(df['Close'], period)

    position = pd.Series(0, index=df.index)
    in_trade = False
    vals = rsi.to_numpy(dtype=float)

    for i in range(1, len(df)):
        v = vals[i]
        if np.isnan(v):
            continue
        if not in_trade and v < oversold:
            position.iloc[i] = 1
            in_trade = True
        elif in_trade and v > overbought:
            position.iloc[i] = -1
            in_trade = False

    return position, pd.DataFrame({'RSI': rsi}, index=df.index)


def macd_signals(df, fast=config.MACD_FAST, slow=config.MACD_SLOW,
                 signal=config.MACD_SIGNAL):
    """Buy when the MACD line crosses above its signal line, sell on reverse."""
    fast, slow, signal = int(fast), int(slow), int(signal)
    macd_line, signal_line, hist = compute_macd(df['Close'], fast, slow, signal)
    position = _crossover_positions(macd_line, signal_line, df.index)
    indicators = pd.DataFrame(
        {'MACD': macd_line, 'Signal': signal_line, 'Histogram': hist},
        index=df.index)
    return position, indicators


STRATEGY_MAP = {
    'MA': ma_crossover_signals,
    'RSI': rsi_signals,
    'MACD': macd_signals,
}

DEFAULT_PARAMS = {
    'MA': {'short': config.MA_SHORT, 'long': config.MA_LONG},
    'RSI': {'period': config.RSI_PERIOD,
            'oversold': config.RSI_OVERSOLD,
            'overbought': config.RSI_OVERBOUGHT},
    'MACD': {'fast': config.MACD_FAST, 'slow': config.MACD_SLOW,
             'signal': config.MACD_SIGNAL},
}


def generate_signals(df, strategy=None, params=None):
    """Dispatch to a strategy by name with an arbitrary parameter dict.

    This is the entry point used by walk-forward (03) and Optuna (06),
    which need to re-generate signals under parameters chosen at runtime.
    """
    strategy = strategy or config.STRATEGY
    if strategy not in STRATEGY_MAP:
        raise ValueError(
            f"Unknown strategy {strategy!r}. Choose from {list(STRATEGY_MAP)}.")
    return STRATEGY_MAP[strategy](df, **(params or {}))


# ─────────────────────────────────────────────
# Execution simulator
# ─────────────────────────────────────────────
def simulate(df, signals, initial_capital=config.INITIAL_CAPITAL,
             brokerage=config.BROKERAGE, slippage=config.SLIPPAGE):
    """Turn signals into a daily equity curve and a trade log.

    Long-only, all-in position sizing in whole shares. A signal on bar i
    is filled at bar i+1's open; a signal on the final bar is unfillable
    and is dropped. Any position still open at the end is closed at the
    last close and flagged ``still_open``.

    Returns (portfolio, trades) DataFrames.
    """
    close = df['Close'].to_numpy(dtype=float)
    open_ = df['Open'].to_numpy(dtype=float)
    sig = signals.reindex(df.index).fillna(0).to_numpy(dtype=float)
    n = len(df)

    cash = float(initial_capital)
    shares = 0
    equity = np.empty(n, dtype=float)

    trades = []
    entry = None  # dict held open between entry and exit

    for i in range(n):
        # Act on the PREVIOUS bar's signal at THIS bar's open.
        s = sig[i - 1] if i > 0 else 0.0

        if s == 1 and shares == 0:
            fill = open_[i] * (1 + slippage)
            # Whole shares affordable once brokerage is included.
            qty = int(cash // (fill * (1 + brokerage)))
            if qty > 0:
                cost = qty * fill
                fee = cost * brokerage
                cash -= cost + fee
                shares = qty
                entry = {'entry_date': df.index[i], 'entry_price': fill,
                         'qty': qty, 'entry_fee': fee}

        elif s == -1 and shares > 0:
            fill = open_[i] * (1 - slippage)
            proceeds = shares * fill
            fee = proceeds * brokerage
            cash += proceeds - fee
            trades.append(_close_trade(entry, df.index[i], fill, fee, False))
            shares, entry = 0, None

        equity[i] = cash + shares * close[i]

    # Mark any still-open position to the final close.
    if shares > 0 and entry is not None:
        fill = close[-1]
        fee = shares * fill * brokerage
        trades.append(_close_trade(entry, df.index[-1], fill, fee, True))

    portfolio = pd.DataFrame({'equity': equity}, index=df.index)
    portfolio['returns'] = portfolio['equity'].pct_change().fillna(0.0)

    cols = ['entry_date', 'exit_date', 'entry_price', 'exit_price', 'qty',
            'pnl', 'return_pct', 'costs', 'holding_days', 'still_open']
    trades = pd.DataFrame(trades, columns=cols)
    return portfolio, trades


def _close_trade(entry, exit_date, exit_price, exit_fee, still_open):
    """Build one trade-log row. P&L is net of both legs' costs."""
    qty = entry['qty']
    costs = entry['entry_fee'] + exit_fee
    gross = (exit_price - entry['entry_price']) * qty
    pnl = gross - costs
    invested = entry['entry_price'] * qty
    return {
        'entry_date': entry['entry_date'],
        'exit_date': exit_date,
        'entry_price': entry['entry_price'],
        'exit_price': exit_price,
        'qty': qty,
        'pnl': pnl,
        'return_pct': pnl / invested * 100 if invested else np.nan,
        'costs': costs,
        'holding_days': (exit_date - entry['entry_date']).days,
        'still_open': still_open,
    }


# ─────────────────────────────────────────────
# Performance metrics
# ─────────────────────────────────────────────
def max_drawdown(equity):
    """Worst peak-to-trough decline, as a negative percentage."""
    equity = pd.Series(equity).astype(float)
    if equity.empty:
        return np.nan
    return ((equity / equity.cummax()) - 1).min() * 100


def sharpe_ratio(returns, risk_free_rate=config.RISK_FREE_RATE):
    """Annualised Sharpe on daily returns, net of the daily risk-free rate."""
    returns = pd.Series(returns).dropna()
    if len(returns) < 2 or returns.std() == 0:
        return np.nan
    rf_daily = (1 + risk_free_rate) ** (1 / TRADING_DAYS) - 1
    excess = returns - rf_daily
    return excess.mean() / excess.std(ddof=1) * np.sqrt(TRADING_DAYS)


def sortino_ratio(returns, risk_free_rate=config.RISK_FREE_RATE):
    """Like Sharpe, but penalising only downside deviation."""
    returns = pd.Series(returns).dropna()
    if len(returns) < 2:
        return np.nan
    rf_daily = (1 + risk_free_rate) ** (1 / TRADING_DAYS) - 1
    excess = returns - rf_daily
    downside = excess[excess < 0]
    if len(downside) < 2 or downside.std(ddof=1) == 0:
        return np.nan
    return excess.mean() / downside.std(ddof=1) * np.sqrt(TRADING_DAYS)


def cagr(equity, index):
    """Compounded annual growth rate implied by first/last equity."""
    if len(equity) < 2:
        return np.nan
    years = (index[-1] - index[0]).days / 365.25
    start, end = float(equity[0]), float(equity[-1])
    if years <= 0 or start <= 0 or end <= 0:
        return np.nan
    return ((end / start) ** (1 / years) - 1) * 100


def compute_metrics(portfolio, trades, bench=None,
                    risk_free_rate=config.RISK_FREE_RATE):
    """Full metric set. Trade-level metrics are NaN when no trades closed,
    which is the expected case for sparse strategies in short windows —
    walk-forward relies on this rather than raising."""
    equity = portfolio['equity'].to_numpy(dtype=float)
    rets = portfolio['returns']

    m = {
        'total_return': (equity[-1] / equity[0] - 1) * 100 if len(equity) else np.nan,
        'cagr': cagr(equity, portfolio.index),
        'sharpe': sharpe_ratio(rets, risk_free_rate),
        'sortino': sortino_ratio(rets, risk_free_rate),
        'max_drawdown': max_drawdown(equity),
        'n_trades': int(len(trades)),
        'final_equity': float(equity[-1]) if len(equity) else np.nan,
    }

    if len(trades):
        m['win_rate'] = (trades['pnl'] > 0).mean() * 100
        m['avg_trade_return'] = trades['return_pct'].mean()
        m['total_costs'] = trades['costs'].sum()
        m['avg_holding_days'] = trades['holding_days'].mean()
    else:
        m.update({'win_rate': np.nan, 'avg_trade_return': np.nan,
                  'total_costs': 0.0, 'avg_holding_days': np.nan})

    dd = m['max_drawdown']
    m['calmar'] = m['cagr'] / abs(dd) if dd and not np.isnan(dd) and dd < 0 else np.nan

    if bench is not None and len(bench):
        bcol = bench.iloc[:, 0].reindex(portfolio.index).ffill().dropna()
        if len(bcol) >= 2:
            b_equity = (bcol / bcol.iloc[0] * portfolio['equity'].iloc[0]).to_numpy()
            m['benchmark_total_return'] = (b_equity[-1] / b_equity[0] - 1) * 100
            m['benchmark_cagr'] = cagr(b_equity, bcol.index)
            m['benchmark_sharpe'] = sharpe_ratio(bcol.pct_change(), risk_free_rate)
            m['benchmark_max_drawdown'] = max_drawdown(b_equity)
            m['outperformance'] = m['cagr'] - m['benchmark_cagr']
    return m


# ─────────────────────────────────────────────
# One-call entry point for notebooks 03 and 06
# ─────────────────────────────────────────────
def run_backtest(df, strategy=None, params=None, signals=None, bench=None,
                 initial_capital=config.INITIAL_CAPITAL,
                 brokerage=config.BROKERAGE, slippage=config.SLIPPAGE,
                 risk_free_rate=config.RISK_FREE_RATE):
    """Signals → trades → metrics in one call.

    Pass ``signals`` to reuse a series generated over full history and then
    sliced; walk-forward should prefer this, because generating signals on a
    short slice restarts indicator warmup and silently drops early trades.
    """
    if signals is None:
        signals, _ = generate_signals(df, strategy, params)
    portfolio, trades = simulate(
        df, signals, initial_capital, brokerage, slippage)
    metrics = compute_metrics(portfolio, trades, bench, risk_free_rate)
    return {'signals': signals, 'portfolio': portfolio,
            'trades': trades, 'metrics': metrics}


# ─────────────────────────────────────────────
# Parameter search space
# Grids are used by walk-forward (03); notebook 06 samples the same
# ranges continuously via Optuna.
# ─────────────────────────────────────────────
PARAM_GRIDS = {
    'MA':   {'short': [5, 10, 15, 20, 30], 'long': [40, 50, 60, 100, 150, 200]},
    'RSI':  {'period': [7, 14, 21], 'oversold': [20, 25, 30, 35],
             'overbought': [65, 70, 75, 80]},
    'MACD': {'fast': [8, 12, 16], 'slow': [21, 26, 34], 'signal': [7, 9, 12]},
}

# Combinations that are structurally invalid regardless of data.
PARAM_CONSTRAINTS = {
    'MA':   lambda p: p['short'] < p['long'],
    'RSI':  lambda p: p['oversold'] < p['overbought'],
    'MACD': lambda p: p['fast'] < p['slow'],
}


def param_combinations(strategy=None):
    """Every valid parameter dict for a strategy's grid."""
    from itertools import product
    strategy = strategy or config.STRATEGY
    grid = PARAM_GRIDS[strategy]
    keys = list(grid)
    ok = PARAM_CONSTRAINTS.get(strategy, lambda p: True)
    return [dict(zip(keys, v)) for v in product(*(grid[k] for k in keys))
            if ok(dict(zip(keys, v)))]


# ─────────────────────────────────────────────
# Walk-forward scaffolding
# ─────────────────────────────────────────────
def walk_forward_windows(index, train_months=config.WF_TRAIN_MONTHS,
                         test_months=config.WF_TEST_MONTHS):
    """Rolling (train_slice, test_slice) date bounds stepping by test_months.

    Only windows with a complete test period are returned — a truncated final
    window would report an out-of-sample Sharpe over a shorter horizon and
    is not comparable to the others.
    """
    start, end = index[0], index[-1]
    windows = []
    train_start = start

    while True:
        train_end = train_start + pd.DateOffset(months=train_months)
        test_end = train_end + pd.DateOffset(months=test_months)
        if test_end > end:
            break
        windows.append({
            'train_start': train_start, 'train_end': train_end,
            'test_start': train_end, 'test_end': test_end,
        })
        train_start = train_start + pd.DateOffset(months=test_months)
    return windows


def signal_cache(df, strategy, combos):
    """Pre-generate signals over full history for each parameter set.

    All indicators here are backward-looking, so computing them once over the
    whole series and slicing is identical to recomputing per window — and far
    cheaper. Slicing after generation also preserves indicator warmup, which
    regenerating on a short window would silently discard.
    """
    return [(p, generate_signals(df, strategy, p)[0]) for p in combos]


def evaluate_window(df, signals, lo, hi, bench=None, **kw):
    """Backtest a single date-bounded slice. Returns the metrics dict."""
    mask = (df.index >= lo) & (df.index < hi)
    sub = df.loc[mask]
    if len(sub) < 2:
        return None
    b = bench.loc[bench.index.isin(sub.index)] if bench is not None else None
    return run_backtest(sub, signals=signals.loc[mask], bench=b, **kw)['metrics']


def optimize_params(df, cache, lo, hi, objective='sharpe', bench=None):
    """Grid-search the cached parameter sets over one window.

    Returns (best_params, best_score, all_scores, best_index) where
    best_index indexes into ``cache``, giving the caller the winning
    signal series without re-deriving it. Windows in which a
    parameter set closes no trades score as -inf rather than NaN, so they
    are never selected as the winner.
    """
    scores = []
    for params, sig in cache:
        m = evaluate_window(df, sig, lo, hi, bench)
        val = -np.inf if m is None else m.get(objective, np.nan)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            val = -np.inf
        scores.append({**params, objective: val,
                       'n_trades': 0 if m is None else m['n_trades']})
    table = pd.DataFrame(scores)
    best_idx = int(table[objective].idxmax())
    # Read params from the cache, not the DataFrame — a mixed-dtype frame
    # would upcast integer periods to float and break `int()` assumptions
    # downstream.
    best = dict(cache[best_idx][0])
    return best, float(table[objective].iloc[best_idx]), table, best_idx
