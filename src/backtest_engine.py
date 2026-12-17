import numpy as np
import pandas as pd


class RebalanceEngine:

    def __init__(
        self,
        initial_capital,
        commission_rate,
        slippage_rate,
        sell_tax_by_year
    ):

        self.initial_capital = float(initial_capital)
        self.cash = float(initial_capital)

        self.commission_rate = float(commission_rate)
        self.slippage_rate = float(slippage_rate)

        self.sell_tax_by_year = {
            str(k): float(v)
            for k, v in sell_tax_by_year.items()
        }

        self.positions = {}
        self.last_marks = {}

        self.trades = []
        self.unfilled = []
        self.daily_records = []
        self.holdings_records = []
        self.rebalance_records = []

    @staticmethod
    def valid_price(price):

        return bool(
            np.isfinite(price)
            and price > 0
        )

    def get_mark(self, ticker, market, field):

        if ticker in market.index:

            price = float(
                market.loc[ticker, field]
            )

            if self.valid_price(price):
                return price, False

        if ticker in self.last_marks:
            return self.last_marks[ticker], True

        raise RuntimeError(
            f"No valuation mark for {ticker}"
        )

    def value(self, market, field):

        values = {}
        stale_count = 0

        for ticker, units in self.positions.items():

            if units <= 0:
                continue

            price, stale = self.get_mark(
                ticker,
                market,
                field
            )

            values[ticker] = units * price
            stale_count += int(stale)

        nav = self.cash + sum(values.values())

        return float(nav), values, stale_count

    def can_trade(self, ticker, market):

        if ticker not in market.index:
            return False

        row = market.loc[ticker]

        return bool(
            row["tradable"]
            and self.valid_price(
                float(row["adj_open"])
            )
        )

    def record_unfilled(
        self,
        date,
        ticker,
        side,
        amount,
        reason
    ):

        self.unfilled.append({
            "date": pd.Timestamp(date),
            "ticker": ticker,
            "side": side,
            "requested_notional": float(amount),
            "reason": reason
        })

    def execute(
        self,
        date,
        ticker,
        side,
        units,
        reference_price
    ):

        if units <= 1e-12:
            return 0.0

        reference_notional = units * reference_price

        if side == "SELL":

            units = min(
                units,
                self.positions.get(ticker, 0.0)
            )

            reference_notional = units * reference_price

            execution_price = reference_price * (
                1 - self.slippage_rate
            )

            notional = units * execution_price

            commission = notional * self.commission_rate

            year = str(pd.Timestamp(date).year)

            if year not in self.sell_tax_by_year:
                raise ValueError(
                    f"Missing sell tax assumption: {year}"
                )

            tax = notional * self.sell_tax_by_year[year]

            self.cash += notional - commission - tax

            self.positions[ticker] -= units

            if self.positions[ticker] <= 1e-12:
                self.positions.pop(ticker, None)

        elif side == "BUY":

            execution_price = reference_price * (
                1 + self.slippage_rate
            )

            notional = units * execution_price

            commission = notional * self.commission_rate
            tax = 0.0

            total_payment = notional + commission

            if total_payment > self.cash + 1e-6:
                raise RuntimeError("Insufficient cash.")

            self.cash -= total_payment

            self.positions[ticker] = (
                self.positions.get(ticker, 0.0)
                + units
            )

        else:
            raise ValueError("Unknown order side.")

        self.last_marks[ticker] = reference_price

        slippage = abs(
            execution_price - reference_price
        ) * units

        total_cost = commission + tax + slippage

        self.trades.append({
            "date": pd.Timestamp(date),
            "ticker": ticker,
            "side": side,
            "adjusted_units": float(units),
            "reference_price": float(reference_price),
            "execution_price": float(execution_price),
            "reference_notional": float(reference_notional),
            "execution_notional": float(notional),
            "commission": float(commission),
            "tax": float(tax),
            "slippage": float(slippage),
            "total_cost": float(total_cost),
            "cash_after_trade": float(self.cash)
        })

        return float(reference_notional)

    def rebalance(
        self,
        date,
        signal_date,
        targets,
        market
    ):

        date = pd.Timestamp(date)
        signal_date = pd.Timestamp(signal_date)

        if date <= signal_date:
            raise ValueError("Invalid execution timing.")

        targets = {
            str(k): float(v)
            for k, v in targets.items()
            if float(v) > 1e-10
        }

        if any(w < 0 for w in targets.values()):
            raise ValueError("Negative target weight.")

        if sum(targets.values()) > 1 + 1e-7:
            raise ValueError("Leveraged target weights.")

        nav_before, old_values, _ = self.value(
            market,
            "adj_open"
        )

        if nav_before <= 0:
            raise RuntimeError("Non-positive NAV.")

        trade_start = len(self.trades)
        unfilled_start = len(self.unfilled)

        target_values = {
            ticker: weight * nav_before
            for ticker, weight in targets.items()
        }

        sell_notional = 0.0
        buy_notional = 0.0

        # 1. Sell excess positions first.

        for ticker in sorted(list(self.positions)):

            old_value = old_values.get(ticker, 0.0)
            target_value = target_values.get(ticker, 0.0)

            sell_value = max(
                0.0,
                old_value - target_value
            )

            if sell_value <= 1e-6:
                continue

            if not self.can_trade(ticker, market):

                self.record_unfilled(
                    date,
                    ticker,
                    "SELL",
                    sell_value,
                    "not_tradable"
                )

                continue

            price = float(
                market.loc[ticker, "adj_open"]
            )

            sell_notional += self.execute(
                date,
                ticker,
                "SELL",
                sell_value / price,
                price
            )

        # 2. Determine required buy orders.

        buy_requests = []

        for ticker, target_value in target_values.items():

            current_units = self.positions.get(
                ticker, 0.0
            )

            if not self.can_trade(ticker, market):

                current_value = 0.0

                if current_units > 0:

                    mark, _ = self.get_mark(
                        ticker,
                        market,
                        "adj_open"
                    )

                    current_value = current_units * mark

                requested = max(
                    0.0,
                    target_value - current_value
                )

                if requested > 1e-6:

                    self.record_unfilled(
                        date,
                        ticker,
                        "BUY",
                        requested,
                        "not_tradable"
                    )

                continue

            price = float(
                market.loc[ticker, "adj_open"]
            )

            current_value = current_units * price

            buy_value = max(
                0.0,
                target_value - current_value
            )

            if buy_value > 1e-6:

                buy_requests.append(
                    (ticker, price, buy_value)
                )

        # 3. Scale buys to available cash, including costs.

        cost_multiplier = (
            (1 + self.slippage_rate)
            * (1 + self.commission_rate)
        )

        required_cash = sum(
            amount * cost_multiplier
            for _, _, amount in buy_requests
        )

        scale = (
            min(
                1.0,
                max(0.0, self.cash - 1e-6)
                / required_cash
            )
            if required_cash > 0
            else 1.0
        )

        for ticker, price, amount in buy_requests:

            actual_amount = amount * scale

            if actual_amount > 1e-6:

                buy_notional += self.execute(
                    date,
                    ticker,
                    "BUY",
                    actual_amount / price,
                    price
                )

            if amount - actual_amount > 1e-6:

                self.record_unfilled(
                    date,
                    ticker,
                    "BUY",
                    amount - actual_amount,
                    "cash_and_cost_constraint"
                )

        nav_after, new_values, _ = self.value(
            market,
            "adj_open"
        )

        costs = sum(
            trade["total_cost"]
            for trade in self.trades[trade_start:]
        )

        accounting_error = (
            nav_before - nav_after - costs
        )

        if abs(accounting_error) > max(
            0.01,
            nav_before * 1e-10
        ):

            raise RuntimeError(
                f"Rebalance accounting error: {accounting_error}"
            )

        actual_weights = {
            ticker: value / nav_after
            for ticker, value in new_values.items()
        }

        all_tickers = (
            set(targets)
            | set(actual_weights)
        )

        tracking_error_l1 = sum(
            abs(
                actual_weights.get(ticker, 0.0)
                - targets.get(ticker, 0.0)
            )
            for ticker in all_tickers
        )

        self.rebalance_records.append({
            "signal_date": signal_date,
            "execution_date": date,
            "nav_before": nav_before,
            "nav_after": nav_after,
            "buy_notional": buy_notional,
            "sell_notional": sell_notional,
            "total_cost": costs,
            "two_way_turnover": (
                buy_notional + sell_notional
            ) / nav_before,
            "half_turnover": (
                buy_notional + sell_notional
            ) / (2 * nav_before),
            "cash_after": float(self.cash),
            "cash_weight": float(self.cash / nav_after),
            "active_positions": len(self.positions),
            "maximum_actual_weight": max(
                actual_weights.values(),
                default=0.0
            ),
            "target_tracking_error_l1": tracking_error_l1,
            "unfilled_order_count": (
                len(self.unfilled) - unfilled_start
            ),
            "accounting_error": accounting_error
        })

    def mark_close(self, date, market):

        for ticker in list(self.positions):

            if ticker in market.index:

                price = float(
                    market.loc[ticker, "adj_close"]
                )

                if self.valid_price(price):
                    self.last_marks[ticker] = price

        nav, values, stale_count = self.value(
            market,
            "adj_close"
        )

        if nav <= 0:
            raise RuntimeError("Non-positive NAV.")

        if self.cash < -1e-5:
            raise RuntimeError("Negative cash.")

        previous_nav = (
            self.daily_records[-1]["nav"]
            if self.daily_records
            else self.initial_capital
        )

        self.daily_records.append({
            "date": pd.Timestamp(date),
            "nav": nav,
            "cash": float(self.cash),
            "stock_value": float(sum(values.values())),
            "daily_return": nav / previous_nav - 1,
            "cumulative_return": (
                nav / self.initial_capital - 1
            ),
            "cash_weight": float(self.cash / nav),
            "active_positions": len(self.positions),
            "stale_mark_count": stale_count
        })

        for ticker, value in values.items():

            self.holdings_records.append({
                "date": pd.Timestamp(date),
                "ticker": ticker,
                "adjusted_units": self.positions[ticker],
                "market_value": value,
                "weight": value / nav
            })


def calculate_performance(nav_table, annual_days=252):

    returns = nav_table["daily_return"].to_numpy(
        dtype=float
    )

    nav = nav_table["nav"].to_numpy(dtype=float)

    initial_nav = nav[0] / (1 + returns[0])

    total_return = nav[-1] / initial_nav - 1

    cagr = (
        nav[-1] / initial_nav
    ) ** (annual_days / len(nav)) - 1

    annual_volatility = (
        np.std(returns, ddof=1)
        * np.sqrt(annual_days)
    )

    sharpe = (
        np.mean(returns)
        / np.std(returns, ddof=1)
        * np.sqrt(annual_days)
        if np.std(returns, ddof=1) > 0
        else np.nan
    )

    nav_with_initial = np.concatenate(
        [[initial_nav], nav]
    )

    running_peak = np.maximum.accumulate(
        nav_with_initial
    )

    drawdown = nav_with_initial / running_peak - 1

    return {
        "initial_nav": float(initial_nav),
        "final_nav": float(nav[-1]),
        "total_return": float(total_return),
        "cagr": float(cagr),
        "annualized_volatility": float(annual_volatility),
        "sharpe_ratio_rf_zero": float(sharpe),
        "maximum_drawdown": float(drawdown.min()),
        "positive_day_ratio": float(
            np.mean(returns > 0)
        ),
        "trading_days": int(len(nav))
    }
