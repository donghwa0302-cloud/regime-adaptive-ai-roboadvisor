"""Restricted fractional-share merger accounting for an explicitly approved research scenario."""
from dataclasses import dataclass
from math import isfinite

import pandas as pd

from .backtest_engine import RebalanceEngine


class SettlementEvidenceError(RuntimeError):
    """A required observed input for the research valuation is unavailable."""


@dataclass(frozen=True)
class MergerTerms:
    source: str
    successor: str
    ratio: float
    effective: pd.Timestamp
    delivery: pd.Timestamp
    source_last_trade: pd.Timestamp
    old_raw_close: float
    old_adjusted_close: float

    def __post_init__(self):
        if self.source == self.successor or not self.source_last_trade < self.effective < self.delivery:
            raise ValueError("Inconsistent merger identifiers or dates")
        if not all(isfinite(v) and v > 0 for v in (self.ratio, self.old_raw_close, self.old_adjusted_close)):
            raise ValueError("Nonpositive merger ratio or reference mark")


class MergerResearchEngine(RebalanceEngine):
    """Keep the pending claim outside the original engine's liquid investable NAV."""

    def __init__(self, *args, terms, scenario, **kwargs):
        super().__init__(*args, **kwargs)
        if scenario not in ("SUCCESSOR_CLOSE", "LAST_TRADE_FIXED"):
            raise ValueError("Unknown pending valuation scenario")
        self.terms = terms
        self.scenario = scenario
        self.pending_shares = 0.0
        self.fixed_claim_value = 0.0
        self.ledger = []
        self.pending_records = []
        self._last_advance = None

    def _price(self, market, field):
        if self.terms.successor not in market.index:
            raise SettlementEvidenceError(f"Successor missing from this session: {field}")
        px = float(market.at[self.terms.successor, field])
        if not self.valid_price(px):
            raise SettlementEvidenceError(f"Invalid successor session mark: {field}")
        return px

    def advance(self, date, market):
        date = pd.Timestamp(date)
        t = self.terms
        if self._last_advance is not None:
            if date == self._last_advance:
                return
            if date < self._last_advance:
                raise ValueError("Merger dates must advance in order")
        if date == t.effective:
            old_units = self.positions.get(t.source, 0.0)
            if old_units > 0:
                old_ratio = t.old_adjusted_close / t.old_raw_close
                old_actual = old_units * old_ratio
                self.pending_shares = old_actual * t.ratio
                self.fixed_claim_value = old_actual * t.old_raw_close
                self.positions.pop(t.source)
                self.last_marks.pop(t.source, None)
                self.ledger.append(dict(date=date, event="ENTITLEMENT_CREATED", source=t.source,
                                        successor=t.successor, old_adjusted_units=old_units, old_actual_shares=old_actual,
                                        adjustment_ratio=old_ratio, entitlement_shares=self.pending_shares, exchange_ratio=t.ratio,
                                        cash_effect=0.0, transaction_cost=0.0))
        if date == t.delivery and self.pending_shares > 0:
            raw = self._price(market, "open")
            adjusted = self._price(market, "adj_open")
            if not self.can_trade(t.successor, market):
                raise SettlementEvidenceError("Successor lacks a tradable opening quote on assumed delivery")
            ratio = adjusted / raw
            old_successor = self.positions.get(t.successor, 0.0)
            acquired = self.pending_shares / ratio
            self.positions[t.successor] = old_successor + acquired
            self.last_marks[t.successor] = adjusted
            self.ledger.append(dict(date=date,event="FRACTIONAL_SHARES_DELIVERED",source=t.source,successor=t.successor,
                                    adjustment_ratio=ratio,entitlement_shares=self.pending_shares,exchange_ratio=t.ratio,
                                    new_adjusted_units=acquired,successor_units_before=old_successor,
                                    successor_units_after=old_successor+acquired, observed_raw_open=raw,
                                    observed_adjusted_open=adjusted,cash_effect=0.0,transaction_cost=0.0))
            self.pending_shares = 0.0
            self.fixed_claim_value = 0.0
        if self.pending_shares > 0 and not t.effective <= date < t.delivery:
            raise SettlementEvidenceError("Unresolved pending entitlement outside approved interval")
        self._last_advance = date

    def _claim(self, date, market, field):
        if not self.pending_shares:
            return 0.0
        if self._last_advance != pd.Timestamp(date) or not self.terms.effective <= date < self.terms.delivery:
            raise SettlementEvidenceError("Claim has no observed mark for this session")
        if self.scenario == "LAST_TRADE_FIXED":
            return self.fixed_claim_value
        return self.pending_shares * self._price(market, field)

    def rebalance(self, date, signal_date, targets, market):
        claim = self._claim(pd.Timestamp(date),market,"open")
        if self.pending_shares and self.terms.source in targets:
            # Its original target remains in the audit. The retired security is untradeable.
            if self.can_trade(self.terms.source,market):
                raise SettlementEvidenceError("Retired security unexpectedly has a tradable quote")
        super().rebalance(date,signal_date,targets,market)
        if claim:
            log = self.rebalance_records[-1]
            log["liquid_nav_before"] = log["nav_before"]
            log["liquid_nav_after"] = log["nav_after"]
            log["pending_entitlement_open"] = claim
            log["nav_before"] += claim
            log["nav_after"] += claim
            log["two_way_turnover"] = (log["buy_notional"] + log["sell_notional"]) / log["nav_before"]
            log["half_turnover"] = log["two_way_turnover"] / 2
            log["cash_weight"] = log["cash_after"] / log["nav_after"]
            log["maximum_actual_weight"] *= log["liquid_nav_after"] / log["nav_after"]

    def mark_close(self, date, market):
        date = pd.Timestamp(date)
        claim = self._claim(date, market, "close")
        previous = self.daily_records[-1]["nav"] if self.daily_records else self.initial_capital
        holdings_start = len(self.holdings_records)
        super().mark_close(date,market)
        row = self.daily_records[-1]
        row["pending_entitlement_value"] = claim
        if not claim:
            return
        row["nav"] += claim
        row["daily_return"] = row["nav"] / previous - 1
        row["cumulative_return"] = row["nav"] / self.initial_capital - 1
        row["cash_weight"] = row["cash"] / row["nav"]
        for record in self.holdings_records[holdings_start:]:
            record["weight"] = record["market_value"] / row["nav"]
        self.pending_records.append(dict(date=date,source=self.terms.source,successor=self.terms.successor,
                                         entitlement_shares=self.pending_shares, pending_value=claim,
                                         observed_successor_close=self._price(market,"close") if self.scenario=="SUCCESSOR_CLOSE" else None,
                                         tradable=False,available_cash=0.0,nav=row["nav"]))
