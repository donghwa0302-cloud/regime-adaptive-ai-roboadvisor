"""Batch research corporate actions. The inherited order engine only sees liquid assets."""
from dataclasses import dataclass
from math import isfinite

import pandas as pd

from .backtest_engine import RebalanceEngine


class SettlementUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Action:
    event_id: str
    source: str
    successor: str | None
    effective: pd.Timestamp
    delivery: pd.Timestamp
    information: pd.Timestamp
    old_ratio: float
    old_raw_close: float
    exchange_ratio: float | None = None
    cash_per_share: float = 0.0

    def __post_init__(self):
        if not self.information <= self.effective <= self.delivery or self.source == self.successor:
            raise ValueError("Invalid action dates or identities")
        if not all(isfinite(x) and x > 0 for x in (self.old_ratio,self.old_raw_close)):
            raise ValueError("Invalid old price basis")
        if not isfinite(self.cash_per_share) or self.cash_per_share < 0:
            raise ValueError("Invalid cash consideration")
        if self.successor:
            if self.exchange_ratio is None or not isfinite(self.exchange_ratio) or self.exchange_ratio <= 0:
                raise ValueError("Invalid share consideration")
        elif self.cash_per_share <= 0 or self.exchange_ratio is not None:
            raise ValueError("Missing confirmed cash consideration")


@dataclass(frozen=True)
class Claim:
    action: Action
    shares: float
    cash: float
    fixed_stock_value: float


class BatchSettlementEngine(RebalanceEngine):
    def __init__(self,*args,actions,scenario,**kwargs):
        super().__init__(*args,**kwargs)
        if scenario not in ("SUCCESSOR_CLOSE","LAST_TRADE_FIXED"):
            raise ValueError("Unknown valuation mode")
        self.scenario=scenario
        self.actions=tuple(sorted(actions,key=lambda a:(a.effective,a.event_id)))
        if len({a.event_id for a in self.actions})!=len(self.actions) or len({a.source for a in self.actions})!=len(self.actions):
            raise ValueError("Duplicate action")
        # Coincident delivery can fund a successor retirement. Reject cyclic chains.
        edges={a.source:a.successor for a in self.actions}
        for x in edges:
            seen=set()
            while x in edges:
                if x in seen:
                    raise ValueError("Cyclic settlement chain")
                seen.add(x)
                x=edges[x]
        self.claims={}
        self.ledger=[]
        self.pending_records=[]
        self._day=None

    def _quote(self,date,market,ticker,field):
        if market.attrs.get("session_date")!=date:
            raise SettlementUnavailable("Quote outside current session")
        if ticker not in market.index:
            raise SettlementUnavailable(f"{ticker} quote missing")
        value=float(market.at[ticker,field])
        if not self.valid_price(value):
            raise SettlementUnavailable(f"{ticker} invalid {field}")
        return value

    def _marks(self,date,market,field):
        marks=[]
        for claim in self.claims.values():
            a=claim.action
            if not a.effective<=date<a.delivery:
                raise SettlementUnavailable("Unsettled claim outside approved window")
            raw=(self._quote(date,market,a.successor,field)
                 if claim.shares and self.scenario=="SUCCESSOR_CLOSE" else None)
            stock=claim.shares*raw if raw is not None else claim.fixed_stock_value
            marks.append((claim,stock+claim.cash,raw))
        return marks

    def advance(self,date,market):
        date=pd.Timestamp(date)
        if market.attrs.get("session_date")!=date:
            raise SettlementUnavailable("Invalid session for settlement")
        if self._day is not None and date<=self._day:
            if date==self._day:
                return
            raise ValueError("Sessions must advance")
        # Apply only to copies so an unavailable action cannot partially mutate a session.
        positions=self.positions.copy()
        marks=self.last_marks.copy()
        claims=self.claims.copy()
        ledger=[]
        cash=self.cash
        expired=[c for c in claims.values() if c.action.delivery<date]
        if expired:
            raise SettlementUnavailable("Missed scheduled delivery")
        def deliver(claim):
            nonlocal cash
            a=claim.action
            units=0.0; ratio=None; before=None; raw=None
            if claim.shares:
                raw=self._quote(date,market,a.successor,"open")
                adjusted=self._quote(date,market,a.successor,"adj_open")
                if not self.can_trade(a.successor,market):
                    raise SettlementUnavailable(f"{a.successor} delivery quote is not tradable")
                ratio=adjusted/raw
                units=claim.shares/ratio
                before=positions.get(a.successor,0.)
                positions[a.successor]=before+units
                marks[a.successor]=adjusted
            claims.pop(a.event_id)
            cash+=claim.cash
            ledger.append(dict(date=date,event_id=a.event_id,event="DELIVERED",source=a.source,successor=a.successor,
                               entitlement_shares=claim.shares,new_adjusted_units=units,adjustment_ratio=ratio,
                               successor_units_before=before,successor_units_after=None if before is None else before+units,
                               observed_raw_open=raw,cash_effect=claim.cash,transaction_cost=0.))
        for c in list(claims.values()):
            if c.action.delivery==date:
                deliver(c)
        due=[a for a in self.actions if a.effective==date]
        while due:
            source_set={a.successor for a in due if a.delivery==date and a.successor}
            a=next(a for a in due if a.source not in source_set)
            due.remove(a)
            units=positions.get(a.source,0.)
            if not units:
                continue
            actual=units*a.old_ratio
            claim=Claim(a,actual*a.exchange_ratio if a.successor else 0.,actual*a.cash_per_share,
                        actual*a.old_raw_close if a.successor else 0.)
            positions.pop(a.source)
            marks.pop(a.source,None)
            claims[a.event_id]=claim
            ledger.append(dict(date=date,event_id=a.event_id,event="CREATED",source=a.source,successor=a.successor,
                               old_adjusted_units=units,old_actual_shares=actual,adjustment_ratio=a.old_ratio,
                               entitlement_shares=claim.shares,cash_receivable=claim.cash,cash_effect=0.,transaction_cost=0.))
            if a.delivery==date:
                deliver(claim)
        if self.scenario=="SUCCESSOR_CLOSE":
            for c in claims.values():
                if c.shares:
                    self._quote(date,market,c.action.successor,"close")
        self.positions,self.last_marks,self.claims,self.cash=positions,marks,claims,cash
        self.ledger.extend(ledger)
        self._day=date

    def rebalance(self,date,signal_date,targets,market):
        date=pd.Timestamp(date)
        if self._day!=date:
            raise SettlementUnavailable("Session transition must precede rebalance")
        claim=sum(v for _,v,_ in self._marks(date,market,"open"))
        super().rebalance(date,signal_date,targets,market)
        if claim:
            log=self.rebalance_records[-1]
            log.update(liquid_nav_before=log["nav_before"],liquid_nav_after=log["nav_after"],pending_entitlement_open=claim)
            log["nav_before"]+=claim
            log["nav_after"]+=claim
            log["two_way_turnover"]=(log["buy_notional"]+log["sell_notional"])/log["nav_before"]
            log["half_turnover"]=log["two_way_turnover"]/2
            log["cash_weight"]=log["cash_after"]/log["nav_after"]
            log["maximum_actual_weight"]*=log["liquid_nav_after"]/log["nav_after"]

    def mark_close(self,date,market):
        date=pd.Timestamp(date)
        if self._day!=date:
            raise SettlementUnavailable("Session transition must precede valuation")
        marks=self._marks(date,market,"close")
        claim=sum(v for _,v,_ in marks)
        previous=self.daily_records[-1]["nav"] if self.daily_records else self.initial_capital
        i=len(self.holdings_records)
        super().mark_close(date,market)
        row=self.daily_records[-1]
        row["pending_entitlement_value"]=claim
        if not claim:
            return
        row["nav"]+=claim
        row["daily_return"]=row["nav"]/previous-1
        row["cumulative_return"]=row["nav"]/self.initial_capital-1
        row["cash_weight"]=row["cash"]/row["nav"]
        for h in self.holdings_records[i:]:
            h["weight"]=h["market_value"]/row["nav"]
        for c,value,raw in marks:
            self.pending_records.append(dict(date=date,event_id=c.action.event_id,source=c.action.source,
                                             successor=c.action.successor,entitlement_shares=c.shares,cash_receivable=c.cash,
                                             pending_value=value,observed_successor_close=raw,tradable=False,
                                             available_cash=0.,nav=row["nav"]))
