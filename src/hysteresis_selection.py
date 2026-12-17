"""Monthly rank buffers based on positive, settled share positions."""

from dataclasses import dataclass
from math import isfinite
from typing import Mapping

import pandas as pd


@dataclass(frozen=True)
class Selection:
    selected_stocks: tuple[str, ...]
    retained_stocks: tuple[str, ...]
    new_entries: tuple[str, ...]
    exit_candidates: tuple[str, ...]
    fallback_entries: tuple[str, ...]
    selection_audit: pd.DataFrame


def select_hysteresis_portfolio(
    current_rankings: pd.DataFrame,
    current_holdings: Mapping[str, float],
    target_count: int = 20,
    entry_rank: int = 20,
    exit_rank: int = 30,
) -> Selection:
    """Consume a single signal's stored ordinal ranks and settled share quantities.

    Rankings must contain ticker, ai_rank and is_member. Unranked and nonmember
    rows can provide context but are ineligible. Settlement claims are handled
    separately by the execution engine. Signal-day tradability is audit context.
    """
    if not 0 < target_count <= entry_rank <= exit_rank:
        raise ValueError("Invalid rank thresholds")
    if current_rankings.ticker.duplicated().any():
        raise ValueError("Duplicate ticker in signal rankings")
    if not current_rankings.ticker.str.fullmatch(r"[A-Z0-9]{6}").all():
        raise ValueError("Invalid ticker string")
    if any(not isfinite(qty) or qty < 0 for qty in current_holdings.values()):
        raise ValueError("Expected nonnegative settled share quantities")
    held = {ticker for ticker, qty in current_holdings.items() if qty > 0}
    valid = current_rankings.loc[
        current_rankings.is_member.eq(True) & current_rankings.ai_rank.notna()
    ].sort_values("ai_rank")
    ranks = valid.ai_rank
    if ranks.duplicated().any() or not (ranks.gt(0) & ranks.mod(1).eq(0)).all():
        raise ValueError("Expected unique positive stored ordinal ranks")

    retained = valid.loc[valid.ticker.isin(held) & ranks.le(exit_rank), "ticker"].tolist()
    retained = retained[:target_count]
    available = valid.loc[~valid.ticker.isin(retained)]
    initial = available.loc[available.ai_rank.le(entry_rank), "ticker"].tolist()
    initial = initial[:target_count - len(retained)]
    fallback = available.loc[available.ai_rank.gt(entry_rank), "ticker"].tolist()
    fallback = fallback[:target_count - len(retained) - len(initial)]
    selected = retained + initial + fallback
    exits = sorted(held.difference(selected))

    audit = current_rankings.set_index("ticker").reindex(
        sorted(set(current_rankings.ticker) | held)
    )
    audit["previous_actual_units"] = audit.index.map(current_holdings).fillna(0.)
    audit["decision"] = "NOT_SELECTED"
    audit.loc[exits, "decision"] = "EXIT"
    audit.loc[initial, "decision"] = "ENTRY"
    audit.loc[retained, "decision"] = "RETAIN"
    audit.loc[fallback, "decision"] = "FALLBACK"
    audit["reason"] = audit.decision.map({
        "NOT_SELECTED": "not needed or ineligible",
        "EXIT": "outside exit threshold or capacity",
        "ENTRY": "available slot within entry threshold",
        "RETAIN": "settled holding within exit threshold",
        "FALLBACK": "insufficient remaining entry-threshold candidates",
    })
    audit.loc[audit.index.isin(exits) & audit.ai_rank.isna(), "reason"] = "no current rank"
    audit.loc[audit.index.isin(exits) & audit.is_member.eq(False), "reason"] = "universe exit"
    audit["target_weight"] = audit.index.isin(selected).astype(float) / target_count
    return Selection(tuple(selected), tuple(retained),
                     tuple(t for t in selected if t not in held),
                     tuple(exits), tuple(fallback), audit.reset_index())
