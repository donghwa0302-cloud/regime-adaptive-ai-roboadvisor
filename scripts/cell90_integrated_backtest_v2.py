"""Version the integrated report with the approved reference-notional turnover."""
from collections import Counter
from pathlib import Path
from shutil import copyfileobj

import numpy as np
import pandas as pd

import cell90_integrated_backtest as v1
from src.integrated_strategy import ALLOCATIONS, SELECTIONS, build_strategy_comparison_matrix, calculate_observed_effect_differences

ROOT=v1.ROOT
old=v1.old
common=v1.common
SOURCE=ROOT/"results/integrated_strategy/cell90"
OUT=ROOT/"results/integrated_strategy/cell90_v3"
CP=ROOT/"checkpoints/cell90_checkpoint_v3.json"
PRIOR=ROOT/"checkpoints/cell90_checkpoint.json"


def snapshot():
    return {p:h for p,h in v1.protect().items()
            if not p.startswith(old.rel(OUT)+"/")} | {
        old.rel(p):old.sha(p) for p in SOURCE.rglob("*") if p.is_file()}


def reference_turnover():
    turn=pd.read_csv(SOURCE/"20_turnover_comparison.csv",parse_dates=["execution_date","signal_date"])
    perf=pd.read_csv(SOURCE/"14_performance_summary.csv")
    saved=pd.read_csv(v1.history.R/"12_performance_summary.csv")
    weights=pd.read_parquet(SOURCE/"historical_portfolio/06_actual_holding_snapshots.parquet")
    ledger=pd.read_parquet(SOURCE/"12_trade_ledger.parquet")
    checks=[]
    for name in v1.EXISTING[:3]:
        for cost in v1.BASIS:
            scope=turn.strategy_id.eq(name)&turn.cost_basis.eq(cost)
            snap=weights.loc[weights.strategy_id.eq(name)&weights.cost_basis.eq(cost)&weights.snapshot_type.eq("B_PRE_OPEN")]
            nav=snap.groupby("execution_date").portfolio_nav.first()
            trade=ledger.loc[ledger.strategy_id.eq(name)&ledger.cost_basis.eq(cost)]
            for side in ("BUY","SELL"):
                notional=trade.loc[trade.side.eq(side)].groupby("date").reference_notional.sum().reindex(nav.index,fill_value=0.)
                turn.loc[scope,side.lower()+"_turnover"]=turn.loc[scope,"execution_date"].map(notional/nav)
            turn.loc[scope,"two_way_turnover"]=turn.loc[scope,"buy_turnover"]+turn.loc[scope,"sell_turnover"]
            turn.loc[scope,"one_way_turnover"]=turn.loc[scope,"two_way_turnover"]/2
            subset=turn.loc[scope]
            identifier=perf.strategy_id.eq(name)&perf.cost_basis.eq(cost)
            approved=saved.loc[saved.strategy_id.eq(name+"_"+cost)].iloc[0]
            a=subset.two_way_turnover.mean()
            b=subset.one_way_turnover.mean()
            perf.loc[identifier,["average_monthly_two_way_turnover","average_monthly_one_way_turnover"]]=[a,b]
            ok=(len(subset)==22 and np.isclose(a,approved.mean_two_way_turnover,atol=1e-8,rtol=1e-6)
                and np.isclose(b,approved.mean_one_way_turnover,atol=1e-8,rtol=1e-6))
            checks.append(dict(check=f"{name} {cost} reference turnover matches Cell 88",status="PASS" if ok else "FAIL",
                               detail=f"Two-way mean difference {a-approved.mean_two_way_turnover:.9g}"))
    turn["turnover_basis"]="SIGNED_SIDE_REFERENCE_NOTIONAL_OVER_PRE_OPEN_NAV"
    return perf,turn,pd.DataFrame(checks)


def revised_figure(net):
    from matplotlib import pyplot as plt
    a=build_strategy_comparison_matrix(net,"average_monthly_two_way_turnover")*100
    fig,ax=plt.subplots(figsize=(7.4,4.8))
    image=ax.imshow(a,cmap="GnBu")
    ax.set_xticks(range(3),ALLOCATIONS)
    ax.set_yticks(range(3),SELECTIONS)
    ax.set_title("2025-01-02 to 2026-11-30 | Net | reference notional",loc="left",fontsize=9)
    fig.suptitle("Monthly two-way turnover",fontweight="bold")
    pivot=(a.to_numpy().max()+a.to_numpy().min())/2
    for i,j in np.ndindex(a.shape):
        ax.text(j,i,f"{a.iloc[i,j]:.2f}%",ha="center",va="center",
                color="white" if a.iloc[i,j]>pivot else "#122241")
    fig.colorbar(image,ax=ax,shrink=.8)
    fig.tight_layout()
    with (OUT/"figures/08_turnover_matrix_3x3.png").open("xb") as stream:
        fig.savefig(stream,dpi=140,format="png",bbox_inches="tight")
    plt.close(fig)


def main():
    if OUT.exists() or CP.exists():
        raise FileExistsError("Existing revision")
    common.sys.stdout.reconfigure(encoding="utf-8")
    before=snapshot()
    prev=old.read(PRIOR)
    if not all(before.get(old.rel(SOURCE/p))==h for p,h in prev["files"].items()):
        raise ValueError("Cell 90 first output integrity mismatch")
    if not all(before.get(p)==h for p,h in prev["source_sha256"].items()):
        raise ValueError("Cell 90 first source integrity mismatch")
    perf,turn,verified=reference_turnover()
    net=perf.loc[perf.cost_basis.eq("Net")]
    matrix=[]
    effects=[]
    for mode in v1.BASIS:
        for metric in v1.METRICS:
            a=build_strategy_comparison_matrix(perf.loc[perf.cost_basis.eq(mode)],metric)
            matrix.extend(dict(cost_basis=mode,metric=metric,selection=s,**a.loc[s].to_dict()) for s in SELECTIONS)
            if mode=="Net":
                effects.extend(dict(metric=metric,**r) for r in calculate_observed_effect_differences(a))
    effects=pd.DataFrame(effects)
    stability=pd.read_csv(SOURCE/"22_holding_stability_summary.csv")
    stability["hysteresis_retained_rank_21_30"]=stability.hysteresis_retained_rank_21_30.where(stability.selection.eq("Hysteresis")).astype("Int64")
    pareto=v1.profit_ranks(net)
    reference=pd.read_csv(SOURCE/"28_existing_strategy_reconciliation.csv")
    changed={
        "14_performance_summary.csv":perf,"15_strategy_matrix.csv":pd.DataFrame(matrix),
        "16_selection_effect_comparison.csv":effects[["metric","selection","allocation","selection_within_allocation","selection_effect"]],
        "17_allocation_effect_comparison.csv":effects[["metric","selection","allocation","allocation_within_selection","allocation_effect"]],
        "18_interaction_difference.csv":effects,"20_turnover_comparison.csv":turn,
        "22_holding_stability_summary.csv":stability,"26_pareto_comparison.csv":pareto}
    exclude=set(changed)|{"03_integrated_policy.json","30_original_file_integrity.csv","31_validation_results.csv",
                          "32_dashboard_data_catalog.json","33_presentation_notes.md","34_cell90_summary.json",
                          "figures/08_turnover_matrix_3x3.png"}
    OUT.mkdir(parents=True)
    for p in SOURCE.rglob("*"):
        name=p.relative_to(SOURCE)
        if p.is_file() and name.as_posix() not in exclude:
            destination=OUT/name
            destination.parent.mkdir(parents=True,exist_ok=True)
            with p.open("rb") as a,destination.open("xb") as b:
                copyfileobj(a,b)
    revised_figure(net)
    after=snapshot()
    keys=sorted(set(before)|set(after))
    integrity=pd.DataFrame(dict(relative_path=p,before=before.get(p),after=after.get(p),unchanged=before.get(p)==after.get(p)) for p in keys)
    checks=pd.read_csv(SOURCE/"31_validation_results.csv")
    checks=pd.concat([checks,verified,pd.DataFrame([
        dict(check="Version 2 preserved first output and protected project files",status="PASS" if before==after else "FAIL",
             detail=len(keys)),
        dict(check="Version 2 report correction",status="WARNING",
             detail="First output used execution notional for stored Top20 paths; revised outputs use frozen reference notional. NAV, returns and trades unchanged.")])],ignore_index=True)
    changed.update({"30_original_file_integrity.csv":integrity,"31_validation_results.csv":checks})
    for file,frame in changed.items():
        v1.save_table(frame,OUT/file)
    policy=old.read(SOURCE/"03_integrated_policy.json")
    policy["turnover_basis"]="buy and sell reference notional before slippage divided by pre-open portfolio NAV"
    old.dump(OUT/"03_integrated_policy.json",policy)
    catalog=old.read(SOURCE/"32_dashboard_data_catalog.json")
    for file,frame in changed.items():
        catalog["tables"][file]=dict(rows=len(frame),columns=list(frame.columns))
    catalog["revision"]="Frozen reference-notional turnover for all paths; original v1 preserved"
    old.dump(OUT/"32_dashboard_data_catalog.json",catalog)
    with (OUT/"33_presentation_notes.md").open("x",encoding="utf8") as f:
        f.write(v1.write_notes(net,pareto,effects,stability,prev["completed_new_paths"]))
    count=Counter(checks.status)
    core = {k:v for k,v in prev.items() if k not in ("files","source_sha256")}
    summary=dict(core,status="FAIL" if count["FAIL"] else "BLOCKED" if count["BLOCKED"] else "PASS_WITH_LIMITATIONS",
                 checks=dict(count),total_checks=len(checks),output=old.rel(OUT),checkpoint=old.rel(CP),
                 protected_files=len(keys),original_files_modified=int((~integrity.unchanged).sum()),
                 predecessor=old.rel(PRIOR),turnover_revision="reference notional, verified against Cell 88")
    old.dump(OUT/"34_cell90_summary.json",summary)
    outputs={p.relative_to(OUT).as_posix():old.sha(p) for p in OUT.rglob("*") if p.is_file()}
    old.dump(CP,dict(**summary,files=outputs,source_sha256={**prev["source_sha256"],
                                                         old.rel(Path(__file__)):old.sha(Path(__file__))}))
    print("Cell 90 revised",summary["status"],dict(count),"files",len(outputs),"protected",len(keys))
    print(verified.to_string(index=False))
    print(build_strategy_comparison_matrix(net,"average_monthly_two_way_turnover"))


if __name__=="__main__":
    main()
