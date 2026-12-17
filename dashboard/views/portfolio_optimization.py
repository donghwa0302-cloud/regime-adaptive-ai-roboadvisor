"""Compare historical target allocations, risk and strategy diagnostics."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .. import portfolio_data as pdx
from ..components import kpi, number, page_title, percent, percentage_points
from ..data_loader import DataError
from ..theme import COLORS, STRATEGY_COLORS, style_chart

SECTIONS = ("Portfolio Allocation", "Risk Estimation", "Optimization & Calibration", "Strategy Comparison")
NAMES = {"Equal Weight": "AI Equal Weight", "Alpha Weighted": "Alpha Weight",
         "Minimum Variance": "Minimum Variance", "Mean Variance": "AI MVO"}
EW = STRATEGY_COLORS["AI_Equal_Weight_Net"]
MVO = STRATEGY_COLORS["AI_MVO_Net"]


def plot(fig, key, height=370):
    style_chart(fig)
    fig.update_layout(height=height, margin={"l": 42, "r": 20, "t": 36, "b": 35})
    st.plotly_chart(fig, theme=None, key=key, config={"displayModeBar": False})


def table(frame, decimals=(), digits=4, **kwargs):
    display = frame.copy()
    for col in decimals:
        display[col] = display[col].map(lambda value: percent(value, digits))
    for col in display.columns[display.isna().any()]:
        display[col] = display[col].astype(object).where(display[col].notna(), "N/A").astype(str)
    st.dataframe(display, width="stretch", **kwargs)


def names(positions):
    return positions["name"] + " · " + positions["ticker"]


def cards(positions, stats):
    values = (("Investment Candidates", len(positions), "저장 AI Top20"),
              ("Active Holdings", stats["active_positions"], "허용오차를 초과하는 목표 비중"),
              ("Expected Return (20D)", percent(stats["expected_return_20d"], 4), "역사적 저장 보정 기대수익률"),
              ("Expected Annualized Volatility", percent(stats["annualized_volatility"], 4), "저장 공분산 기반 사전 추정"))
    for col, (label, value, detail) in zip(st.columns(4), values, strict=True):
        with col:
            kpi(label, number(value) if isinstance(value, (float, int, np.number)) else value, detail)


def weight_bars(positions, cfg, mode):
    fig = go.Figure()
    for group, key, color in (("AI Equal Weight", "equal_weight", EW), ("AI MVO", "optimal_weight", MVO)):
        if mode == "비교" or group == mode:
            fig.add_bar(x=positions[key], y=names(positions), orientation="h", name=group,
                        marker_color=color, hovertemplate="%{y}<br>%{x:.4%}<extra>%{fullData.name}</extra>")
    if mode != "AI Equal Weight":
        fig.add_vline(x=cfg["maximum_stock_weight"], line_dash="dot", line_color=COLORS["muted"],
                      annotation_text=f'MVO 상한 {percent(cfg["maximum_stock_weight"], 0)}')
    fig.update_layout(barmode="group")
    fig.update_xaxes(tickformat=".0%", range=[0, cfg["maximum_stock_weight"] * 1.16])
    fig.update_yaxes(autorange="reversed")
    plot(fig, "portfolio_weights_bars", 610)


def allocation(positions, cfg, selected, sectors, concentration):
    st.subheader("Portfolio Allocation")
    entry = st.text_input("투자 원금 (원)", value=f"{pdx.CAPITAL:,}", key="portfolio_capital",
                          help="원금에 저장 목표 비중을 곱하여 배분액을 표시합니다.")
    try:
        amount = pdx.parse_capital(entry)
        export = pdx.allocation_export(positions, selected, amount)
    except (ValueError, DataError):
        st.warning("투자 원금은 0보다 큰 유한한 원화 금액을 입력해 주십시오.")
        export = None
    data = positions[["ai_rank", "name", "ticker", "sector", pdx.sd.FORECAST, pdx.MU, "equal_weight", "optimal_weight"]].copy()
    data["target"] = "N/A" if export is None else export["target_krw"].map(lambda v: f"{v:,.0f}")
    columns = ["AI Rank", "종목명", "종목코드", "섹터", "Transformer 예측 (20D)", "저장 보정 기대수익률 (20D)",
               "EW Weight", "MVO Weight", "목표 투자금액 (원)"]
    table(data.set_axis(columns, axis=1), decimals=columns[4:8], hide_index=True)
    if export is not None:
        cutoff = positions["date"].iloc[0].date().isoformat()
        st.download_button("목표 배분표 CSV", export.to_csv(index=False).encode("utf-8-sig"), mime="text/csv",
                           file_name=f"T01_{selected.replace(' ', '_')}_{cutoff}.csv", key="portfolio_download")
    st.caption("목표 투자금액은 원금 × 저장 비중이며 원 단위로 표시합니다. 거래비용·슬리피지·정수 주식 수·잔여 현금은 계산에서 제외합니다. "
               "목표액과 목표 비중은 체결금액·체결 후 비중·실제 보유 수량과 구분됩니다. 이 화면은 주문 없이 배분액만 표시합니다.")
    st.markdown("**종목별 목표 비중**")
    mode = st.radio("비중 차트", ("비교", *pdx.LIVE), horizontal=True, key="portfolio_weight_view")
    weight_bars(positions, cfg, mode)
    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown("**섹터 목표 비중**")
        fig = go.Figure()
        for key, label, color in (("equal_weight", "AI Equal Weight", EW), ("optimal_weight", "AI MVO", MVO)):
            fig.add_bar(y=sectors.index, x=sectors[key], name=label, orientation="h", marker_color=color,
                        hovertemplate="%{y}<br>%{x:.4%}<extra>%{fullData.name}</extra>")
        fig.add_vline(x=cfg["maximum_sector_weight"], line_dash="dot", annotation_text="MVO 상한")
        fig.update_layout(barmode="group")
        fig.update_xaxes(tickformat=".0%")
        fig.update_yaxes(autorange="reversed")
        plot(fig, "portfolio_sector_chart")
    with col2:
        st.markdown(f"**{NAMES[selected]} · 종목별 목표 비중**")
        weight = positions[pdx.WEIGHTS[selected]]
        active = weight.gt(cfg["weight_tolerance"])
        fig = go.Figure(go.Pie(labels=names(positions[active]), values=weight[active], hole=.66, sort=False,
                               marker={"colors": [EW, MVO, "#A78BFA", "#FBBF24", "#2DD4BF", "#FB7185", "#38BDF8",
                                                  "#94A3B8", "#34D399", "#60A5FA"]},
                               hovertemplate="%{label}<br>%{value:.4%}<extra></extra>", textinfo="none"))
        plot(fig, "portfolio_donut")
    summary = sectors[["candidate_count", "candidate_share", "equal_weight", "optimal_weight", "mvo_minus_equal"]].copy()
    summary["mvo_minus_equal"] = summary["mvo_minus_equal"].map(lambda value: percentage_points(value, 4))
    headings = ["후보 종목 수", "후보 수 비중", "EW 비중", "MVO 비중", "MVO − EW (%p)"]
    table(summary.set_axis(headings, axis=1), decimals=headings[1:4])
    st.caption(f'MVO 종목별 목표 상한 {percent(cfg["maximum_stock_weight"], 0)}, 섹터별 목표 상한 '
               f'{percent(cfg["maximum_sector_weight"], 0)}. 동일가중에는 MVO 섹터 상한을 별도로 강제하지 않았습니다. '
               "이 표의 동일가중 섹터 최대치는 해당 기준일 스냅샷의 결과입니다.")
    st.subheader("Portfolio Concentration")
    detail = concentration.loc[list(pdx.LIVE.values())].rename(index=NAMES).round(6)
    detail.columns = ["활성 종목", "최대 종목 비중", "최대 섹터 비중", "HHI", "유효 종목 수"]
    table(detail, decimals=detail.columns[1:3])
    st.caption("HHI = Σw², 유효 종목 수 = 1 ÷ HHI. 공분산을 고려한 MVO의 변동성 감소와 종목 수 기준 분산은 별개의 지표입니다.")


def heatmap(matrix, positions, title, extent, key):
    labels = positions["ticker"].tolist()
    stocks = names(positions).tolist()
    hover = [[f"{a}<br>{b}" for b in stocks] for a in stocks]
    fig = go.Figure(go.Heatmap(z=matrix, x=labels, y=labels, customdata=hover,
                               colorscale=[[0, "#FDA4AF"], [.5, "#15233C"], [1, "#38BDF8"]], zmin=-extent, zmax=extent,
                               hovertemplate="%{customdata}<br>%{z:.7g}<extra></extra>"))
    fig.update_layout(title=title)
    fig.update_xaxes(type="category", tickangle=-60, dtick=1)
    fig.update_yaxes(type="category", autorange="reversed", dtick=1)
    plot(fig, key, 480)


def risk(positions, cutoff):
    cfg, saved = pdx.risk_context()
    st.subheader("Risk Estimation")
    st.caption(f'{cutoff} 기준 · 수정종가 단순수익률 · {cfg["lookback_trading_days"]}거래일 · '
               f'공통 유효 {saved["complete_observations"]}일 / 최소 {cfg["minimum_complete_observations"]}일 · '
               f'{saved["stock_count"]}종목 · Complete case')
    st.caption(f'저장 수익률 기간 {saved["return_start_date"][:10]} ~ {saved["return_end_date"][:10]}. '
               "거래 가능 가격 쌍을 사용하고 결측을 보간하지 않습니다.")
    left, right = st.columns(2)
    with left:
        unit = st.radio("공분산 및 위험 단위", tuple(pdx.UNITS), index=1, horizontal=True, key="risk_horizon")
    with right:
        kind = st.radio("행렬", ("Covariance", "Correlation"), horizontal=True, key="risk_matrix_kind")
    arrays = pdx.risk_matrices(positions, cutoff, unit)
    suffix = pdx.UNITS[unit]
    cov = [arrays[f"{name}_cov_{suffix}"] for name in ("sample", "lw")]
    corr = [arrays[f"{name}_correlation"] for name in ("sample", "lw")]
    diagnostics = pd.DataFrame([pdx.covariance_stats(m) for m in cov], index=["Sample", "Ledoit–Wolf"])
    st.metric("Ledoit–Wolf Shrinkage", number(arrays["shrinkage"].item(), 6))
    diagnostics = diagnostics.rename(columns={"minimum_eigenvalue": "최소 고유값", "maximum_eigenvalue": "최대 고유값",
                                              "condition_number": "Condition Number", "symmetric": "대칭",
                                              "positive_semidefinite": "양의 준정부호"})
    table(diagnostics)
    st.caption(f"고유값은 {unit} 공분산 기준입니다. Sample은 MLE(ddof=0)를 사용합니다. "
               "축소 공분산은 (1 − α) × Sample + α × (평균 분산 × 단위행렬)입니다. "
               "조건수 감소는 수치적 안정성을 보여주며 미래 위험 예측 정확도에 대한 독립 검증은 없습니다.")
    sample, lw = cov if kind == "Covariance" else corr
    extent = max(np.abs(sample).max(), np.abs(lw).max()) if kind == "Covariance" else 1
    difference = lw - sample
    label = unit if kind == "Covariance" else "무단위"
    left, right = st.columns(2)
    with left:
        heatmap(sample, positions, f"Sample {kind} · {label}", extent, "risk_sample_matrix")
    with right:
        heatmap(lw, positions, f"Ledoit–Wolf {kind} · {label}", extent, "risk_lw_matrix")
    heatmap(difference, positions, f"Ledoit–Wolf − Sample · {kind}", float(np.abs(difference).max()) or 1,
            "risk_matrix_difference")
    st.caption("두 원본 행렬은 동일 색상 범위를 사용하며 차이 패널은 별도 범위를 사용합니다. 상관계수는 기간 배율에 불변입니다.")
    with st.expander("저장 종목 위험 요약"):
        stored = pdx.stock_risk(positions, cutoff)
        cols = ("ai_rank", "ticker", "name", "valid_return_count", "missing_return_count")
        vol_suffix = {"Daily": "daily", "20D": "20d", "Annual": "annual"}[unit]
        values = (f"sample_{vol_suffix}_volatility", f"lw_{vol_suffix}_volatility")
        volatility_labels = (f"Sample 변동성 ({unit})", f"Ledoit–Wolf 변동성 ({unit})")
        table(stored[[*cols, *values]].rename(columns={"ai_rank": "AI Rank", "ticker": "종목코드", "name": "종목명",
                                                      "valid_return_count": "유효 수익률", "missing_return_count": "결측 수익률",
                                                      **dict(zip(values, volatility_labels, strict=True))}),
              decimals=volatility_labels, hide_index=True)
    st.subheader("Portfolio Risk Contribution")
    rows = pdx.contributions(positions, cov[1])
    vol = rows.groupby("portfolio", sort=False).agg(volatility=("volatility", "first"), component_sum=("crc", "sum"))
    table(vol.rename(columns={"volatility": "예상 변동성", "component_sum": "CRC 합계"}),
          decimals=("예상 변동성", "CRC 합계"))
    detail = rows[["portfolio", "ai_rank", "ticker", "name", "mrc", "crc", "risk_share"]].copy()
    for key in ("mrc", "crc", "risk_share"):
        detail[key] = detail[key].map(lambda x: percent(x, 5))
    table(detail.set_axis(["전략", "AI Rank", "종목코드", "종목명", "MRC", "CRC", "위험 기여율"], axis=1), hide_index=True)
    st.caption(f"{unit} Ledoit–Wolf 기준. 분산 = wᵀΣw, 변동성 = √(wᵀΣw), MRC = Σw ÷ 변동성, CRC = w × MRC. "
               "위험 기여율은 CRC ÷ 변동성입니다. 음의 값도 유지하며 투자 비중과 구분합니다. "
               f'20D와 연환산 공분산은 일별 공분산 × {cfg["prediction_horizon"]} 및 × {cfg["annual_trading_days"]}의 '
               "선형 시간 환산 가정을 따릅니다.")


def optimization(cfg):
    st.subheader("Expected Return Calibration")
    values = pdx.calibration()
    counts = pdx.portfolio_table("calibration_yearly")
    st.caption(f'Validation {values["calibration_dates"]}거래일 · {values["calibration_samples"]:,}개 표본 · '
               f'일별 최소 {cfg["calibration_minimum_stocks"]}종목')
    st.write("거래일별 전체 예측 순위에서 평균 순위 백분위 p를 구해 20거래일 실현수익률을 회귀합니다. "
             "일별 회귀계수를 동일하게 평균하고, 음의 평균 기울기는 0으로 제한한 뒤 축소합니다.")
    params = pd.DataFrame([{"Intercept": values["intercept"], "Raw slope": values["raw_slope"],
                            "Slope shrinkage": values["slope_shrinkage"], "Calibrated slope": values["calibrated_slope"]}])
    table(params, hide_index=True)
    st.markdown("**μ = 절편 + 보정 기울기 × (p − 0.5), p ∈ [0, 1]**")
    deciles = pdx.portfolio_table("calibration_decile_summary")
    fig = go.Figure()
    for key, label, color in (("raw_prediction", "Transformer 원본 예측", MVO),
                              ("calibrated_return", "백분위 기준 보정값", EW),
                              ("actual_return", "실현 선행수익률", "#FBBF24")):
        fig.add_scatter(x=deciles["decile"], y=deciles[key], name=label, mode="lines+markers", line_color=color)
    fig.update_xaxes(title="Validation 예측 순위 10분위", dtick=1)
    fig.update_yaxes(title="20거래일 수익률", tickformat=".2%")
    plot(fig, "calibration_deciles")
    with st.expander("기간별 회귀 계수"):
        table(counts, hide_index=True)
    audit = pdx.legacy_alpha()
    with st.expander("역사적 Alpha Score 감사"):
        st.write("T01의 역사적 배분은 0~1 백분위를 기대하는 회귀식에 기존 Alpha Score a = 2p − 1 "
                 "(−1~1)를 입력했습니다. 차이는 저장 보정값에서 정상 백분위 적용 진단값을 뺀 값입니다.")
        st.write(f'Top20 평균 차이 **{audit["top20_mean_expected_return_difference"] * 10_000:+.4f} bp** · '
                 f'20위 차이 **{audit["top20"][-1]["expected_return_difference"] * 10_000:+.4f} bp**.')
        st.write("화면의 역사적 보정 기대수익률과 투자 비중은 저장값입니다. 분기별 OOS는 0~1 백분위를 사용했으며 "
                 "향후 승인된 신규 추론도 동일한 백분위 정의를 적용합니다.")
    st.subheader("Mean-Variance Optimization")
    st.markdown("**최대화　wᵀμ − (λ ÷ 2) × wᵀΣw**")
    st.caption(f'Σ는 {cfg["covariance_horizon"]}거래일 Ledoit–Wolf 공분산이며 λ = {cfg["risk_aversion"]:g}입니다. '
               f'비중 합계 1 · Long-only · 종목 {percent(cfg["minimum_stock_weight"], 0)}~'
               f'{percent(cfg["maximum_stock_weight"], 0)} · 섹터 목표 상한 {percent(cfg["maximum_sector_weight"], 0)}.')
    diag = pdx.portfolio_json("optimizer_diagnostics")["Mean Variance"]
    st.write("HiGHS 선형계획으로 제약 실현 가능성을 확인했습니다. 제약을 충족하는 동일가중을 초기점으로 쓰고, "
             "충족하지 못하면 선형계획 해를 사용합니다. SLSQP는 최대화 목적함수에 음수를 붙여 최소화합니다.")
    st.caption(f'SLSQP ftol {cfg["optimizer_ftol"]:.0e} · 최대 반복 {cfg["optimizer_maxiter"]:,} · '
               f'비중 검증 허용오차 {cfg["weight_tolerance"]:.0e}')
    table(pd.DataFrame([{"저장 수렴": "성공" if diag["success"] else "실패", "반복": diag["iterations"],
                         "최소화 목적함수": diag["objective"], "솔버 메시지": diag["message"],
                         "저장 제약 검증": "PASS" if all(diag["constraint_checks"].values()) else "FAIL"}]), hide_index=True)


def comparison(settings, stats, concentration, cfg):
    st.subheader("Strategy Comparison · 사전 추정")
    diag = pdx.portfolio_json("optimizer_diagnostics")
    saved = stats.join(concentration[["max_sector_weight"]])
    saved["constraint_checks"] = ["MVO 제약 미적용" if k == "Equal Weight" else
                                 "PASS" if all(diag[k]["constraint_checks"].values()) else "FAIL" for k in saved.index]
    fields = ["expected_return_20d", "volatility_20d", "annualized_volatility", "active_positions", "maximum_weight",
              "max_sector_weight", "effective_number_of_stocks", "constraint_checks"]
    labels = ["20D 보정 기대수익률", "20D 예상 변동성", "연환산 예상 변동성", "활성 종목", "최대 종목 비중",
              "최대 섹터 비중", "유효 종목 수", "저장 제약 검증"]
    table(saved[fields].rename(index=NAMES).set_axis(labels, axis=1), decimals=(*labels[:3], *labels[4:6]))
    fig = go.Figure()
    for (name, row), color in zip(saved.iterrows(), (EW, "#FBBF24", "#A78BFA", MVO), strict=True):
        fig.add_scatter(x=[row["volatility_20d"]], y=[row["expected_return_20d"]], name=NAMES[name],
                        mode="markers", marker={"color": color, "size": 11},
                        hovertemplate="예상 변동성 %{x:.4%}<br>보정 기대수익률 %{y:.4%}<extra>%{fullData.name}</extra>")
    fig.update_xaxes(title="20D 예상 변동성", tickformat=".2%")
    fig.update_yaxes(title="20D 보정 기대수익률", tickformat=".3%")
    plot(fig, "strategy_risk_return")
    st.caption("저장된 네 전략 지점입니다. Alpha Weight와 Minimum Variance는 비교용입니다.")
    st.subheader("Risk Aversion Sensitivity")
    data = pdx.portfolio_table("risk_aversion_sensitivity")
    selected = data[data["production_setting"]]
    fig = go.Figure()
    for rows, mode, color, name in ((data, "lines+markers", COLORS["muted"], "저장 민감도"),
                                    (selected, "markers", MVO, f'동결 λ = {cfg["risk_aversion"]:g}')):
        fig.add_scatter(x=rows["volatility_20d"], y=rows["expected_return_20d"], mode=mode, marker={"color": color, "size": 10},
                        name=name, text=rows["risk_aversion"], hovertemplate="λ %{text}<br>%{x:.4%} 위험<br>%{y:.4%} 기대수익률<extra></extra>")
    fig.update_xaxes(title="20D 예상 변동성", tickformat=".3%")
    fig.update_yaxes(title="20D 보정 기대수익률", tickformat=".3%")
    plot(fig, "risk_aversion_sensitivity")
    headers = {"risk_aversion": "위험회피계수 λ", "expected_return_20d": "20D 보정 기대수익률",
               "volatility_20d": "20D 예상 변동성", "annualized_volatility": "연환산 예상 변동성",
               "active_positions": "활성 종목", "effective_number_of_stocks": "유효 종목 수",
               "production_setting": "동결 설정"}
    table(data.rename(columns=headers), decimals=tuple(headers[k] for k in
          ("expected_return_20d", "volatility_20d", "annualized_volatility")), hide_index=True)
    st.caption("동결 λ = 3과 저장 민감도 결과를 표시합니다. 민감도는 선택 전략의 목표 비중에 영향을 주지 않습니다.")
    st.subheader("Historical OOS · 실현 성과")
    oos = pdx.oos_comparison(settings)
    start, end = settings["oos_period"]
    st.caption(f'분기별 Walk-forward · {start} ~ {end} · 초기 NAV {oos["initial_nav"].iloc[0]:,.0f}원. '
               "위 T01 스냅샷의 사전적 위험 추정과 별도입니다.")
    metrics = ["total_return", "cagr", "annualized_volatility", "sharpe_ratio", "maximum_drawdown"]
    headers = ["누적수익률", "CAGR", "연환산 실현 변동성", "Sharpe", "MDD"]
    table(oos[metrics].rename(index=lambda val: val.replace("_", " ")).set_axis(headers, axis=1),
          decimals=(*headers[:3], headers[-1]))
    st.caption("관측된 OOS에서 동일가중은 누적수익률과 Sharpe가 높았고 MVO는 실현 변동성이 낮았으나 MDD는 더 깊었습니다. "
               "동일가중 기본값은 관측된 OOS에 근거한 사후 표시 방침입니다. 신규 독립 기간에서의 우월성은 검증하지 않았습니다.")


def render(settings):
    cutoff = settings["data_cutoff"]
    page_title("Portfolio Optimization", "저장 동일가중·MVO 목표 배분, 위험 및 전략 비교", cutoff)
    positions, cfg = pdx.snapshot(settings)
    stats = pdx.strategy_stats()
    st.caption("T01 역사적 스냅샷 · 20거래일 보정 기대수익률")
    selected = pdx.LIVE[st.radio("표시 전략", tuple(pdx.LIVE), horizontal=True, key="portfolio_strategy")]
    cards(positions, stats.loc[selected])
    section = st.radio("포트폴리오 분석 구획", SECTIONS, horizontal=True, key="portfolio_section", label_visibility="collapsed")
    if section in (SECTIONS[0], SECTIONS[3]):
        sectors = pdx.sector_data(positions, cfg["weight_tolerance"])
        concentration = pdx.concentration(positions, sectors, cfg["weight_tolerance"])
        if section == SECTIONS[0]:
            allocation(positions, cfg, selected, sectors, concentration)
        else:
            comparison(settings, stats, concentration, cfg)
    elif section == SECTIONS[1]:
        risk(positions, cutoff)
    else:
        optimization(cfg)
    with st.expander("연구 방법론 및 한계"):
        st.markdown("- 기대수익률과 공분산에 추정 오차가 있으며, 20거래일·연환산 공분산은 선형 시간 환산을 가정합니다.\n"
                    "- 보정과 모델 선택에 동일 Validation 구간을 반복 활용했습니다. 중첩된 20거래일 라벨과 "
                    "역사적 Alpha Score 입력 범위 차이를 고려해야 합니다.\n"
                    "- 전체 파이프라인의 엄격한 PIT 적합성은 인증되지 않았으며 HMM·Transformer의 독립 기여도는 검증하지 않았습니다.")
