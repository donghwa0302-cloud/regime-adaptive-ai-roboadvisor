"""Research dashboard for the frozen economic factor pipeline."""
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from .. import factor_data as fd, regime_data as rd
from ..components import data_notice, kpi, number, page_title, percent
from ..data_loader import DataError, load_json
from ..theme import REGIME_COLORS, style_chart

SECTIONS = ("Factor Overview", "Predictive Power", "Regime Sensitivity", "Data Quality & Processing")
IC_METRICS = {"Winsorized Pearson IC": ("mean_ic", "ic"), "Spearman Rank IC": ("mean_rank_ic", "rank_ic"),
              "Raw Pearson IC": ("mean_raw_ic", "raw_ic")}
EARLIEST = date(2018, 2, 1)


def plot(fig, key, height=350):
    style_chart(fig)
    fig.update_layout(height=height, margin={"l": 32, "r": 24, "t": 30, "b": 36})
    st.plotly_chart(fig, key=key, theme=None, config={"displayModeBar": False})


def table(data, **kwargs):
    frame = data.copy()
    for column in frame.columns[frame.isna().any()]:
        frame[column] = frame[column].map(lambda value: "N/A" if pd.isna(value) else
                                          number(value, 5) if isinstance(value, float) else str(value))
    st.dataframe(frame, width="stretch", **kwargs)


def heat(data, key, *, counts=None, extent=None):
    fig = go.Figure(go.Heatmap(
        x=[str(k) for k in data.columns], y=list(data.index), z=data.to_numpy(),
        customdata=None if counts is None else counts.to_numpy(),
        colorscale="Blues" if extent is None else [[0, "#F87171"], [0.5, "#18273E"], [1, "#34D399"]],
        zmin=0 if extent is None else -extent, zmax=100 if extent is None else extent,
        hoverongaps=False, hovertemplate="%{y} · %{x}<br>%{z:.4f}"
        + ("" if counts is None else "<br>공통 유효 종목 %{customdata}") + "<extra></extra>",
    ))
    if counts is not None:
        rows, cols = np.where(data.isna())
        if len(rows):
            fig.add_scatter(x=[str(data.columns[i]) for i in cols], y=data.index[rows],
                            customdata=counts.to_numpy()[rows, cols], mode="markers", showlegend=False,
                            marker={"symbol": "x", "color": "#8191A6", "size": 7},
                            hovertemplate="%{y} · %{x}<br>N/A<br>공통 유효 종목 %{customdata}<extra></extra>")
    fig.update_yaxes(autorange="reversed")
    plot(fig, key, max(250, len(data) * 23 + 75))


def signed_heat(data, key, counts=None, extent=None):
    if extent is None:
        extent = max(float(data.abs().max().max()) if data.notna().any().any() else 0, 0.001)
    heat(data, key, counts=counts, extent=extent)


def labels(data, meta):
    return data.rename(index=meta["english"], columns=meta["english"])


def choose_factor(meta, key):
    return st.selectbox("팩터", list(meta.index), format_func=meta["english"].__getitem__, key=key)


def choose_group(meta, key):
    group = st.selectbox("그룹", ("All Groups", *rd.GROUPS), key=key)
    return meta if group == "All Groups" else meta[meta["group"].eq(group)]


def overview(meta):
    st.subheader("Factor Universe")
    counts = meta.groupby("group").size().reindex(rd.GROUPS)
    st.caption(" · ".join(f"{group} {count}" for group, count in counts.items()))
    st.caption("컨센서스 팩터는 포함하지 않았습니다. 최종 입력에는 경제 팩터 26개만 포함합니다.")
    left, right = st.columns(2)
    with left:
        detail = choose_group(meta, "factor_universe_group")
    with right:
        query = st.text_input("팩터 검색", placeholder="EV/EBITDA, 배당수익률 등", key="factor_search").strip()
    if query:
        mask = detail[["english", "korean"]].apply(lambda col: col.str.contains(query, case=False, regex=False)).any(axis=1)
        detail = detail[mask | detail.index.str.contains(query, case=False, regex=False)]
    if detail.empty:
        st.info("검색 조건에 해당하는 팩터가 없습니다.")
    else:
        display = detail.assign(
            direction=detail["expected_direction"].map({-1: "음(-)", 0: "중립 · 미지정", 1: "양(+)"}),
            applicability=detail["nonfinancial_only"].map({True: "비금융업 전용", False: "금융업 적용 가능"}).fillna("별도 업종 제한 정보 없음"),
            coverage=detail["coverage_pct"].map(lambda value: percent(value / 100)))
        table(display[["english", "korean", "group", "definition", "calculation", "period", "direction", "applicability", "coverage"]]
              .set_axis(["Factor Name", "Korean Name", "Factor Group", "Definition", "Calculation", "Lookback Period",
                         "Expected Direction", "Financial Sector Applicability", "Data Coverage"], axis=1), hide_index=True)
    st.subheader("Raw Data Coverage")
    n = meta["valid"] + meta["missing"]
    st.metric("전체 팩터 확보율", percent(meta["valid"].sum() / n.sum()))
    grouped = meta.assign(total=n).groupby("group")[["valid", "total"]].sum().reindex(rd.GROUPS)
    table((grouped["valid"] / grouped["total"]).map(percent).rename("Raw Coverage").to_frame())
    st.caption("분모는 과거 일별 유니버스 전체의 팩터 셀입니다. 비금융업 전용 팩터의 금융업 행도 분모에 포함됩니다. 배당수익률의 결측은 무배당을 뜻하지 않습니다.")
    ordered = meta.sort_values("coverage_pct")
    fig = go.Figure(go.Bar(y=ordered["english"], x=ordered["coverage_pct"], orientation="h", marker_color="#60A5FA",
                           hovertemplate="%{y} · %{x:.2f}%<extra></extra>"))
    fig.update_xaxes(range=[0, 100], ticksuffix="%")
    plot(fig, "coverage_factors", 650)
    st.markdown("**연도별 Raw Coverage (%)**")
    heat(labels(fd.yearly_coverage(meta.index).T, meta), "coverage_yearly")


def bars(data, fields, key, *, height=420):
    fig = go.Figure()
    for (field, title), color in zip(fields, ("#60A5FA", "#34D399", "#C4B5FD")):
        fig.add_bar(x=data[field], y=data.index, orientation="h", name=title, marker_color=color,
                    hovertemplate="%{y} · %{x:.5f}<extra>%{fullData.name}</extra>")
    fig.update_layout(barmode="group")
    fig.update_xaxes(zeroline=True, zerolinecolor="#8191A6")
    plot(fig, key, height)


def stability_section(meta, stability):
    st.subheader("Rank IC Stability")
    st.caption("저장 분류는 결측, Train·Validation 부호 반전, 절대 Rank IC 0.01 미만 순으로 점검합니다. "
               "Consistent는 방향의 일관성을 뜻합니다. 통계적 유의성은 검증하지 않았으며 26개 모두 기존 부호로 입력했습니다.")
    s = stability.set_index("factor").join(meta[["english"]])
    counts = s["diagnostic_status"].value_counts()
    fig = go.Figure(go.Pie(labels=[fd.STABILITY[key][0] for key in counts.index], values=counts.to_numpy(), hole=.66,
                           marker_colors=[fd.STABILITY[key][1] for key in counts.index], sort=False))
    left, right = st.columns([2, 3])
    with left:
        plot(fig, "stability_donut", 320)
    with right:
        scatter = go.Figure()
        for code, (name, color) in fd.STABILITY.items():
            subset = s[s["diagnostic_status"].eq(code)]
            if not subset.empty:
                scatter.add_scatter(x=subset["train_rank_ic"], y=subset["validation_rank_ic"], text=subset["english"],
                                    mode="markers", name=name, marker={"color": color, "size": 9},
                                    hovertemplate="%{text}<br>Train %{x:.5f}<br>Validation %{y:.5f}<extra></extra>")
        limit = s[["train_rank_ic", "validation_rank_ic"]].abs().max().max()
        scatter.add_shape(type="line", x0=-limit, x1=limit, y0=-limit, y1=limit, line={"dash": "dot", "color": "#8191A6"})
        scatter.update_xaxes(title="Train Rank IC", zeroline=True, zerolinecolor="#8191A6")
        scatter.update_yaxes(title="Validation Rank IC", zeroline=True, zerolinecolor="#8191A6")
        plot(scatter, "stability_scatter", 320)
    table(s.assign(Stability=s["diagnostic_status"].map({k: v[0] for k, v in fd.STABILITY.items()}))
          [["english", "group", "train_rank_ic", "validation_rank_ic", "Stability"]], hide_index=True)


def predictive(meta, stability):
    st.subheader("Information Coefficient")
    st.caption("저장 일별 IC는 최소 30개 유효 종목의 팩터와 20거래일 선행수익률 간 횡단면 상관계수입니다. "
               "음수 IC는 역방향 관계를 나타내므로 경제적 기대 방향과 함께 해석합니다.")
    controls = st.columns([2, 3, 3, 3])
    with controls[0]:
        split = st.radio("표본", ("Train", "Validation"), horizontal=True, key="ic_split").lower()
    with controls[1]:
        metric = st.selectbox("IC 지표", list(IC_METRICS), key="ic_metric")
    with controls[2]:
        selected = choose_group(meta, "ic_group")
    with controls[3]:
        sort = st.radio("정렬", ("부호 포함", "절댓값"), horizontal=True, key="ic_sort")
    field, daily_field = IC_METRICS[metric]
    summary = fd.saved_ic("factor_ic_summary")
    subset = summary[summary["sample_split"].eq(split)].set_index("factor").loc[selected.index]
    subset = subset.sort_values(field, key=abs if sort == "절댓값" else None, na_position="first")
    st.markdown(f"**{metric} · {split.title()}**")
    bars(labels(subset, meta), [(field, metric)], "ic_factor_bars", height=max(270, len(subset) * 22 + 75))
    st.caption("ICIR은 기간 평균 IC ÷ 일별 IC의 표본 표준편차(ddof=1)이며 연환산하지 않습니다. "
               "Direction-adjusted IC는 저장 기대 방향을 반영한 별도 진단입니다.")
    cols = ("mean_raw_ic", "mean_ic", "mean_rank_ic", "icir", "rank_icir", "positive_ic_ratio",
            "positive_rank_ic_ratio", "mean_directional_ic", "mean_directional_rank_ic")
    display = labels(subset[list(cols)], meta).join(meta.set_index("english")["expected_direction"])
    display["expected_direction"] = display["expected_direction"].map({-1: "음(-)", 0: "중립 · 미지정", 1: "양(+)"})
    for column in ("positive_ic_ratio", "positive_rank_ic_ratio"):
        display[column] = display[column].map(percent)
    table(display.rename(columns={"mean_raw_ic": "Raw Pearson", "mean_ic": "Winsorized Pearson", "mean_rank_ic": "Rank IC",
                                  "icir": "ICIR", "rank_icir": "Rank ICIR", "positive_ic_ratio": "Positive IC Ratio",
                                  "positive_rank_ic_ratio": "Positive Rank IC Ratio", "mean_directional_ic": "Direction-adjusted IC",
                                  "mean_directional_rank_ic": "Direction-adjusted Rank IC", "expected_direction": "Expected Direction"}))
    compare = summary.pivot(index="factor", columns="sample_split", values="mean_rank_ic").loc[subset.index]
    st.markdown("**Train vs Validation · Rank IC**")
    bars(labels(compare, meta), [("train", "Train"), ("validation", "Validation")], "ic_train_validation",
         height=max(270, len(subset) * 26 + 85))
    yearly = fd.saved_ic("factor_ic_yearly").pivot(index="factor", columns="year", values="mean_rank_ic").loc[selected.index]
    st.markdown("**연도별 Rank IC**")
    signed_heat(labels(yearly, meta), "ic_yearly")
    left, right = st.columns(2)
    with left:
        factor = choose_factor(selected, "ic_factor")
    with right:
        year = st.selectbox("연도", ("전체 표본", *tuple(str(i) for i in range(int(fd.SPLITS[split][0][:4]),
                                                                            int(fd.SPLITS[split][1][:4]) + 1))),
                            key="ic_year")
    split_table = fd.audit_table("time_series_split_summary").set_index("sample_split").loc[list(fd.SPLITS)]
    row = split_table.loc[split]
    begin = date.fromisoformat(row["first_eligible_signal"])
    end = date.fromisoformat(row["last_eligible_signal"])
    if year != "전체 표본":
        begin = max(begin, date(int(year), 1, 1))
        end = min(end, date(int(year), 12, 31))
    interval = st.date_input("일별 IC 조회 기간", (begin, end), min_value=begin, max_value=end,
                             key=f"ic_dates_{split}_{year}")
    if len(interval) == 2:
        daily = fd.daily_ic(factor, split, *(value.isoformat() for value in interval))
        if daily[daily_field].dropna().empty:
            st.info("선택 기간에 유효한 저장 일별 IC가 없습니다 · N/A")
        else:
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.13)
            fig.add_scatter(x=daily["date"], y=daily[daily_field], name=metric, mode="lines",
                            line_color="#60A5FA", row=1, col=1)
            fig.add_scatter(x=daily["date"], y=daily[daily_field].cumsum(), name="누적 IC", mode="lines",
                            line_color="#34D399", row=2, col=1)
            fig.update_yaxes(title="일별 IC", row=1, col=1)
            fig.update_yaxes(title="누적 IC", row=2, col=1)
            plot(fig, "ic_daily", 435)
            st.caption("누적 IC는 조회 구간에서 저장 일별 상관계수를 합한 값입니다. 투자 누적수익률과 단위가 다릅니다.")
    group_ic = fd.saved_ic("factor_group_ic_summary")
    st.markdown(f"**그룹별 IC · {split.title()}**")
    bars(group_ic[group_ic["sample_split"].eq(split)].set_index("group").reindex(rd.GROUPS),
         [("mean_ic", "Winsorized Pearson IC"), ("mean_rank_ic", "Rank IC")], "ic_group_bars")
    with st.expander("IC 표본 및 라벨 적용 기간"):
        table(split_table[["first_eligible_signal", "last_eligible_signal", "latest_label_available",
                           "eligible_signal_days", "eligible_rows", "purged_rows"]]
              .set_axis(["첫 신호일", "마지막 신호일", "마지막 라벨 가용일", "신호일 수", "유효 표본", "Purging 제외"], axis=1))
        st.caption("저장 기간 경계에서 라벨 가용일을 기준으로 purging을 적용했습니다. IC는 거래 가능 표본, 전처리는 일별 전체 멤버를 사용합니다.")
    stability_section(meta, stability)


def regime(settings, meta):
    st.subheader("Regime Sensitivity")
    data, rules = fd.regime_factor_data()
    a, b = st.columns(2)
    with a:
        split = st.radio("표본", ("Train", "Validation"), horizontal=True, key="regime_ic_split").lower()
    with b:
        method = st.radio("국면 방식", ("Hard", "Soft"), horizontal=True, key="regime_ic_method").lower()
    st.caption(f'Hard는 거래 적용 확률이 가장 높은 우세 국면을 사용합니다. Soft는 국면 확률로 IC를 가중합니다. '
               f'ESS = (가중치 합)² ÷ 제곱 가중치 합이며 ESS와 확률 질량이 모두 {rules["minimum_effective_days"]} 이상인 '
               '관측만 비교합니다. 회색 또는 빈 셀은 N/A입니다.')
    order = [key.lower() for key in rd.REGIMES]
    mask = data["method"].eq(method)
    current = data[mask & data["sample_split"].eq(split)]
    fac = current.pivot(index="factor", columns="regime", values="display_rank_ic").reindex(index=meta.index, columns=order)
    st.markdown("**국면별 팩터 Rank IC**")
    signed_heat(labels(fac.rename(columns=str.title), meta), "regime_factor_heat")
    group = fd.saved_ic("factor_group_regime_ic_summary")
    group = group[group["method"].eq(method) & group["sample_split"].eq(split)]
    availability = current.groupby(["group", "regime"])["sufficient_sample"].any()
    group = group.set_index(["group", "regime"]).join(availability, validate="one_to_one")
    group["eligible"] = group["mean_rank_ic"].where(group["sufficient_sample"].eq(True))
    groups = group["eligible"].unstack().reindex(index=rd.GROUPS, columns=order).rename(columns=str.title)
    st.markdown("**국면별 그룹 평균 Rank IC**")
    signed_heat(groups, "regime_group_heat")
    factor = choose_factor(meta, "regime_ic_factor")
    selected = data[mask & data["factor"].eq(factor)].copy()
    selected["display_ic"] = selected["mean_ic"].where(selected["sufficient_sample"])
    fig = go.Figure()
    for status, symbol in (("train", "circle"), ("validation", "diamond")):
        part = selected[selected["sample_split"].eq(status)].set_index("regime").reindex(order)
        fig.add_scatter(x=rd.REGIMES, y=part["display_rank_ic"], mode="markers", name=status.title(),
                        marker={"color": [REGIME_COLORS[key] for key in rd.REGIMES], "symbol": symbol, "size": 13},
                        hovertemplate="%{x} · %{y:.5f}<extra>%{fullData.name}</extra>")
    fig.update_yaxes(title="Rank IC")
    plot(fig, "regime_ic_comparison", 320)
    display = selected[["sample_split", "regime", "valid_days", "probability_mass", "effective_days", "display_ic",
                        "display_rank_ic", "sufficient_sample"]].copy()
    for column in ("display_ic", "display_rank_ic"):
        display[column] = display[column].map(lambda value: number(value, 5))
    display["sufficient_sample"] = display["sufficient_sample"].map({True: "충분", False: "Insufficient Sample"})
    table(display.set_axis(["표본", "국면", "유효 일수", "확률 질량", "ESS", "Pearson IC", "Rank IC", "표본 상태"], axis=1),
          hide_index=True)
    hard = fd.saved_ic("regime_ic_distribution").pivot(index="sample_split", columns="hard_regime", values="trading_days")
    st.markdown("**Hard 국면별 거래일 수**")
    table(hard.reindex(index=list(fd.SPLITS), columns=order).fillna(0).astype(int).rename(columns=str.title))
    st.caption("국면 표본은 균형적이지 않습니다. HMM의 독립 기여도를 검증하는 ablation test는 수행하지 않았습니다.")

    st.subheader("Dynamic Factor Weighting")
    active, _, _ = rd.current_regimes(settings)
    weights, prior = rd.factor_allocation(settings, active, start=settings["data_cutoff"])
    point = weights.iloc[-1]
    spec = fd.config("dynamic_factor_weighting_config")
    base = spec["base_weight"]
    dynamic = pd.DataFrame({"그룹 가중치": [percent(point[key]) for key in rd.WEIGHTS],
                            "균등 기준": percent(base),
                            "상대 배율": [f'{point["relative_" + key]:.4f}×' for key in rd.WEIGHTS]}, index=rd.GROUPS)
    table(dynamic)
    with st.expander("국면별 기준 가중치"):
        table(pd.DataFrame(prior, index=rd.REGIMES, columns=rd.GROUPS).map(percent))
    st.caption(f"거래 적용 가중치 · {settings['data_cutoff']}. 표준화 경제 팩터 × (동적 그룹 가중치 ÷ {base})를 "
               "모델에 입력합니다. 결측치 마스크에는 배율을 적용하지 않습니다. 그룹 가중치는 포트폴리오 비중, 학습된 팩터 중요도, "
               "Attention Score와 구분되는 사전 명세이며 IC 결과로 최적화하지 않았습니다.")


def quality(settings, meta):
    st.subheader("Factor Processing")
    st.markdown("Raw Factors → Data Quality Control → Cross-sectional Winsorization → Cross-sectional Z-score → "
                "Missing Value Masking → HMM Dynamic Weighting → Transformer Input")
    w, z, mask = (fd.config(key) for key in ("winsorization_config", "zscore_config", "missing_mask_config"))
    seq = load_json("data/processed/sequences/sequence_config.json")
    st.caption(f'일별 {percent(w["lower_quantile"], 0)}·{percent(w["upper_quantile"], 0)} Winsorization, '
               f'최소 {z["min_valid_stocks"]}개 유효 종목, 횡단면 Z-score ddof={z["ddof"]}. 표준화 후 결측을 '
               f'{mask["fill_value"]:g}으로 대체하며 마스크는 관측 {mask["observed_mask_value"]}, 결측 '
               f'{mask["missing_mask_value"]}입니다. 최종 입력 {seq["lookback_days"]}×{seq["input_dimension"]}.')
    p = fd.processing().loc[meta.index]
    totals = p.sum()
    days = fd.audit_table("missing_daily_quality", columns=("date", "stock_count"))
    st.caption(f'역사적 일별 패널 {number(days["stock_count"].sum())}행 · {number(len(days))}거래일. '
               f'기준일 개별 유니버스 {number(days.loc[days["date"].eq(settings["data_cutoff"]), "stock_count"].iloc[0])}종목. '
               f'재무 이상치 검토 후 {number(totals["masked"])}개 셀 보수적 마스킹, '
               f'{number(totals["clipped"])}개 셀 클리핑, 표준화 단계 {number(totals["zscore_new_missing"])}개 추가 결측.')
    table(totals.rename({"raw": "Raw 유효", "cleaned": "Cleaned 유효", "masked": "보수적 마스킹",
                         "winsorized_valid": "Winsorized 유효", "clipped": "클리핑", "zscore_valid": "Z-score 유효",
                         "zscore_new_missing": "Z-score 추가 결측", "mask_observed": "최종 관측", "mask_missing": "최종 결측"})
          .rename("팩터 셀").to_frame())
    with st.expander("팩터별 전처리 감사"):
        table(labels(p, meta))
        pit = fd.audit_table("pit_correction_validation")
        table(pit.assign(passed=pit["passed"].map({True: "일치", False: "불일치"})).set_axis(["재무 단위 보정 감사", "결과"], axis=1),
              hide_index=True)
    st.subheader("Factor Distribution")
    cutoff = date.fromisoformat(settings["data_cutoff"])
    left, right = st.columns(2)
    with left:
        factor = choose_factor(meta, "distribution_factor")
    with right:
        day = st.date_input("분포 거래일", cutoff, min_value=EARLIEST, max_value=cutoff, key="distribution_date").isoformat()
    try:
        distributions = fd.distribution(factor, day)
    except DataError as exc:
        data_notice("선택일의 팩터 분포 자료를 이용할 수 없습니다 · N/A", exc, informational=True)
    else:
        st.caption(f"동일 일자·종목 기준 표본 {len(distributions)}개. 각 패널은 유효값만 사용하며 Z-score 단위는 별도입니다.")
        subtitles = [f"{key} · n={count}" for key, count in distributions.count().items()]
        fig = make_subplots(rows=2, cols=2, subplot_titles=subtitles, vertical_spacing=.18)
        for i, (stage, series) in enumerate(distributions.items()):
            fig.add_histogram(x=series.dropna(), name=stage, marker_color=("#60A5FA", "#34D399", "#38BDF8", "#C4B5FD")[i],
                              showlegend=False, row=i // 2 + 1, col=i % 2 + 1)
        plot(fig, "distribution_stages", 440)
    st.subheader("Factor Correlation")
    left, right = st.columns(2)
    with left:
        method = st.radio("상관계수", ("Pearson", "Spearman"), horizontal=True, key="factor_correlation_method")
    with right:
        day = st.date_input("상관 분석 거래일", cutoff, min_value=EARLIEST, max_value=cutoff, key="factor_correlation_date").isoformat()
    st.caption("선택 거래일의 표준화 횡단면에서 결측치 0 대체 전 26개 경제 팩터를 비교합니다. 공통 유효 종목이 30개 미만이면 N/A입니다. "
               "특정 일자의 관계를 보여주는 시각화용 통계이며 팩터 선택과 모델 설정에 반영하지 않습니다.")
    try:
        corr, count, snapshot = fd.correlation(tuple(meta.index), day, method.lower())
    except DataError as exc:
        data_notice("선택일의 팩터 상관 자료를 이용할 수 없습니다 · N/A", exc, informational=True)
        return
    signed_heat(labels(corr, meta), "factor_correlation_heat", labels(count, meta), extent=1)
    st.markdown("**금융업·비금융업 관측 범위**")
    st.caption(f"{day} 기준 {len(snapshot)}종목. 각 업종의 당일 전체 멤버를 분모로 사용한 표준화 단계 확보율입니다. "
               "비금융업 전용 팩터의 금융업 값은 구조적 비적용으로 표시합니다.")
    by_sector = snapshot.groupby("is_financial_sector")[list(meta.index)].agg("count").T
    sizes = snapshot.groupby("is_financial_sector").size()
    by_sector = by_sector.divide(sizes).reindex(columns=[True, False]).map(percent)
    by_sector.loc[meta["nonfinancial_only"].eq(True), True] = "구조적 비적용"
    table(labels(by_sector, meta).set_axis(["금융업", "비금융업"], axis=1))


def render(settings):
    cutoff = settings["data_cutoff"]
    page_title("Factor Analysis", "경제 팩터의 데이터 품질, 예측력, 국면별 민감도", cutoff)
    meta, stability = fd.universe(settings), fd.stability()
    model = settings["model"]
    for col, (name, value, detail) in zip(st.columns(4), (
            ("Alpha Factors", len(meta), "최종 경제 팩터"),
            ("Factor Groups", meta["group"].nunique(), "경제적 특성 기준"),
            ("Consistent Factors", stability["diagnostic_status"].eq("CONSISTENT_DIRECTION").sum(), "저장 Rank IC 안정성 분류"),
            ("Model Input Channels", len(model["model_input_columns"]), "경제 팩터 26개 · 결측치 마스크 26개")), strict=True):
        with col:
            kpi(name, str(value), detail)
    section = st.radio("팩터 분석 구획", SECTIONS, horizontal=True, key="factor_section", label_visibility="collapsed")
    if section == SECTIONS[0]:
        overview(meta)
    elif section == SECTIONS[1]:
        predictive(meta, stability)
    elif section == SECTIONS[2]:
        regime(settings, meta)
    else:
        quality(settings, meta)
    with st.expander("연구 방법론 및 한계"):
        st.markdown(
            "- 20거래일 선행수익률 라벨은 인접 신호일과 중첩됩니다. ICIR의 통계적 유의성은 검증하지 않았습니다.\n"
            "- 동일 Validation 구간을 모델 선택에 활용했습니다. 2025–2026 OOS IC는 이 화면에서 계산하지 않습니다.\n"
            "- HMM 독립 기여도는 ablation으로 검증하지 않았습니다. 국면별 표본 불균형과 표본 부족이 존재합니다.\n"
            "- 최초·최종 공시 비교에 기반한 재무 단위 보정에는 소급 정보 활용 가능성이 남아 있습니다. "
            "전체 파이프라인의 엄격한 PIT 적합성은 인증되지 않았습니다.\n"
            "- 일부 팩터에는 낮은 확보율이 남아 있습니다. IC의 거래 가능 종목 기준과 모델 전처리의 일별 전체 멤버 기준은 다릅니다. "
            "컨센서스 팩터는 포함하지 않았습니다."
        )
