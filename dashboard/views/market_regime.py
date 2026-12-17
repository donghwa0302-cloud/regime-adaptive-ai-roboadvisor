"""Market Regime research page using only the frozen HMM artifacts."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from .. import regime_data as rd
from ..components import data_notice, kpi, number, page_title, percent
from ..data_loader import DataError, load_json
from ..theme import COLORS, REGIME_COLORS, STRATEGY_COLORS, style_chart

KR = {"Expansion": "확장", "Neutral": "중립", "Contraction": "둔화"}
PERIODS = {"최근 1년": 1, "최근 3년": 3, "최근 5년": 5, "전체 저장 기간": None}
GROUP_COLORS = ("#60A5FA", "#34D399", "#C4B5FD", "#FBBF24", "#38BDF8", "#FB7185", "#2DD4BF", "#94A3B8")


def day(value, month=False):
    return "N/A" if pd.isna(value) else pd.Timestamp(value).strftime("%Y-%m" if month else "%Y-%m-%d")


def plot(fig, key, height):
    style_chart(fig)
    fig.update_layout(height=height, margin={"l": 48, "r": 22, "t": 38, "b": 36})
    st.plotly_chart(fig, theme=None, key=key, config={"displayModeBar": False})


def current_section(active, monthly, pending, spec):
    st.subheader("현재 시장 국면")
    confidence = number(active["regime_confidence"], 9)
    for col, label, value, detail, tone in zip(st.columns(4),
            ("Dominant Regime", "Regime Confidence", "Macro Features", "Hidden States"),
            (active["dominant_regime"], percent(active["regime_confidence"]), f'{spec["n_features"]}개', f'{spec["n_states"]}개'),
            (f'{KR[active["dominant_regime"]]} · 거래 적용 기준', "저장 확률의 최댓값 · 반올림", "최종 HMM 입력", "Gaussian HMM"),
            ("positive", "text", "text", "text"), strict=True):
        with col:
            kpi(label, value, detail, tone=tone)
    st.subheader("현재 국면 확률")
    st.caption(f'거래 기준일 {day(active["date"])} · 관측월 {day(active["regime_month"], True)} · '
               f'가용 기준일 {day(active["hmm_available_from_date"])} · 적용 거래일 {day(active["hmm_effective_trading_date"])}')
    fig = go.Figure()
    for name, col in zip(rd.REGIMES, rd.PROBS, strict=True):
        p = float(active[col])
        fig.add_bar(x=[p], y=["거래 적용 확률"], orientation="h", name=name, marker_color=REGIME_COLORS[name],
                    hovertemplate=f"{name} · {p:.10g}<extra></extra>")
    fig.update_layout(barmode="stack")
    fig.update_xaxes(range=[0, 1.001], tickformat=".0%", fixedrange=True)
    fig.update_yaxes(showticklabels=False, fixedrange=True)
    plot(fig, "current_regime_probability", 155)
    rows = pd.DataFrame({
        "근거": ["거래 적용 국면", "월별 관측 국면"],
        "관측월": [day(active["regime_month"], True), day(monthly["date"], True)],
        "가용 기준일": [day(active["hmm_available_from_date"]), day(pending["available_from_date"])],
        "적용 거래일": [day(active["hmm_effective_trading_date"]), day(pending["effective_trading_date"])],
        **{name: [f"{float(active[col]):.10g}", f"{float(monthly[col]):.10g}"]
           for name, col in zip(rd.REGIMES, rd.PROBS, strict=True)},
    })
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(f"확률 원본은 소수 단위입니다. 저장 Confidence는 {confidence}이며 "
               "정밀도 한계와 표시 반올림으로 100%가 표시될 수 있습니다.")
    if pd.isna(pending["effective_trading_date"]):
        st.caption("월별 최신 관측분의 적용 거래일은 저장 거래일 캘린더에서 확인되지 않습니다.")


def regime_strip(fig, data, row):
    marker = [REGIME_COLORS[name] for name in data["dominant_regime"]]
    fig.add_trace(go.Scatter(x=data["date"], y=np.ones(len(data)), mode="markers",
                             marker={"color": marker, "symbol": "square", "size": 7},
                             customdata=data[["dominant_regime", *rd.PROBS]].to_numpy(),
                             showlegend=False, hovertemplate="%{x|%Y-%m-%d}<br>%{customdata[0]}"
                             "<br>Expansion %{customdata[1]:.4%}<br>Neutral %{customdata[2]:.4%}"
                             "<br>Contraction %{customdata[3]:.4%}<extra></extra>"), row=row, col=1)
    fig.update_yaxes(showticklabels=False, title="국면", range=[0.75, 1.25], fixedrange=True, row=row, col=1)


def history_section(settings, trading, start):
    history = rd.regime_series(settings, trading, start)
    st.caption(f'{day(history["date"].iloc[0])} ~ {day(history["date"].iloc[-1])} · '
               f'저장 관측 {number(len(history))}{"거래일" if trading else "개월"}')
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.89, 0.11], vertical_spacing=0.04)
    for name, field in zip(rd.REGIMES, rd.PROBS, strict=True):
        fig.add_trace(go.Scatter(x=history["date"], y=history[field], stackgroup="regime", mode="lines", name=name,
                                 line={"color": REGIME_COLORS[name], "width": 0.6},
                                 hovertemplate="%{x|%Y-%m-%d}<br>우세 국면 %{customdata}<br>%{y:.4%}<extra>%{fullData.name}</extra>",
                                 customdata=history["dominant_regime"]), row=1, col=1)
    regime_strip(fig, history, 2)
    fig.update_yaxes(tickformat=".0%", range=[0, 1.001], row=1, col=1)
    plot(fig, "regime_history_detail", 325)
    counts = history["dominant_regime"].value_counts().reindex(rd.REGIMES, fill_value=0)
    for c, name in zip(st.columns(3), rd.REGIMES, strict=True):
        c.metric(f"{name} 관측 비중", percent(counts[name] / len(history), 1), help=f"선택 구간의 우세 국면 {counts[name]}건")


def price_section(settings, start):
    st.subheader("시장 지수와 거래 적용 국면")
    index = st.radio("가격지수", ("KOSPI", "KOSPI200"), horizontal=True, key="regime_price_index")
    data = rd.price_regime(settings, index, start)
    if data.empty:
        st.info("선택 구간의 공통 거래일 데이터 N/A")
        return
    st.caption(f'{day(data["date"].iloc[0])} ~ {day(data["date"].iloc[-1])} · '
               "동일 거래일의 가격지수 종가와 정보 가용일 기준 국면을 연결했습니다.")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.86, 0.14], vertical_spacing=0.04)
    fig.add_trace(go.Scatter(x=data["date"], y=data["close"], name=index, mode="lines",
                               line={"color": STRATEGY_COLORS[index], "width": 2},
                               hovertemplate="%{x|%Y-%m-%d}<br>%{y:,.2f}<extra>%{fullData.name}</extra>"), row=1, col=1)
    regime_strip(fig, data, 2)
    plot(fig, "price_regime_alignment", 300)
    st.caption("관측된 동행 관계이며 인과관계 또는 향후 시장 방향을 의미하지 않습니다.")


def transition_section(params, spec):
    st.subheader("Transition Matrix")
    st.caption(f'최신 저장 적합 모형 · 학습 종료 {spec["latest_train_end"]} · 재적합 기준월 {day(params["refit_date"], True)}')
    matrix = params["transition"]
    left, right = st.columns([3, 2])
    with left:
        fig = go.Figure(go.Heatmap(z=matrix.tolist(), x=rd.REGIMES, y=rd.REGIMES,
            colorscale=[[0, COLORS["card"]], [1, "#2563A6"]], zmin=0, zmax=1,
            text=[[percent(p) for p in row] for row in matrix], texttemplate="%{text}",
            colorbar={"tickformat": ".0%"}, hovertemplate="현재 %{y}<br>다음 %{x}<br>%{z:.6%}<extra></extra>"))
        fig.update_yaxes(autorange="reversed", title="현재 국면")
        fig.update_xaxes(title="다음 국면", side="top")
        plot(fig, "regime_transition", 315)
    with right:
        diag = np.diag(matrix)
        st.dataframe(pd.DataFrame({"국면": rd.REGIMES, "유지 확률": [percent(v) for v in diag],
                                   "기대 지속 기간": ["∞" if p == 1 else f"{rd.duration(p):.2f}개월" for p in diag]}),
                     hide_index=True, width="stretch")
        st.caption("대각선은 다음 달에도 동일 국면일 확률입니다. 기대 지속 기간은 1 / (1 − 유지 확률)의 모형 이론값입니다.")


def macro_section(raw, feature, meta, sources, spec, start):
    st.subheader("Macroeconomic Indicators")
    st.caption("저장 월 집계 수준과 공표 시차가 적용된 표준화 전 HMM 입력")
    rows = []
    for key in spec["features"]:
        label, unit, delta_unit = rd.MACRO_LABELS[key]
        rule = meta[key]
        description, transformed_unit, transformed_delta = rd.TRANSFORMS[rule["transform"]]
        r = rd.macro_snapshot(key, raw)
        f = rd.macro_snapshot(key, feature, rule["lag"])
        rows.append({"지표": label, "원천 수준": format_unit(r["value"], unit), "원천 관측월": day(r["observation"], True),
                     "원천 직전 관측 대비": format_unit(r["delta"], delta_unit, signed=True),
                     "HMM 입력": format_unit(f["value"], transformed_unit), "입력 관측월": day(f["observation"], True),
                     "입력 반영월": day(f["date"], True), "입력 직전 대비": format_unit(f["delta"], transformed_delta, signed=True),
                     "변환": description, "가정 시차": f'{rule["lag"]}개월', "출처": rd.macro_source(key, sources)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    labels = {rd.MACRO_LABELS[key][0]: key for key in spec["features"]}
    left, right = st.columns([2, 2])
    with left:
        indicator = labels[st.selectbox("거시경제 지표", list(labels), key="regime_macro_indicator")]
    with right:
        mode = st.radio("계열", ("원천 월 집계", "HMM 변환 입력"), horizontal=True, key="regime_macro_series")
    rule = meta[indicator]
    description, feature_unit, _ = rd.TRANSFORMS[rule["transform"]]
    transformed = mode == "HMM 변환 입력"
    unit = feature_unit if transformed else rd.MACRO_LABELS[indicator][1]
    data = feature if transformed else raw
    selected = data if start is None else data[data["date"].ge(pd.Timestamp(start))]
    fig = go.Figure(go.Scatter(x=selected["date"], y=selected[indicator], mode="lines", connectgaps=False,
                               line={"color": COLORS["accent"], "width": 2},
                               hovertemplate=f"%{{x|%Y-%m}}<br>%{{y:,.4g}} {unit}<extra></extra>"))
    fig.update_yaxes(title=unit)
    plot(fig, "macro_indicator_chart", 280)
    st.caption(f'{rd.macro_source(indicator, sources)} · {description} · 공표 시차 가정 {rule["lag"]}개월')
    with st.expander("거시경제 데이터 단위 및 가용성"):
        st.markdown("원천 월 집계는 저장한 월말 값 또는 월평균입니다. HMM 입력의 반영월은 관측월에 가정한 월별 시차를 더한 값입니다. "
                    "실제 공표일 기록과는 구분됩니다. 최신 원천 관측이 없는 월은 보간하지 않습니다.")
        st.markdown("증가율과 금리 변화는 저장 단위로 표시합니다. VIX의 변환값은 자연로그이며, 모델 적합에는 별도의 표준화가 적용됩니다.")
        st.caption("데이터 출처 · 저장 거시경제 원자료 및 HMM 입력 자료")


def format_unit(value, unit, signed=False):
    if not np.isfinite(value):
        return "N/A"
    digits = 0 if unit == "천 USD" else 3 if unit in ("%p", "연%", "로그 단위", "ln(지수)") else 2
    prefix = "+" if signed and value > 0 else ""
    return f"{prefix}{number(value, digits)} {unit}"


def characteristics_section(params, spec):
    st.subheader("Regime Characteristics")
    st.caption("최신 모형의 표준화 공간 emission 평균 · 실제 관측치의 조건부 평균과 구분")
    means = params["means"]
    axis = [rd.MACRO_LABELS[key][0] for key in spec["features"]]
    bound = float(np.abs(means).max())
    fig = go.Figure(go.Heatmap(z=means.tolist(), x=axis, y=rd.REGIMES, texttemplate="%{z:.2f}",
        zmin=-bound, zmax=bound, colorscale=[[0, "#EF707F"], [0.5, COLORS["card"]], [1, "#369A91"]],
        colorbar={"title": "표준화 값"}, hovertemplate="%{y}<br>%{x}<br>%{z:.5f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    plot(fig, "emission_means", 265)
    counts = rd.emission_counts()
    data = []
    for i, name in enumerate(rd.REGIMES):
        high, low = int(means[i].argmax()), int(means[i].argmin())
        data.append({"국면": name, "가장 높은 평균": f"{axis[high]} {means[i, high]:+.3f}",
                     "가장 낮은 평균": f"{axis[low]} {means[i, low]:+.3f}",
                     "유효 표본": number(counts[name], 2)})
    st.dataframe(pd.DataFrame(data), hide_index=True, width="stretch")
    with st.expander("Emission 분산 및 유효 표본 정의"):
        st.caption("공분산은 대각 구조입니다. 아래 값은 표준화 입력 공간의 분산이며, 유효 표본은 저장된 posterior 가중 합계입니다.")
        st.dataframe(pd.DataFrame(params["variance"], index=rd.REGIMES, columns=axis).round(5), width="stretch")


def factor_section(settings, active, start):
    st.subheader("Dynamic Factor Allocation")
    data, prior = rd.factor_allocation(settings, active, start)
    latest = data.iloc[-1]
    st.caption(f'{day(latest["date"])} 거래 적용 · 8개 팩터 그룹')
    fig = go.Figure(go.Bar(y=rd.GROUPS, x=latest[list(rd.WEIGHTS)].to_numpy(dtype=float), orientation="h",
        marker_color=GROUP_COLORS, text=[percent(latest[col], 1) for col in rd.WEIGHTS], textposition="outside",
        customdata=latest[["relative_" + col for col in rd.WEIGHTS]].to_numpy(dtype=float),
        hovertemplate="%{y}<br>그룹 비중 %{x:.8%}<br>균등 기준 대비 %{customdata:.5g}배<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(tickformat=".0%", range=[0, float(latest[list(rd.WEIGHTS)].max()) * 1.24])
    plot(fig, "current_factor_weights", 365)
    st.caption("국면 확률과 국면별 기준 비중을 곱해 합산합니다. Transformer의 상대 가중치는 "
               "8개 그룹 균등 기준 12.5% 대비 배율입니다. 예를 들어 25%는 2배입니다.")
    with st.expander("과거 가중치 및 국면별 기준 비중"):
        fig = go.Figure()
        for label, col, color in zip(rd.GROUPS, rd.WEIGHTS, GROUP_COLORS, strict=True):
            fig.add_scatter(x=data["date"], y=data[col], stackgroup="weights", mode="lines", name=label,
                            line={"color": color, "width": 0.7}, hovertemplate="%{x|%Y-%m-%d}<br>%{y:.2%}<extra>%{fullData.name}</extra>")
        fig.update_yaxes(tickformat=".0%", range=[0, 1.001])
        plot(fig, "factor_weights_history", 300)
        st.dataframe(pd.DataFrame([[percent(v, 1) for v in row] for row in prior], index=rd.REGIMES, columns=rd.GROUPS),
                     width="stretch")
        st.caption("이 값은 팩터 그룹 가중치입니다. 포트폴리오 비중과 Transformer attention score는 별도 지표입니다. "
                   "결측치 마스크에는 HMM 가중치를 적용하지 않습니다.")


def method_section(spec, feature):
    st.subheader("HMM 방법론 및 정보 가용일")
    with st.expander("모형 설정 및 추정 한계"):
        development = int(feature["date"].le(pd.Timestamp(spec["development_end"])).sum())
        diag, off = spec["transition_prior"]
        st.markdown(f'**모형**　{spec["model_name"].title()} Gaussian HMM · {spec["n_features"]}개 입력 · '
                    f'{spec["n_states"]}개 상태 · 대각 공분산 · 분기별 확장 창')
        st.markdown(f'**전이 prior**　{spec["prior_name"]} · 대각 {diag:.1f}, 비대각 {off:.1f}')
        st.caption("Dirichlet prior는 전이행렬 각 행에 적용됩니다. 모형 선택 목적함수의 전이 정규화 항은 "
                   "(α − 1) × log(전이확률)의 합입니다. 선택한 prior는 대각과 비대각이 동일합니다.")
        st.markdown(f'**입력 표본**　{day(feature["date"].min())} ~ {day(feature["date"].max())} · '
                    f'전체 {len(feature)}개월 / 개발 {development}개월 / OOS {len(feature) - development}개월')
        st.markdown("**처리 흐름**　거시경제 데이터 → 월 집계·변환·공표 시차 → 표준화·HMM → "
                    "Filtered Probability → 동적 팩터 가중치 → Transformer 입력")
        st.markdown("월별 저장 확률은 순방향 필터링입니다. Smoothed Probability는 미래 관측을 포함한 전체 구간을 "
                    "조건으로 하는 별도 개념입니다. 거래 적용 자료는 저장 가용 기준일 이후의 실제 거래일로 정렬한 확률을 사용합니다.")
        st.markdown("거시 자료는 최신 개정치를 사용했고 공표 시차는 가정에 기초합니다. 과거 HMM 파라미터 추정에서 "
                    "소급적 정보 활용 가능성이 남아 있으며, 전체 파이프라인의 엄격한 PIT 적합성은 인증되지 않았습니다.")
        st.caption("데이터 출처 · 저장 HMM 설정, 모형 추정치 및 국면별 팩터 가중치")


def render(settings):
    cutoff = settings["data_cutoff"]
    page_title("Market Regime", "HMM 국면 확률, 거시경제 입력과 팩터 가중치", cutoff)
    spec = load_json(rd.SPEC)
    active, monthly, pending = rd.current_regimes(settings)
    current_section(active, monthly, pending, spec)
    st.subheader("역사적 국면 및 확률")
    left, right = st.columns([3, 2])
    with left:
        mode = st.radio("국면 시계열", ("Trading-Available Regime", "Monthly Regime Analysis"),
                        horizontal=True, key="regime_history_source")
    with right:
        period = st.selectbox("분석 기간", list(PERIODS), index=1, key="regime_history_period")
    years = PERIODS[period]
    start = (pd.Timestamp(cutoff) - pd.DateOffset(years=years) + pd.Timedelta(days=1)).date().isoformat() if years else None
    history_section(settings, mode == "Trading-Available Regime", start)
    price_section(settings, start)
    try:
        params = rd.model_parameters(spec)
    except DataError as error:
        params = None
        data_notice("전이행렬 및 방출 모수 자료를 이용할 수 없습니다 · N/A", error)
    if params is not None:
        transition_section(params, spec)
    raw, features, meta, sources = rd.macro_panels(settings, spec)
    macro_section(raw, features, meta, sources, spec, start)
    if params is not None:
        characteristics_section(params, spec)
    factor_section(settings, active, start)
    method_section(spec, features)
