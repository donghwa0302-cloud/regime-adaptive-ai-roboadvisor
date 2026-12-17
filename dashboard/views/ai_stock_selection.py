"""Frozen T01 research and stock ranking dashboard."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from .. import stock_selection_data as sd
from ..components import data_notice, kpi, number, page_title, percent, percentage_points
from ..data_loader import DataError, load_table
from ..theme import REGIME_COLORS, style_chart

SECTIONS = ("AI Ranking", "Stock Research", "Model Architecture", "Model Validation")
BLUE, GREEN, GRAY = "#60A5FA", "#34D399", "#94A3B8"


def plot(fig, key, height=350):
    style_chart(fig)
    fig.update_layout(height=height, margin={"l": 45, "r": 20, "t": 36, "b": 38})
    st.plotly_chart(fig, key=key, theme=None, config={"displayModeBar": False})


def date_text(value):
    return "N/A" if pd.isna(value) else pd.Timestamp(value).date().isoformat()


def float_config(label, fmt):
    return st.column_config.NumberColumn(label, format=fmt)


def summary_kpis(stocks, top, validation):
    data = [
        ("Ranked Universe", number(len(stocks)), "저장 유니버스 전체"),
        ("Selected Stocks", number(len(top)), "Top20 예비 투자 후보"),
        ("Top20 Mean Forecast", percent(sd.distribution(top)["mean"], 4), "20거래일 모델 출력 산술평균"),
        ("Validation Rank IC", number(validation["ranking_metrics"]["mean_rank_ic"], 8), "2023–2024 평균 Spearman IC"),
    ]
    for col, entry in zip(st.columns(4), data, strict=True):
        with col:
            kpi(*entry)


def filter_ranking(stocks):
    left, center, right = st.columns([2, 3, 3])
    with left:
        scope = st.radio("범위", ("전체 종목", "Top20"), horizontal=True, key="ranking_scope")
    with center:
        markets = st.multiselect("시장", sorted(stocks["market"].unique()), key="ranking_market")
    with right:
        sectors = st.multiselect("섹터", sorted(stocks["sector"].dropna().unique()), key="ranking_sector")
    left, right = st.columns([2, 3])
    with left:
        query = st.text_input("종목명 또는 코드", key="ranking_query").strip()
    with right:
        bounds = (float(stocks[sd.FORECAST].min()), float(stocks[sd.FORECAST].max()))
        lower, upper = st.slider("20거래일 예측수익률 (%)", *(bound * 100 for bound in bounds),
                                 tuple(bound * 100 for bound in bounds), step=0.0001, format="%.4f%%",
                                 key="ranking_forecast_range")
    mask = stocks[sd.FORECAST].between(lower / 100 - 1e-12, upper / 100 + 1e-12)
    if scope == "Top20":
        mask &= stocks["selected_top20"]
    if markets:
        mask &= stocks["market"].isin(markets)
    if sectors:
        mask &= stocks["sector"].isin(sectors)
    if query:
        mask &= (stocks["name"].str.contains(query, case=False, regex=False, na=False)
                 | stocks["ticker"].str.contains(query, case=False, regex=False, na=False))
    return stocks.loc[mask]


def ranking_page(stocks, top, summary, cutoff):
    st.subheader("AI Ranking")
    regime = summary["dominant_regime"]
    st.markdown(f"거래 적용 국면　<span style='color:{REGIME_COLORS[regime]}'><b>{regime}</b></span>　"
                f"· {cutoff} 기준", unsafe_allow_html=True)
    st.caption("저장 AI Rank는 전체 유니버스 기준입니다. 예측값 동점 시 백분위에는 평균 순위, 표시 순위에는 종목코드 오름차순을 사용합니다.")
    selection = filter_ranking(stocks)
    st.caption(f"조회 {len(selection)}종목 / 전체 {len(stocks)}종목")
    cols = ("ai_rank", "name", "ticker", "market", "sector", sd.FORECAST, "ai_percentile", "alpha_score",
            "observed_factor_ratio", "selected_top20")
    frame = selection.loc[:, cols].copy()
    frame[sd.FORECAST] *= 100
    frame["observed_factor_ratio"] *= 100
    frame["selected_top20"] = frame["selected_top20"].map({True: "🟢 Top20", False: "—"})
    if selection.empty:
        st.info("조회 조건에 해당하는 종목이 없습니다.")
    st.dataframe(frame, hide_index=True, width="stretch", column_config={
        "ai_rank": "AI Rank", "name": "종목명", "ticker": "종목코드", "market": "시장", "sector": "섹터",
        sd.FORECAST: float_config("20D Forecast", "%.4f%%"), "ai_percentile": float_config("순위 백분위", "%.2f%%"),
        "alpha_score": float_config("저장 Alpha Score", "%.4f"),
        "observed_factor_ratio": float_config("팩터 확보율", "%.2f%%"), "selected_top20": "선정",
    })
    st.download_button("조회 종목 CSV", selection.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"T01_ranking_{cutoff}.csv", mime="text/csv", key="ranking_download")
    st.caption("CSV에는 조회 범위와 저장 신호일을 반영하며 수익률은 소수 단위입니다.")
    with st.expander("순위 백분위와 역사적 Alpha Score"):
        st.write("백분위 p는 전체 유니버스 내 평균 순위를 0~1로 변환한 값입니다. 이 스냅샷의 저장 Alpha Score는 "
                 "2p − 1이며 범위는 −1~1입니다. 화면 백분위는 p를 백분율로 표시합니다.")
        st.write("역사적 포트폴리오 보정에는 0~1 백분위로 추정한 회귀에 −1~1 Alpha Score가 입력됐습니다. "
                 "향후 신규 추론의 보정에는 전체 횡단면의 0~1 백분위를 사용하도록 정의되어 있습니다.")

    st.subheader("Forecast Distribution")
    stats = pd.DataFrame([sd.distribution(stocks), sd.distribution(top)], index=["전체 유니버스", "Top20"])
    for key in ("mean", "std", "min", "max"):
        stats[key] = stats[key].map(lambda value: percent(value, 4))
    st.dataframe(stats.set_axis(["종목 수", "평균", "모집단 표준편차", "최솟값", "최댓값", "양수", "음수", "0"], axis=1),
                 width="stretch")
    left, right = st.columns(2)
    with left:
        edges = np.linspace(float(stocks[sd.FORECAST].min()), float(stocks[sd.FORECAST].max()), 42)
        fig = go.Figure()
        for data, name, color in ((stocks, "전체 유니버스", BLUE), (top, "Top20", GREEN)):
            counts = np.histogram(data[sd.FORECAST], bins=edges)[0]
            fig.add_bar(x=(edges[:-1] + edges[1:]) / 2, y=counts / len(data), width=np.diff(edges),
                        name=name, marker_color=color, opacity=.66)
        fig.update_layout(barmode="overlay")
        fig.update_xaxes(title="20D Forecast", tickformat=".2%")
        fig.update_yaxes(title="집단 내 종목 비율", tickformat=".0%")
        plot(fig, "forecast_histogram")
    with right:
        fig = go.Figure(go.Scatter(x=stocks["ai_rank"], y=stocks[sd.FORECAST], mode="lines", line_color=BLUE,
                                  customdata=stocks[["name", "ticker"]].to_numpy(),
                                  hovertemplate="%{x}위 · %{customdata[0]} (%{customdata[1]})<br>%{y:.4%}<extra></extra>"))
        fig.add_vline(x=len(top) + .5, line_dash="dot", line_color=GREEN, annotation_text="Top20 경계")
        fig.update_xaxes(title="저장 AI Rank")
        fig.update_yaxes(title="20D Forecast", tickformat=".2%")
        plot(fig, "forecast_rank_curve")
    st.caption("예측수익률은 20거래일 모델 출력입니다. 양수 여부는 투자 확정 신호로 사용하지 않으며 확률이나 보장 수익률로 해석할 수 없습니다.")
    st.subheader("Top20 Sector Exposure")
    mix = sd.by_sector(stocks, top)
    fig = go.Figure()
    for key, name, color in (("universe_share", "전체 유니버스", BLUE), ("top_share", "Top20", GREEN)):
        count = "top_count" if key == "top_share" else "universe_count"
        fig.add_bar(y=mix.index[::-1], x=mix[key].iloc[::-1], customdata=mix[count].iloc[::-1], orientation="h",
                    name=name, marker_color=color, hovertemplate="%{y}<br>%{x:.1%} · %{customdata}종목<extra>%{fullData.name}</extra>")
    fig.update_layout(barmode="group")
    fig.update_xaxes(tickformat=".0%")
    plot(fig, "sector_exposure", 430)
    st.dataframe(mix.assign(universe_share=mix["universe_share"].map(percent), top_share=mix["top_share"].map(percent))
                 .set_axis(["전체 종목 수", "Top20 종목 수", "전체 내 비중", "Top20 내 비중"], axis=1), width="stretch")
    st.caption("Top20 시장 구성 · " + " · ".join(f"{key} {count}종목" for key, count in top["market"].value_counts().items()))
    st.caption("섹터 비중은 종목 수 기준입니다. 동일가중 목표 비중과 일치하며 MVO 투자 비중은 달라질 수 있습니다.")


def research_page(settings, stocks, cutoff):
    st.subheader("Stock Research")
    left, right = st.columns([1, 2])
    with left:
        scope = st.radio("종목 선택 범위", ("전체 종목", "Top20"), horizontal=True, key="research_scope")
    options = stocks[stocks["selected_top20"]] if scope == "Top20" else stocks
    by_ticker = options.set_index("ticker")
    with right:
        ticker = st.selectbox("종목", list(by_ticker.index),
                              format_func=lambda code: f'{int(by_ticker.at[code, "ai_rank"])}위 · {by_ticker.at[code, "name"]} ({code})',
                              key="research_stock")
    row = by_ticker.loc[ticker]
    st.markdown(f'**{row["name"]} ({ticker})** · {row["market"]} · {row["sector"]}')
    for column, entry in zip(st.columns(4), (
            ("AI Rank", f'{int(row["ai_rank"])}위', f'전체 백분위 {row["ai_percentile"]:.2f}%'),
            ("20D Forecast", percent(row[sd.FORECAST], 4), "역사적 모델 출력"),
            ("Factor Coverage", percent(row["observed_factor_ratio"]), f'{int(row["observed_factor_count"])}개 관측'),
            ("Selection", "Top20" if row["selected_top20"] else "—", "저장 선별 결과")), strict=True):
        with column:
            kpi(*entry)
    periods = st.radio("주가 조회 범위", (60, 252), format_func=lambda n: f"최근 {n}거래일",
                       horizontal=True, key="research_window")
    prices = sd.stock_history(ticker, cutoff, periods)
    st.caption(f'저장 거래일 {date_text(prices["date"].min())} ~ {date_text(prices["date"].max())}')
    if prices["adj_close"].notna().any():
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.76, .24], vertical_spacing=.10)
        fig.add_scatter(x=prices["date"], y=prices["adj_close"], name="수정주가", mode="lines", line_color=BLUE, row=1, col=1)
        fig.add_scatter(x=prices["date"], y=prices["close"], name="실제 종가", mode="lines",
                        line={"color": GRAY, "dash": "dot"}, row=1, col=1)
        fig.add_bar(x=prices["date"], y=prices["trading_value"] / 1e8, name="거래대금", marker_color=GREEN, row=2, col=1)
        fig.update_yaxes(title="원", row=1, col=1)
        fig.update_yaxes(title="억원", row=2, col=1)
        plot(fig, "stock_prices", 460)
    else:
        st.info("저장 주가 · N/A")
    profile = sd.profile(settings, ticker, cutoff)
    financial = sd.financial(ticker, cutoff)
    raw = profile.set_index("factor")["raw_observed"]
    st.subheader("Financial Snapshot")
    st.caption(f'가격·시가총액 기준일 {cutoff} · 재무 결산일 {date_text(financial.get("fiscal_date"))} · '
               f'공시일 {date_text(financial.get("filing_date"))} · 저장 정보 가용일 {date_text(financial.get("event_date"))}')
    cap = financial.get("market_cap")
    if pd.isna(cap):
        cap = row["market_cap"]
    values = {"시가총액 (억원)": number(cap / 1e8), "PER (배)": number(financial.get("per"), 2),
              "PBR (배)": number(financial.get("pbr"), 2), "ROE": percent(raw["factor_roe"]),
              "배당수익률": percent(raw["factor_dividend_yield"]), "EV/EBITDA (배)": number(raw["factor_ev_ebitda"], 2)}
    st.dataframe(pd.DataFrame([values]), hide_index=True, width="stretch")
    st.caption("ROE·배당수익률·EV/EBITDA는 저장 팩터 관측 여부를 적용합니다. 배당수익률은 기준일 이전 공시 가용 현금배당의 최근 12개월 자료를 사용합니다.")
    st.subheader("Factor Profile")
    field = st.radio("표시 값", ("raw_observed", "zscore", "weighted"), horizontal=True, key="profile_view",
                     format_func={"raw_observed": "Raw Factor", "zscore": "Cross-sectional Z-score",
                                  "weighted": "HMM-weighted Factor"}.__getitem__)
    display = profile[["name", "group", "raw_observed", "zscore", "relative_weight", "weighted", "mask"]].copy()
    for key in ("raw_observed", "zscore", "weighted"):
        display[key] = display[key].map(lambda v: number(v, 5))
    display["relative_weight"] = display["relative_weight"].map(lambda v: f"{v:.5g}×")
    display["mask"] = display["mask"].map({1: "관측", 0: "N/A · 결측"})
    st.dataframe(display.set_axis(["팩터", "그룹", "Raw", "Z-score", "상대 배율", "HMM 적용값", "관측 여부"], axis=1),
                 hide_index=True, width="stretch")
    if field == "raw_observed":
        st.caption("원본 값은 팩터별 단위가 다르므로 표에서 비교할 수 있습니다.")
    else:
        chart = profile.iloc[::-1]
        fig = go.Figure(go.Bar(y=chart["name"], x=chart[field], orientation="h",
                               marker_color=[GREEN if x >= 0 else BLUE for x in chart[field]]))
        plot(fig, "stock_factor_profile", 610)
    st.caption("마스크 0은 결측으로 표시하며 관측된 Z-score 0과 구분합니다. 팩터 값은 입력의 횡단면 위치로, 예측 기여도나 중요도 추정치의 단위를 갖지 않습니다.")


def architecture_page(cfg):
    m = cfg["model_kwargs"]
    st.subheader("Model Architecture")
    steps = (f'{cfg["lookback_days"]}×{m["input_dim"]} Input Sequence', f'Linear Projection → {m["d_model"]}',
             "Sinusoidal Positional Encoding", f'Transformer Encoder × {m["num_layers"]}',
             "Final LayerNorm → Last-token Pooling", f'Regression Head {m["d_model"]} → {m["head_hidden_dim"]} → {m["output_dim"]}',
             f'{cfg["prediction_horizon"]}-Day Return Forecast')
    st.markdown('<div style="display:flex;flex-wrap:wrap;gap:.5rem;align-items:center">'
                + '<span aria-hidden="true">→</span>'.join(
                    f'<span style="background:#152033;padding:.6rem .8rem;border:1px solid #2A3B55;border-radius:7px">{step}</span>'
                    for step in steps) + "</div>", unsafe_allow_html=True)
    st.caption("모델 구조도 · 각 종목의 과거 60일 시퀀스에 Multi-head temporal self-attention을 적용합니다. "
               "Encoder는 Pre-LayerNorm, residual connection, GELU feedforward와 dropout을 사용합니다. "
               "Encoder 마지막 LayerNorm을 전체 시퀀스에 적용한 후 마지막 토큰을 선택합니다.")
    st.caption("HMM 상대 배율은 입력 전처리에서 적용합니다. 종목 간 cross-stock attention은 구현되어 있지 않습니다. "
               "저장된 개별 attention 결과가 없어 구조만 표시합니다.")
    st.dataframe(pd.DataFrame([{"Economic Factors": cfg["factor_count"], "Missing Masks": cfg["missing_mask_count"],
                                "Attention Heads": m["nhead"], "Feedforward": m["dim_feedforward"],
                                "Dropout": m["dropout"], "Trainable Parameters": cfg["trainable_parameters"]}]),
                 hide_index=True, width="stretch")
    st.subheader("Training Configuration")
    train, init, picked, history, selected = sd.training_records(cfg)
    params = cfg["hyperparameters"]
    st.dataframe(pd.DataFrame([
        {"단계": "초기 후보", "Learning Rate": init["learning_rate"], "Huber δ": init["huber_delta"],
         "Weight Decay": init["weight_decay"], "Gradient Clip": init["gradient_clip_norm"], "Best Epoch": train["best_epoch"]},
        {"단계": cfg["selected_trial"], "Learning Rate": params["learning_rate"], "Huber δ": params["huber_delta"],
         "Weight Decay": params["weight_decay"], "Gradient Clip": cfg["gradient_clip_norm"], "Best Epoch": cfg["selected_epoch"]},
    ]), hide_index=True, width="stretch")
    st.caption(f'{cfg["loss_function"]} · {cfg["optimizer"]} · {cfg["precision"]} · Seed {cfg["random_seed"]}')
    st.markdown("**저장 학습 손실 이력**")
    fig = make_subplots(rows=1, cols=2, subplot_titles=("초기 후보", cfg["selected_trial"]))
    for col, (data, best) in enumerate(((history, train["best_epoch"]), (selected, picked["best_epoch"])), start=1):
        for key, name, color in (("train_loss", "Train Huber", BLUE), ("validation_loss", "Validation Huber", GREEN)):
            fig.add_scatter(x=data["epoch"], y=data[key], name=name, marker_color=color, mode="lines+markers",
                            showlegend=col == 1, row=1, col=col)
        fig.add_vline(x=best, line_dash="dot", line_color=GRAY, row=1, col=col)
        fig.update_xaxes(title="Epoch", dtick=1, row=1, col=col)
    plot(fig, "training_history")
    st.caption(f'조기 종료 · 초기 후보 {"적용" if train["early_stopping_triggered"] else "미적용"} '
               f'({train["completed_epochs"]} epochs), {cfg["selected_trial"]} '
               f'{"적용" if picked["early_stopping_triggered"] else "미적용"} ({picked["completed_epochs"]} epochs). '
               "초기 후보는 Validation loss, T01은 Composite score 기준입니다.")
    st.subheader("Training Data & Validation")
    splits = sd.training_splits()
    st.metric("Supervised Sequences", number(splits["final_sequences"].sum()))
    st.dataframe(splits[["split", "final_sequences", "earliest_input", "first_signal", "last_signal", "last_label_available"]]
                 .set_axis(["구간", "표본", "최초 입력일", "첫 신호일", "마지막 신호일", "마지막 라벨 가용일"], axis=1),
                 hide_index=True, width="stretch")
    st.caption("시퀀스 종료일은 신호일입니다. 기간 경계를 넘는 라벨에는 purging을 적용했습니다. "
               "초기 expanding cross-validation 계획은 수행되지 않았으며 OOS의 분기별 expanding-window 모델 8개는 별도입니다.")
    st.subheader("Hyperparameter Optimization")
    trials = sd.trials().drop(columns="oos_used")
    for key in ("mean_top20_excess", "mean_quantile_spread"):
        trials[key] = trials[key].map(lambda v: percent(v, 4))
    trials["trial_id"] = trials["trial_id"].map(lambda v: f"{v} · Selected" if v == cfg["selected_trial"] else v)
    st.dataframe(trials.set_axis(["순위", "Trial", "Learning Rate", "Huber δ", "Dropout", "Weight Decay", "Best Epoch",
                                  "Rank IC", "Top20 Excess", "Quintile Spread", "Composite Score"], axis=1),
                 hide_index=True, width="stretch")
    st.caption("Composite score = 0.5 × Rank IC + 1.5 × Top20 excess return + 1.0 × Quintile spread. 수익률은 산식에서 소수 단위를 사용합니다.")
    comparison = load_table(f"{sd.OPT}/baseline_vs_best_candidate.csv", columns=("metric", "baseline", "best_candidate"))
    with st.expander("초기 후보 대비 Validation 비교"):
        comparison = comparison.set_index("metric").loc[["mean_rank_ic", "mean_top20_excess", "selection_score"]].T
        comparison = comparison.assign(mean_rank_ic=comparison["mean_rank_ic"].map(lambda v: number(v, 8)),
                                       mean_top20_excess=comparison["mean_top20_excess"].map(lambda v: percent(v, 4)),
                                       selection_score=comparison["selection_score"].map(lambda v: number(v, 8))).T
        st.dataframe(comparison.rename(columns={"baseline": "초기 후보", "best_candidate": cfg["selected_trial"]}), width="stretch")
        st.caption("동일 Validation 구간에서 반복 선택한 결과입니다. 독립적인 성능 개선 증거로 해석할 수 없습니다.")


def validation_page(summary):
    st.subheader("Model Validation · 2023–2024")
    regression, rank = summary["regression_metrics"], summary["ranking_metrics"]
    metrics = {
        "Huber Loss": number(regression["huber_loss"], 8),
        "MAE": percentage_points(regression["mae"], 4).lstrip("+"),
        "RMSE": percentage_points(regression["rmse"], 4).lstrip("+"),
        "R²": number(regression["r2"], 8),
        "Directional Accuracy": percent(regression["directional_accuracy"], 4),
        "Pearson IC": number(rank["mean_ic"], 8), "Rank IC": number(rank["mean_rank_ic"], 8),
        "Rank ICIR": number(rank["rank_icir"], 8), "Positive Rank IC Ratio": percent(rank["rank_ic_positive_ratio"], 4),
        "Top20 Mean Realized": percent(rank["mean_top20_return"], 4),
        "Top20 Mean Excess": percentage_points(rank["mean_top20_excess"], 4),
        "Top–Bottom Spread": percentage_points(rank["mean_top_bottom_spread"], 4),
        "Quintile Spread": percentage_points(rank["mean_quantile_spread"], 4),
    }
    entries = list(metrics.items())
    st.dataframe(pd.DataFrame([(key, val, other, other_val) for (key, val), (other, other_val) in
                               zip(entries[:7], entries[7:] + [("", "")], strict=True)],
                              columns=["회귀·IC 지표", "저장값", "순위·선정 지표", "저장값 "]), hide_index=True, width="stretch")
    st.caption(f'예측 표준편차 {percent(regression["prediction_std"], 4)} · 실제 표준편차 {percent(regression["actual_std"], 4)}. '
               "예측 분산이 크게 작고 R²가 음수입니다. T01은 상대 순위 산출에 활용하며 절대수익률 예측에는 한계가 있습니다.")
    st.caption("Directional Accuracy는 실현수익률이 0인 표본을 제외한 부호 일치율입니다. "
               "IC는 횡단면 상관계수이며 Rank ICIR은 비연환산입니다. Top20 초과수익률은 각 신호일 Top20 평균 실현수익률에서 "
               "같은 날 Validation 전체 비교 유니버스 평균을 뺀 값의 평균입니다. 라벨이 중첩되는 20거래일 진단입니다.")
    daily, yearly = sd.validation_series()
    st.caption(f'신호일 {date_text(daily["date"].min())} ~ {date_text(daily["date"].max())} · '
               f'{number(summary["validation_dates"])}거래일 · {number(summary["validation_samples"])}개 표본')
    fig = go.Figure()
    fig.add_scatter(x=daily["date"], y=daily["rank_ic"], name="일별 Rank IC", mode="lines", line_color=GRAY)
    fig.add_scatter(x=daily["date"], y=daily["rank_ic"].rolling(20, min_periods=20).mean(),
                    name="20거래일 이동평균", mode="lines", line_color=GREEN)
    plot(fig, "validation_rank_ic")
    left, right = st.columns(2)
    with left:
        fig = go.Figure(go.Histogram(x=daily["rank_ic"], name="일별 Rank IC", marker_color=BLUE))
        fig.update_xaxes(title="일별 Rank IC")
        plot(fig, "validation_rank_distribution", 300)
    with right:
        fig = go.Figure(go.Bar(x=yearly["year"].astype(str), y=yearly["mean_rank_ic"], marker_color=GREEN))
        fig.update_yaxes(title="연도별 평균 Rank IC")
        plot(fig, "validation_yearly_rank", 300)
    fig = go.Figure(go.Bar(x=["Top20", "비교 유니버스"], y=[daily["top20_return"].mean(), daily["universe_return"].mean()],
                           marker_color=[GREEN, BLUE]))
    fig.update_yaxes(title="평균 20거래일 선행수익률", tickformat=".2%")
    plot(fig, "validation_top20_universe", 300)
    scatter, histogram, n = sd.validation_display()
    if n != summary["validation_samples"]:
        raise DataError("저장 Validation 요약과 예측 표본 수가 일치하지 않습니다.")
    st.caption(f'산점도 · 저장 {number(n)}개 중 고정 seed 42로 추출한 {number(len(scatter))}개. 분포는 전체 표본을 사용합니다.')
    left, right = st.columns(2)
    with left:
        fig = go.Figure(go.Scattergl(x=scatter[sd.FORECAST], y=scatter[sd.ACTUAL], mode="markers",
                                    marker={"size": 4, "opacity": .30, "color": BLUE}))
        fig.update_xaxes(title="예측수익률", tickformat=".1%")
        fig.update_yaxes(title="실제 수익률", tickformat=".0%")
        plot(fig, "validation_scatter", 340)
    with right:
        fig = go.Figure()
        mid = (histogram["left"] + histogram["right"]) / 2
        for key, name, color in ((sd.FORECAST, "예측", BLUE), (sd.ACTUAL, "실제", GREEN)):
            fig.add_bar(x=mid, y=histogram[key] / n, width=histogram["right"] - histogram["left"],
                        name=name, opacity=.62, marker_color=color)
        fig.update_layout(barmode="overlay")
        fig.update_xaxes(title="20거래일 수익률", tickformat=".0%")
        fig.update_yaxes(title="표본 비율", tickformat=".0%")
        plot(fig, "validation_return_distribution", 340)


def render(settings):
    cutoff = settings["historic_snapshot"]["signal_date"]
    page_title("AI Stock Selection", "Transformer 종목 순위, 개별 종목과 저장 Validation 결과", cutoff)
    stocks, top, summary = sd.ranking(settings)
    validation = sd.validation_summary()
    st.caption(f'{summary["selected_trial"]} 역사적 스냅샷 · 예측 기간 {summary["prediction_horizon"]}거래일')
    summary_kpis(stocks, top, validation)
    section = st.radio("종목 선정 분석 구획", SECTIONS, horizontal=True, label_visibility="collapsed", key="stock_section")
    if section == SECTIONS[0]:
        ranking_page(stocks, top, summary, cutoff)
    elif section == SECTIONS[1]:
        try:
            research_page(settings, stocks, cutoff)
        except DataError as error:
            data_notice("선택한 종목의 분석 자료를 이용할 수 없습니다 · N/A", error)
    elif section == SECTIONS[2]:
        architecture_page(sd.model_config())
    else:
        validation_page(validation)
    with st.expander("연구 방법론 및 한계"):
        st.markdown("- T01 역사적 스냅샷과 2025–2026 OOS 분기별 모델은 별도입니다. 12월 신규 기간 성과는 별도 평가 대상입니다.\n"
                    "- 동일 Validation 구간을 반복 활용해 모델을 선택했습니다. 20거래일 선행수익률 라벨은 인접 신호일과 중첩됩니다. "
                    "Rank IC의 통계적 유의성은 검증하지 않았습니다.\n"
                    "- 모델은 상대적 종목 순위 산출에 활용하며 절대수익률 예측에는 한계가 있습니다. "
                    "HMM과 Transformer의 독립 기여도를 검증하는 ablation은 수행하지 않았습니다.\n"
                    "- 전체 파이프라인의 엄격한 PIT 적합성은 인증되지 않았습니다. 종목 간 cross-stock attention은 구현되지 않았습니다.\n"
                    "- 역사적 포트폴리오의 보정 학습과 입력에 서로 다른 Alpha Score 범위가 사용됐습니다.")
