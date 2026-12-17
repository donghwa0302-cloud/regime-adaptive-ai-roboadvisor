"""Frozen factor metadata, saved diagnostics, and bounded display statistics."""
import numpy as np
import pandas as pd

from .data_loader import DataError, load_json, load_table

BASE = "data/processed/factors"
AUDIT = BASE + "/audit"
SAMPLE_MIN = 30
STAGES = {
    "Raw": "factor_panel_raw_26", "Cleaned": "factor_panel_clean_final_26",
    "Winsorized": "factor_panel_winsorized_26", "Z-score": "factor_panel_zscore_26",
}
SPLITS = {"train": ("2018-01-01", "2022-12-31"), "validation": ("2023-01-01", "2024-12-31")}
STABILITY = {"CONSISTENT_DIRECTION": ("Consistent", "#34D399"),
             "WEAK_MAGNITUDE": ("Weak", "#FBBF24"), "SIGN_UNSTABLE": ("Sign Unstable", "#F87171"),
             "INSUFFICIENT_IC": ("Insufficient IC", "#94A3B8")}
GROWTH = "(당기 − 전년 동기) ÷ |전년 동기|"
# Frozen notebook definitions. Accounting inputs use the stored PIT series.
DEFINITIONS = {
    "factor_ep": ("Earnings Yield", "이익수익률", "시가총액 대비 순이익", "TTM 순이익 ÷ 시가총액 · 연결 지배주주순이익, 별도 전체 순이익", "TTM"),
    "factor_bp": ("Book-to-Market", "시가총액 대비 장부가치", "시가총액 대비 양의 자기자본", "양의 자기자본 ÷ 시가총액 · 연결 지배주주자본, 별도 자기자본", "최근 재무"),
    "factor_cp": ("Cash Flow Yield", "영업현금흐름수익률", "시가총액 대비 영업현금흐름", "TTM 영업현금흐름 ÷ 시가총액", "TTM"),
    "factor_ev_ebitda": ("EV/EBITDA", "기업가치 배수", "현금창출력 대비 기업가치", "(시가총액 + 순차입금) ÷ TTM EBITDA · EV와 EBITDA 양수", "TTM"),
    "factor_earnings_growth": ("Earnings Growth", "순이익 증가율", "전년 동기 대비 TTM 순이익 변화", GROWTH + " · 연결 지배주주순이익, 별도 전체 순이익", "TTM · 4분기 전 대비"),
    "factor_operating_income_growth": ("Operating Income Growth", "영업이익 증가율", "전년 동기 대비 TTM 영업이익 변화", GROWTH, "TTM · 4분기 전 대비"),
    "factor_margin_change": ("Margin Change", "영업이익률 변화", "전년 동기 대비 영업마진 차이", "당기 TTM 영업이익률 − 4분기 전 TTM 영업이익률", "TTM · 4분기 전 대비"),
    "factor_sales_growth": ("Sales Growth", "매출 증가율", "전년 동기 대비 TTM 매출 변화", GROWTH + " · 전년 매출 양수", "TTM · 4분기 전 대비"),
    "factor_asset_growth": ("Asset Growth", "자산 증가율", "전년 동기 대비 총자산 변화", GROWTH + " · 전년 총자산 양수", "4분기 전 대비"),
    "factor_ocf_growth": ("Operating Cash Flow Growth", "영업현금흐름 증가율", "전년 동기 대비 TTM 영업현금흐름 변화", GROWTH, "TTM · 4분기 전 대비"),
    "factor_roe": ("ROE", "자기자본이익률", "평균 자기자본 대비 이익", "TTM 순이익 ÷ 당기·4분기 전 양의 자본 평균 · 연결 지배주주 기준", "TTM · 4분기 평균 자본"),
    "factor_roa": ("ROA", "총자산이익률", "평균 자산 대비 전체 순이익", "TTM 전체 순이익 ÷ 당기·4분기 전 양의 총자산 평균", "TTM · 4분기 평균 자산"),
    "factor_operating_margin": ("Operating Margin", "영업이익률", "매출 대비 영업이익", "TTM 영업이익 ÷ TTM 매출", "TTM"),
    "factor_debt_ratio": ("Debt Ratio", "부채비율", "자기자본 대비 전체 부채", "총부채 ÷ 양의 전체 자기자본", "최근 재무"),
    "factor_accrual": ("Accrual", "발생액 비율", "이익과 영업현금흐름의 차이", "(TTM 전체 순이익 − TTM 영업현금흐름) ÷ 양의 전체 자기자본", "TTM"),
    "factor_foreign_flow": ("Foreign Flow", "외국인 순매수 강도", "거래대금 대비 외국인 순매수", "동일 유효일의 외국인 순매수액 합 ÷ 거래대금 합 · 최소 16거래일", "20거래일"),
    "factor_institution_flow": ("Institutional Flow", "기관 순매수 강도", "거래대금 대비 기관 순매수", "동일 유효일의 기관 순매수액 합 ÷ 거래대금 합 · 최소 16거래일", "20거래일"),
    "factor_turnover": ("Turnover", "거래회전율", "상장주식 대비 일 거래량", "(거래량 ÷ 상장주식 수)의 이동평균 · 최소 16거래일", "20거래일"),
    "factor_mom20": ("20D Momentum", "20일 모멘텀", "최근 20거래일 가격 수익률", "수정종가(t) ÷ 수정종가(t−20) − 1 · 창의 80% 이상 정상 거래", "20거래일"),
    "factor_mom60": ("60D Momentum", "60일 모멘텀", "최근 60거래일 가격 수익률", "수정종가(t) ÷ 수정종가(t−60) − 1 · 창의 80% 이상 정상 거래", "60거래일"),
    "factor_mom12_1": ("12-1 Momentum", "12-1개월 모멘텀", "최근 20거래일을 제외한 장기 수익률", "수정종가(t−20) ÷ 수정종가(t−252) − 1 · 233개 가격 중 최소 187개", "252~20거래일 전"),
    "factor_rev5": ("5D Reversal", "5일 반전", "단기 반전 후보가 되는 최근 수익률", "수정종가(t) ÷ 수정종가(t−5) − 1 · 원본 부호 유지, 창의 80% 이상 정상 거래", "5거래일"),
    "factor_volatility": ("Volatility", "연환산 변동성", "최근 일별 가격 수익률 변동성", "60일 일별 수익률 표본표준편차(ddof=1) × √252 · 최소 48일", "60거래일"),
    "factor_beta": ("Beta", "시장 베타", "KOSPI200 가격지수 민감도", "종목·KOSPI200 일별 수익률의 공분산 ÷ 지수 분산 · 최소 200개 공통 일자", "252거래일"),
    "factor_size": ("Size", "기업 규모", "시가총액의 로그 규모", "ln(양의 시가총액)", "당일"),
    "factor_dividend_yield": ("Dividend Yield", "배당수익률", "공시 가용 현금배당의 가격 대비 수익률", "최근 12개월 수정 현금 DPS 합 ÷ 수정종가 · 배당락일과 공시 가용일 반영", "12개월"),
}


def table(stem, **config):
    return load_table(f"{BASE}/{stem}.csv", **config)


def audit_table(stem, **config):
    return load_table(f"{AUDIT}/{stem}.csv", **config)


def config(stem):
    return load_json(f"{AUDIT}/{stem}.json")


def universe(settings):
    meta = table("factor_metadata_26", required=("factor", "group", "expected_direction", "nonfinancial_only"))
    coverage = table("factor_coverage_26", required=("factor", "valid", "missing", "coverage_pct", "group"))
    schema = load_json("data_schema.json")
    order = schema["factor_columns"]
    mask = schema["mask_columns"]
    if (len(meta) != len(coverage) or len(order) != 26 or len(mask) != 26 or len(meta) != 26
            or set(meta["factor"]) != set(coverage["factor"]) or set(order) != set(meta["factor"]) or set(order) != set(DEFINITIONS)
            or order + mask != settings["model"]["model_input_columns"]):
        raise DataError("팩터 메타데이터·확보율·모델 채널 구성 불일치")
    joined = meta.merge(coverage.drop(columns="group"), on="factor", validate="one_to_one").set_index("factor").loc[order]
    descriptions = pd.DataFrame.from_dict(DEFINITIONS, orient="index",
                                         columns=["english", "korean", "definition", "calculation", "period"])
    return joined.join(descriptions, validate="one_to_one")


def yearly_coverage(factors):
    data = table("factor_yearly_coverage_26", required=("date", *factors))
    return data.set_index("date")[list(factors)]


def stability():
    return table("factor_ic_stability", required=("factor", "train_rank_ic", "validation_rank_ic", "diagnostic_status"))


def processing():
    cleaning = audit_table("factor_final_cleaning_coverage").set_index("factor")
    winsor = audit_table("winsorization_summary").set_index("factor")
    zscore = audit_table("zscore_summary_26").set_index("factor")
    masks = audit_table("missing_mask_summary").set_index("factor")
    return pd.DataFrame({"raw": cleaning["raw_count"], "cleaned": cleaning["final_count"],
                         "masked": cleaning["total_masked"], "winsorized_valid": winsor["observed_count"],
                         "clipped": winsor["total_clipped"], "zscore_valid": zscore["observed_after"],
                         "zscore_new_missing": zscore["newly_missing"], "mask_observed": masks["observed_count"],
                         "mask_missing": masks["missing_count"]})


def distribution(factor, date):
    if factor not in DEFINITIONS:
        raise DataError("등록된 경제 팩터가 아닙니다.")
    sample = {}
    for name, stem in STAGES.items():
        frame = load_table(f"{BASE}/{stem}.parquet", columns=("date", "ticker", factor),
                           numeric=(factor,), date_filter="date", start=date, end=date)
        sample[name] = frame.set_index("ticker", verify_integrity=True)[factor].sort_index()
    keys = sample["Raw"].index
    if not len(keys) or any(not frame.index.equals(keys) for frame in sample.values()):
        raise DataError("선택 거래일의 전처리 단계별 공통 종목 기준 불일치")
    return pd.DataFrame(sample)


def correlation(factors, date, method="pearson"):
    if method not in ("pearson", "spearman") or tuple(factors) == () or not set(factors).issubset(DEFINITIONS):
        raise DataError("경제 팩터 상관계수 설정 오류")
    frame = load_table(f"{BASE}/{STAGES['Z-score']}.parquet",
                       columns=("date", "ticker", "is_financial_sector", *factors), numeric=factors,
                       date_filter="date", start=date, end=date)
    if frame.empty or not frame["ticker"].is_unique:
        raise DataError("선택 거래일의 횡단면 관측값 부족 또는 종목 중복")
    terms = frame[list(factors)]
    observed = terms.notna().astype("int64")
    counts = observed.T.dot(observed)
    result = terms.corr(method=method, min_periods=SAMPLE_MIN)
    return result, counts, frame


def saved_ic(stem):
    data = table(stem, required=("sample_split",))
    if not set(data["sample_split"]).issubset(SPLITS):
        raise DataError("Train 및 Validation 범위를 벗어난 IC 자료")
    return data


def daily_ic(factor, split, start, end):
    if factor not in DEFINITIONS or split not in SPLITS:
        raise DataError("저장 IC 조회에는 등록 팩터와 Train 또는 Validation이 필요합니다.")
    a, b = SPLITS[split]
    if not a <= start <= end <= b:
        raise DataError("선택 날짜가 저장 IC의 Train 또는 Validation 범위를 벗어납니다.")
    fields = ("date", "factor", "sample_split", "n_stocks", "raw_ic", "ic", "rank_ic", "directional_ic", "directional_rank_ic")
    return load_table(f"{BASE}/factor_ic_daily.parquet", columns=fields, date_filter="date", start=start, end=end,
                      equals=(("factor", factor), ("sample_split", split))).sort_values("date")


def regime_factor_data():
    data = saved_ic("factor_regime_ic_summary")
    rule = config("regime_ic_config")
    minimum = (data["effective_days"].ge(rule["minimum_effective_days"])
               & data["probability_mass"].ge(rule["minimum_probability_mass"]) & data["mean_rank_ic"].notna())
    if not minimum.equals(data["sufficient_sample"]):
        raise DataError("국면별 저장 표본 충분성 플래그 불일치")
    return data.assign(display_rank_ic=data["mean_rank_ic"].where(data["sufficient_sample"])), rule
