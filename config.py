"""Historical development settings. See final_research_config.json for frozen research.

Retained for the legacy macro module and development references.
"""

from pathlib import Path

# ==================================================
# 1. PROJECT PATHS
# 프로젝트 경로 설정
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FEATURE_DIR = DATA_DIR / "features"
REGIME_DIR = DATA_DIR / "regimes"

SRC_DIR = PROJECT_ROOT / "src"
NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"

MODEL_DIR = PROJECT_ROOT / "models"
RESULT_DIR = PROJECT_ROOT / "results"
LOG_DIR = PROJECT_ROOT / "logs"
TEST_DIR = PROJECT_ROOT / "tests"

# 원천 데이터 저장 경로
MACRO_DIR = RAW_DIR / "macro"
UNIVERSE_DIR = RAW_DIR / "universe"
PRICE_DIR = RAW_DIR / "stock_price"
INDEX_DIR = RAW_DIR / "market_index"
MARKET_CAP_DIR = RAW_DIR / "market_cap"
FINANCIAL_DIR = RAW_DIR / "financial"
TRADING_DIR = RAW_DIR / "trading"
DIVIDEND_DIR = RAW_DIR / "dividend"
SECTOR_DIR = RAW_DIR / "sector"

# 모델 저장 경로
HMM_MODEL_DIR = MODEL_DIR / "hmm"
TRANSFORMER_MODEL_DIR = MODEL_DIR / "transformer"
SCALER_DIR = MODEL_DIR / "scalers"

# 결과 저장 경로
PREDICTION_DIR = RESULT_DIR / "predictions"
WEIGHT_DIR = RESULT_DIR / "portfolio_weights"
BACKTEST_DIR = RESULT_DIR / "backtest"
FIGURE_DIR = RESULT_DIR / "figures"
METRIC_DIR = RESULT_DIR / "metrics"


# ==================================================
# 2. DATA PERIOD
# 데이터 수집 및 학습 기간
# ==================================================

MACRO_START = "2005-01-01"
PRICE_START = "2016-07-01"
FINANCIAL_START = "2015-01-01"

DATA_END = "2026-12-31"

# HMM 초기 학습 기간
HMM_INITIAL_TRAIN_START = "2005-01-01"
HMM_INITIAL_TRAIN_END = "2017-12-31"

# Transformer 개발 및 검증 기간
TRAIN_START = "2018-01-01"
TRAIN_END = "2024-12-31"

# Out-of-Sample 백테스트 기간
OOS_START = "2025-01-01"
OOS_END = "2026-12-31"

# 거시경제 데이터 주기
MACRO_FREQUENCY = "monthly"


# ==================================================
# 3. INVESTMENT UNIVERSE
# 투자 유니버스
# ==================================================

UNIVERSE = ["KOSPI200", "KOSDAQ150"]

KOSPI200_SIZE = 200
KOSDAQ150_SIZE = 150
UNIVERSE_SIZE = 350

POINT_IN_TIME_UNIVERSE = True

# 최종 투자 종목 수
N_STOCKS = 20


# ==================================================
# 4. GAUSSIAN HMM
# 시장 국면 판단 모델
# ==================================================

HMM_N_STATES = 3

HMM_COVARIANCE_TYPE = "diag"
HMM_MAX_ITER = 500
HMM_TOL = 1e-4

# 초기값에 따른 추정 불안정성 완화
HMM_N_INIT = 10

# 국면별 의미
REGIME_NAMES = [
    "Expansion",
    "Neutral",
    "Contraction"
]

REGIME_NAMES_KR = [
    "경기 확장",
    "중립 및 전환",
    "경기 둔화"
]

# 실시간 추론 방식
HMM_INFERENCE_METHOD = "forward_filtering"

# HMM 재학습 주기
HMM_RETRAIN_FREQUENCY = "quarterly"

# 최소 학습 관측치
HMM_MIN_TRAIN_MONTHS = 120

# 거시경제 변수 표준화
MACRO_SCALER = "standard"


# ==================================================
# 5. MULTI-FACTOR MODEL
# 멀티팩터 모델
# ==================================================

N_FACTORS = 26
N_FACTOR_GROUPS = 8

FACTOR_GROUPS = [
    "Value",
    "Earnings_Season",
    "Growth",
    "Trading",
    "Price_Momentum",
    "Price_Reversion",
    "Quality",
    "Risk_Size"
]

# 횡단면 이상치 처리
WINSOR_LOWER = 0.01
WINSOR_UPPER = 0.99

# 횡단면 표준화
FACTOR_SCALING = "cross_sectional_zscore"

# 팩터 그룹 내 초기 가중치
WITHIN_GROUP_WEIGHTING = "equal_weight"

# 컨센서스 데이터 제외
USE_CONSENSUS = False


# ==================================================
# 6. REGIME-DEPENDENT FACTOR WEIGHTS
# 국면별 동적 팩터 가중치
# ==================================================

REGIME_WEIGHTS = {

    "Expansion": [
        0.10,  # Value
        0.20,  # Earnings Season
        0.20,  # Growth
        0.10,  # Trading
        0.25,  # Price Momentum
        0.00,  # Price Reversion
        0.10,  # Quality
        0.05   # Risk & Size
    ],

    "Neutral": [
        0.20,
        0.15,
        0.10,
        0.10,
        0.15,
        0.05,
        0.15,
        0.10
    ],

    "Contraction": [
        0.20,
        0.10,
        0.05,
        0.05,
        0.05,
        0.05,
        0.30,
        0.20
    ]
}

# 국면별 확률을 반영한 가중치 적용
REGIME_SWITCHING_METHOD = "soft"


# ==================================================
# 7. REGIME-CONDITIONED TRANSFORMER
# 딥러닝 모델 아키텍처
# ==================================================

LOOKBACK = 60
HORIZON = 20

# 5거래일마다 학습 표본 생성
TRAIN_STRIDE = 5

# 26개 세부 팩터
# + 8개 팩터 그룹
# + 8개 동적 가중 그룹
# + 3개 시장 국면 확률

INPUT_DIM = (
    N_FACTORS
    + N_FACTOR_GROUPS * 2
    + HMM_N_STATES
)

D_MODEL = 64
N_HEADS = 4
N_LAYERS = 2
D_FF = 128

DROPOUT = 0.20

POSITIONAL_ENCODING = "learnable"
POOLING_METHOD = "last_token"

ACTIVATION = "gelu"
NORM_FIRST = True


# ==================================================
# 8. MODEL TRAINING
# Transformer 학습 설정
# ==================================================

BATCH_SIZE = 256

LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4

MAX_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 5

OPTIMIZER = "AdamW"
LOSS_FUNCTION = "Huber"

# 수익률을 소수 단위로 입력할 때의 초기값
HUBER_DELTA = 0.05

# 메모리 최적화
USE_LAZY_LOADING = True
USE_MIXED_PRECISION = True

FEATURE_DTYPE = "float32"


# ==================================================
# 9. TIME SERIES VALIDATION
# 시계열 교차검증
# ==================================================

CV_METHOD = "expanding_window"

CV_FOLDS = [
    ("2018-01-01", "2020-12-31",
     "2021-01-01", "2021-12-31"),

    ("2018-01-01", "2021-12-31",
     "2022-01-01", "2022-12-31"),

    ("2018-01-01", "2022-12-31",
     "2023-01-01", "2023-12-31"),

    ("2018-01-01", "2023-12-31",
     "2024-01-01", "2024-12-31")
]

# 다음 거래일 시가 진입 기준
# 실제 Purging은 레이블 종료일을 기준으로 처리
PURGE_DAYS = HORIZON + 1

RETRAIN_FREQUENCY = "quarterly"


# ==================================================
# 10. PORTFOLIO OPTIMIZATION
# 포트폴리오 최적화
# ==================================================

PORTFOLIO_METHOD = "mean_variance"
COVARIANCE_METHOD = "ledoit_wolf"

COV_LOOKBACK = 252

RISK_AVERSION = 5.0

LONG_ONLY = True
FULLY_INVESTED = True

MIN_STOCK_WEIGHT = 0.0
MAX_STOCK_WEIGHT = 0.10
MAX_SECTOR_WEIGHT = 0.30


# ==================================================
# 11. BACKTESTING
# 백테스트 및 리밸런싱
# ==================================================

REBALANCE_FREQUENCY = "monthly"

SIGNAL_TIMING = "month_end_close"
EXECUTION_TIMING = "next_trading_day_open"

TRADING_DAYS = 252

INITIAL_CAPITAL = 100_000_000

# 초기 거래비용 가정
BUY_COMMISSION = 0.00015
SELL_COMMISSION = 0.00015
SLIPPAGE = 0.0005

# 시장별·시점별 거래세는 별도 구현
USE_TRANSACTION_TAX = True

BENCHMARKS = [
    "KOSPI200",
    "KOSDAQ150",
    "UNIVERSE_EQUAL_WEIGHT"
]


# ==================================================
# 12. DATA STORAGE
# 데이터 저장 및 메모리 관리
# ==================================================

DATA_FORMAT = "parquet"
PARQUET_COMPRESSION = "zstd"

CACHE_DIR = Path("/content/cache")


# ==================================================
# 13. REPRODUCIBILITY
# 재현성 확보
# ==================================================

RANDOM_SEED = 42


# ==================================================
# 14. CONFIGURATION VALIDATION
# 설정값 정합성 검증
# ==================================================

def validate_config():

    assert D_MODEL % N_HEADS == 0

    assert INPUT_DIM == 45

    assert len(FACTOR_GROUPS) == N_FACTOR_GROUPS

    assert len(REGIME_NAMES) == HMM_N_STATES

    assert N_STOCKS * MAX_STOCK_WEIGHT >= 1.0

    for regime in REGIME_NAMES:

        weights = REGIME_WEIGHTS[regime]

        assert len(weights) == N_FACTOR_GROUPS

        assert all(w >= 0 for w in weights)

        assert abs(sum(weights) - 1.0) < 1e-8

    print("Configuration validation passed.")
