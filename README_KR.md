# REGIME AI | 국면 적응형 주식 리서치

[English README](README.md)

**기술 스택** · Python, pandas, NumPy, scikit-learn, hmmlearn, PyTorch, Streamlit

**연구 규모** · 팩터 26개와 결측 마스크 26개, 분기 모델 8개, OOS 순위 7,497행, 월별 리밸런싱 22회, 전략 조합 9개

**핵심 성과** · 동일 OOS 기간에서 Hysteresis EW 순수익률 **+86.48%**, 근사 혼합 TR **+78.42%**를 관측했습니다.

## 연구 목적과 구조

한국 주식의 국면별 정보와 종목 횡단면 순위를 이용해 선정 규칙과 배분 방식의 차이를 비교했습니다. 공시 가용일과 역사적 유니버스를 연결한 뒤, 26개 팩터의 이상치를 제한하고 횡단면 표준화를 적용합니다. 별도 26개 마스크로 결측 대체 0과 관측값을 구분합니다. 최초·최종 공시 비교 기반 단위 교정과 거시 빈티지에는 PIT 한계가 남습니다.

거시 8변수의 3상태 HMM이 Expansion·Neutral·Contraction 확률을 추정하고, 확률 가중합으로 팩터 그룹 비중을 적용합니다. Transformer는 종목별 60×52 시계열을 64차원으로 투영하고, 2개 인코더 층과 4개 시간축 Attention head를 거쳐 마지막 시점 벡터에서 20거래일 수익률을 추정합니다. 학습 파라미터는 72,577개입니다. [최종 연구 설정](final_research_config.json)을 참고하세요. [config.py](config.py)는 초기 개발 설정을 보존하며 차이는 [설정 대조표](validation/legacy_config_comparison.csv)에 정리했습니다.

~~~mermaid
flowchart LR
  Macro[Eight macro series] --> HMM[Three-state Gaussian HMM]
  PIT[Historical universe and dated filings] --> Factor[26 standardized factors and 26 masks]
  HMM --> Soft[Probability-weighted factor groups]
  Factor --> Soft
  Soft --> T[Temporal Transformer]
  T --> Selection[Top20 / Hysteresis / Loyalty]
  Selection --> Weights[EW / MVO / constrained HRP]
  Weights --> Book[Monthly execution and accounting]
  Book --> View[OOS evaluation and dashboard]
~~~

![3상태 HMM 국면 확률](figures/hmm_regimes.png)

## Transformer 구조

~~~mermaid
flowchart LR
  A["60 sessions × 52 inputs"] --> B["Linear projection 52 → 64"]
  B --> C["Fixed sinusoidal position encoding"]
  C --> D["2 pre-norm encoder layers · 4 temporal heads × 16"]
  D --> E["Last historical token"]
  E --> F["Regression head 64 → 32 → 1"]
~~~

## 학습·선정·배분

2018년 부터 2022년 학습과 2023년 부터 2024년 검증 이후, 확정 라벨 기반 expanding window로 OOS 분기 모델 8개를 운용했습니다. T01은 선정된 개발 실험 및 역사 스냅샷의 기준이며, Q4의 11월 30일 추론은 소급 추론입니다.

Top20은 원본 순위를 사용합니다. Hysteresis는 실제 보유 종목을 30위까지 유지하고 신규 Top20 후보를 우선합니다. Loyalty 0.03은 선정 점수에 적용했습니다. EW, Ledoit–Wolf 기반 MVO, 제약 적용 HRP로 비중을 결정합니다.

## 백테스트 결과

2025-01-02~2026-11-30의 465거래일, 월별 모의 리밸런싱 22회에 대한 누적수익률입니다. 표는 Net / Gross 순서로 표시합니다.

| 선정 | EW Net / Gross | MVO Net / Gross | HRP Net / Gross |
|---|---:|---:|---:|
| Top20 | +75.73% / +85.47% | +51.86% / +61.12% | +62.16% / +71.62% |
| Hysteresis | +86.48% / +94.73% | +46.33% / +53.77% | +68.94% / +76.85% |
| Loyalty | +77.76% / +85.82% | +44.01% / +51.48% | +64.76% / +72.67% |

![9개 전략 누적 순수익률](figures/04_return_matrix_3x3.png)

| 벤치마크 | 누적수익률 |
|---|---:|
| 유니버스 EW Net | +44.39% |
| KOSPI200 EW Net | +51.45% |
| KOSDAQ150 EW Net | +32.39% |
| 혼합 EW 50:50 Net | +43.05% |
| 추론 적격 유니버스 EW Net | +44.68% |
| 혼합 TR 50:50 (근사) | +78.42% |

혼합 TR은 근사 총수익 지표이며 전략 Net과 거래비용 기준이 다릅니다. [18개 성과 경로 요약](results/14_performance_summary.csv) 및 [벤치마크 집계](results/benchmark_aggregate.csv)에 저장 정밀도의 수치가 있습니다.

![전략별 누적 순자산](figures/01_integrated_net_nav.png)

![전략별 고점 대비 낙폭](figures/03_integrated_drawdown.png)

## 거래비용 및 회전율

Top20 EW 대비 Hysteresis EW의 월평균 양방향 회전율은 **122.52%에서 98.42%**로 감소했습니다. 상대 감소율은 **19.67%**입니다. 모형 거래비용은 **8,980,099원에서 7,531,868원**으로 감소했습니다. 회전율 분자는 슬리피지 반영 전 매수·매도 기준 거래대금이며 분모는 체결 전 NAV입니다. Gross와 Net의 차이에는 거래비용 외에 복리와 경로 차이도 반영됩니다.

![월평균 회전율 비교](figures/08_turnover_matrix_3x3.png)

![전략별 모형 거래비용](figures/09_transaction_cost_matrix_3x3.png)

## Streamlit Dashboard

원본 7개 메뉴의 코드는 app.py와 dashboard/에 있습니다. 전체 화면은 비공개 연구 산출물이 필요합니다. 공개 데모는 합성 국면 입력과 별도의 동결 집계 성과를 표시합니다. 화면 확인 범위는 [검증 기록](validation/final_polish_validation.json)에 있습니다.

## 설치와 실행

Windows CMD와 Python 3.12 x64에서 setup.bat을 실행한 뒤 아래 명령으로 공개 데모를 엽니다.

~~~cmd
.venv\Scripts\python.exe -m streamlit run demo_app.py --server.address 127.0.0.1
.venv\Scripts\python.exe validation\smoke_public.py
~~~

examples/는 명시적으로 표시된 가상 입력입니다. results/는 별도의 동결 성과 요약이며 figures/에는 기존 그래프가 있습니다.

src/는 핵심 엔진, notebooks/와 scripts/는 과거 개발 근거, validation/은 이전 검증 이력·공개 데모 테스트를 담습니다. 노트북은 출력과 개인 환경 정보를 제거한 검토본입니다. 기존 실패 및 조건부 판정은 별도로 보존했습니다.

## 연구 한계

성과는 과거 모의투자에서 관측했습니다. 추가 전략을 같은 OOS에서 사후 비교했으므로 독립 구간 검증이 필요합니다. 대체 시계열 모델과 비교하거나 HMM 및 Soft Switching을 제거한 대조 실험은 수행하지 않았습니다. 재무 PIT에는 잔여 한계가 있으며 거시 데이터의 당시 빈티지는 확보하지 못했습니다. 거래비용과 기업행위 정산은 모형 가정과 근사에 의존합니다. 공개 예시의 국면 입력은 합성 데이터입니다. 원천 데이터와 학습 모델 가중치를 제외해 전체 연구를 공개 자료만으로 재현하기는 어렵습니다.

## 참고 문헌

- Vaswani 외, [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- [그림 출처](figures/SOURCES.csv)와 [기존 연구 검증 요약](validation/approved_summary.json).
