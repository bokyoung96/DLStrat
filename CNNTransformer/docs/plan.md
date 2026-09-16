# 한국 주식 모델 통합 계획

## 갱신 CSV 후행 열 대응

QW CSV의 무명 후행 열은 모든 행이 공백일 때만 제거한다. 값이 있는 무명 열·중간 무명 열·실제 종목 중복은 계속 거부한다. 먼저 합성 회귀 테스트로 경계를 확인하고 실제 갱신본 정합성 검사를 재개한다. 원본 CSV는 수정하지 않는다.

최종 갱신: 기본 Raw는 위 엄격한 검사를 유지한다. QW Refresh에 한해 이름 없는 후행 열을 명시적으로 격리하고 열 수/비어 있지 않은 셀 수/원본 SHA256을 manifest에 기록한다. 이름 있는 종목 열의 데이터는 제거하거나 보정하지 않는다. 원본 CSV는 보존하며 중간 무명 열과 종목 중복은 여전히 오류다. 새 snapshot을 검증 후 input/data로 교체하고 기존 것은 input/old에 보관한다. 학습·추론·이미지 생성은 실행하지 않는다.

## 범위

독립적으로 옮길 수 있는 `stock` 폴더에 순수 CNN, Grads 기본 Transformer,
동일 Transformer의 MFD 후처리만 제공한다. 사용자는 한국 주식 범위와 Grads
기본 모델을 선택했고, 짧은 파일명, 객체 중심 구성, unique Enum 경로,
MacBook Pro 학습 지원을 요청했다. 기존 PriceTrends/Grads 파일은 변경하지 않는다.

## 구조와 계약

- `core/path.py`: `@unique Data`와 `Paths`. processed 데이터 루트와 산출물 루트 분리.
- `core/conf.py`: JSON 설정을 검증하는 `Config` 객체. 상대 경로는 설정 파일 기준.
- `core/device.py`: auto/mps/cuda/cpu 선택. MPS는 사용 가능할 때만 선택한다.
- `data/read.py`: `Market`가 Grads 가격/특성/과거 유니버스를 읽는다.
- `data/panel.py`: 43개 특성 패널과 학습 구간만으로 fit하는 `Scaler`.
- `data/set.py`, `split.py`: 원본 패널을 참조하는 윈도우 인덱스와 시간 분할.
- `cnn/model.py`, `image.py`: 기존 순수 CNN과 OHLCV 차트 렌더러.
- `transformer/model.py`, `groups.py`: Grads 그룹별 투영 Transformer만 보존.
- `mfd/score.py`: full/pm/liq/tech 순위 분산, confidence, 선택 마스크.
- `train/fit.py`, `predict.py`: 두 backbone의 학습, checkpoint, 추론을 객체로 제공.
- `backtest/run.py`: 날짜별 점수의 Q1(하위)~Q5(상위), 공통 진입 규칙/비용.
- `run.py`: inspect, images, train, score, backtest 명령. 무거운 단계는 명시 실행.
- `config.json`, `README.md`, `tests/`: 이식 설정, 사용법, 회귀·통합 검사.

## 데이터와 동작

Grads KR processed snapshot을 공통 입력으로 사용하고 원본 raw 갱신일과
processed 데이터 마지막 날짜를 inspect에서 확인할 수 있게 한다. 가격은
Grads 수정 OHLC/거래량을 CNN과 수익률 라벨에 함께 사용한다. 특성은 기존
가격 파생 40개와 당일 횡단면 파생 3개로 구성한다. 유니버스는 신호 종료일 기준.
모델 점수는 공통 date/asset/prob_up 형식 또는 날짜×종목 parquet로 저장한다.

순수 Transformer와 MFD는 체크포인트를 공유한다. MFD는 3번째 별도 학습 모델이
아니라 같은 모델의 입력 마스킹 추론과 후처리 전략이다. TFT, 수급 MLP,
CNN-Transformer fusion, crash/MDD head는 포함하지 않는다.

## 의도적 변경

기존 CNN은 차트 종료 다음 거래일을 라벨 시작으로 사용했으나 새 공통 라벨은
신호일 종가 대비 H 거래일 후 종가 상승 여부다. 기존 모델 가중치와 점수의
자동 호환을 보장하지 않으며 다른 PC에서 새로 학습한다.

학습/검증/평가를 시간 순서로 분리하고 라벨 종료가 다음 구간을 침범하는 샘플을
제외한다. 평가 연도로 checkpoint를 고르지 않는다. 정규화 통계와 종목/특성
순서, 설정, 데이터 식별 정보를 checkpoint에 저장한다. 향후 데이터 갱신으로
기존 checkpoint의 정규화가 변하지 않는다.

## 검증 및 순서

1. 기존 모델 수치 동작·차트·MFD·Q 분위수 기준을 테스트로 고정한다.
2. 데이터/모델 부분을 독립적으로 옮기고 경로 의존성을 제거한다.
3. 공통 윈도우/시간분할/학습/추론/백테스트를 연결한다.
4. 합성 소규모 데이터로 CLI 및 checkpoint 왕복·회귀 검사를 실행한다.
5. 실제 Grads 데이터는 스키마·날짜·필수 필드만 검증한다.
6. 다른 위치로 복사한 폴더에서 실행되는지 확인한다.

이 PC에서 실제 데이터의 학습 및 대량 이미지 생성은 실행하지 않는다.
Mac MPS 실기 성능 검증은 대상 Mac에서 수행해야 한다. 기존 의존 라이브러리
(numpy/pandas/pyarrow/Pillow/torch)를 사용하고 새로운 런타임 프레임워크는 추가하지 않는다.

## 완료 및 승인된 추가 범위

추가 요청: CNN은 TEST 구조(32/64/128, dropout0.3, 단일 모델)만 노출하고
PRODUCTION용4층/설정 항목을 제거한다. raw.csv는 원종가만이므로 raw_close.csv 및
Data.RAW_CLOSE로 명확히 구분한다. price.parquet의 수정 OHLC+원거래량+mcap 구조는 유지한다.
회귀 검사를 먼저 갱신하고 코드·문서·데이터 manifest를 함께 변경한 뒤 전체 검사를 수행한다.

사용자가 코드 오류·편향 교정 및 보고를 추가 요청했다. 이에 원종가 `raw.csv`를
snapshot에 포함하고 거래대금 관련3개 특성을 교정했으며, 음수값·결측 통계·평가 날짜·
체결 가능성·출력 덮어쓰기 문제를 관리했다. 상세 변경과 미해결 자료 한계는 `audit.md`에 있다.

위 순서1~6을 완료했다. 41개 테스트,28개 소스 타입 검사,lint,복사 폴더 및 패키지 실행,
실제 입력 패널 적재를 확인했다. 검증 범위는 `check.md`와 `data.json`에 기록했다.

## QW raw refresh integration (2026-09-16)
- Preserve existing models and training universe; add raw CSV adapter and standalone forty-feature generation.
- Normalize vendor dates/tickers/encodings, reject ambiguous values, preserve missingness and auxiliary source coverage.
- Store market type, K200, sector, trade status, float cap, shares and benchmark independently of model tensors.
- Build a complete immutable snapshot in a new directory, validate it, then atomically switch only config.data. Existing input and checkpoints remain available.
- Test parser, point-in-time missingness, feature formulas and refresh failure before use on real raw files. Do not run actual training or image generation.
- Report stale/corrupt trade status and sector coverage explicitly; no forward fill or invented membership.

## QW workbook output and input cleanup
- Inspect the existing macro/output contract before deciding Excel import layout.
- Use input/raw for QW-generated source files, input/data for the active model dataset, input/old for previous versions. Keep config paths portable and stable.
- Accept observed Excel output layout directly without requiring a manually prepared benchmark parquet. Preserve CSV compatibility and reject ambiguous duplicate sources rather than select stale data silently.
- Read cached workbook data only; do not run QW macros or invent formulas/results. No financial/consensus files imported.
- Regression-test file resolution, Excel date/header handling, and update publish/rollback. Move existing datasets only after checking all resolved paths stay inside stock/input; retain them in old.

## Model configuration names and accepted review policies
- Retain historical membership eligibility and lag=0 support as user-approved policies; document their implications, without changing strategy logic.
- Keep model names cnn/transformer/mfd. Remove TEST/PRODUCTION model labels from current descriptions; tests/ remains the code verification directory.
- Add runnable cnn.json/transformer.json/mfd.json beside the existing config.json, populated from its effective values. Make defaults explicit where relevant; fixed CNN architecture remains in code and is documented separately.
- Keep existing CLI/checkpoint paths compatible and package the new JSON files. Validate all configs and actual constructed model settings without real data, training or image generation.
- Discuss medium-severity fixes and retain them as pending rather than silently applying behavior changes requested only for discussion.

## Separate backtest configuration
- Move costs, step, lag and date range into a standalone backtest.json and BacktestConfig; remove them from model JSON/config schema.
- Backtest CLI defaults to backtest.json and accepts --config for an alternate backtest config. Scores path can be in JSON or --scores. Model settings are not needed to evaluate saved scores.
- start is the first allowed signal date; end is the last allowed exit date (inclusive). Null uses available bounds. Incomplete holding intervals are excluded; empty ranges fail clearly.
- Preserve lag=0 allowance and current quintile/cost math. Preserve old checkpoint loading by dropping historical backtest-only keys from saved model config, but reject those keys in new model config files.
- Protect config/date/cost behavior with synthetic tests before implementation. Do not read or update active raw data.

## Restore month-end rebalancing
- Original PriceTrends backtest/engine.py RebalancePlanner and config.py use M/ME, actual last trading-date values, signal+lag entry, next month-end exit. Final available date is liquidation endpoint even in a partial month.
- Add rebalance=month_end (default BacktestConfig/backtest.json), preserving optional trading_days mode with step. lag0 remains allowed.
- Plan months from the shared price calendar, not 20-day counts or sparse scores. Require a score on scheduled signal dates; do not substitute an earlier signal silently. Restrict signals to score coverage and start/end, retain next endpoint for liquidation.
- Metadata eligibility checks apply only to selected rebalance signals. Monthly holds have variable length and exit on next anchor, not entry+20. Final partial period follows legacy terminal liquidation and is documented.
- Test weekends/removed holiday dates, uneven month lengths, lag0/1, missing scores, date boundaries, terminal partial liquidation and legacy planner schedule parity. Keep fixed-day tests explicit. No active raw data access or actual market training/backtest.
# Weekly rebalancing

## CNN mean and backtest selection

- Add cnn_mean as equal-weight probability aggregation of independent CNN windows 5/20/60, all with the same configured prediction horizon. Require all three probabilities per date/asset.
- Add a runnable cnn_mean.json; images/train/score commands orchestrate the three CNNs sequentially for portability and bounded device memory.
- BacktestConfig.model selects cnn/cnn_mean/transformer/mfd. Without an explicit scores path, resolve the selected model's JSON and its yearly saved score paths; cnn_mean combines its three CNN score files directly.
- Preserve explicit --scores / scores paths for existing runs. Record selected model, source hashes, aggregation details and save actual evaluated scores for reproducibility.
- Test exact averaging, missing values, source/model selection, date overlap, CLI routing and weekly integration with synthetic inputs only.

- Extend the shared calendar with week_end (Friday-anchored weeks, last observed trading day), preserving month_end as default and trading_days mode.
- Reuse lag, score bounds, missing-score validation and terminal partial-period liquidation. Keep month_end API compatibility.
- Verify weekly holiday handling, sparse scores, long lag and Job date bounds using synthetic data; rerun existing regression tests.
- Explain CNN's current single-window scoring without changing model aggregation.
