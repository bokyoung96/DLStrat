# stock — 한국 주식 모델 실험

한국 주식 데이터를 공통으로 사용하는 CNN·Transformer·MFD 실험 프로그램입니다.
Mac에서 데이터 검증, 모델 선택, 입력 준비, 연도별 학습, 점수 생성, 백테스트를 순서대로 실행합니다.
PriceTrends·Grads의 원래 설치 경로를 참조하지 않으므로 이 `stock` 폴더를 옮겨 사용할 수 있습니다.

## 1. Mac에서 시작하기

[uv 설치 안내](https://docs.astral.sh/uv/getting-started/installation/)에 따라 uv를 준비한 뒤,
`input/data`를 포함한 stock 폴더를 Mac으로 복사합니다. Windows에서 만든 `.venv`는 옮기지 않습니다.

```bash
cd /복사한/경로/stock
uv sync --locked
uv run --locked stock pipeline
```

Python 3.11과 패키지 버전은 `.python-version`, `pyproject.toml`, `uv.lock`으로 고정합니다.
기본 장치는 `auto`이며 사용 가능한 MPS → CUDA → CPU 순서로 선택합니다.
Apple Silicon Mac에서는 ARM64 환경을 사용합니다. CNN·Transformer는 MPS에서
배치 64의 1 epoch 합성 데이터 학습·검증·체크포인트 재로딩·추론을 검증했습니다.
전체 데이터 학습 시간은 아직 측정하지 않았습니다.

Windows 가상환경이 이미 복사되어 있다면 먼저 `.venv`를 `.venv-windows-backup`으로
이동해 보관한 뒤 `uv sync --locked`로 Mac용 `.venv`를 만듭니다.
이 저장소에서는 `CNNTransformer` 폴더에서 아래 명령을 실행합니다.

```bash
# MPS 학습·저장·재로딩 검증 (실험 결과 대신 임시 폴더 사용)
uv run --locked python -m unittest tests.test_mps
# CNN → Transformer 학습, 점수 생성, 백테스트 (2020~2026)
uv run --locked stock pipeline --models cnn,transformer --device mps
```

MPS가 없는 환경에서는 MPS 테스트가 건너뛰어집니다. 실제 실행의 `--device mps`는
MPS를 사용할 수 없으면 오류로 중단합니다.

학습 시작 로그는 모델·평가연도·입력 데이터·학습/검증 기간·제외 표본 수를 줄별로 표시합니다.
학습·검증·점수 생성은 `tqdm`으로 처리량, 진행률, 경과 시간, 예상 잔여 시간을 표시하며,
학습·검증에는 평균 loss도 표시합니다. 백그라운드 로그에서는 시작·완료 및 약 10초마다
진행률을 새 줄에 기록하므로 `tail -F`로 읽을 수 있습니다.

실행하면 먼저 데이터 무결성을 확인하고 아래 메뉴를 표시합니다.

| 선택 | 모델 | 실행 내용 |
|---|---|---|
| 1 | cnn | 기본 20일 이미지 CNN 하나 |
| 2 | cnn_mean | 5·20·60일 CNN 세 개의 상승 확률 평균 |
| 3 | transformer | 43개 수치 특성 Transformer |
| 4 | mfd | Transformer의 4개 입력 view로 안정적인 종목 선택 |
| 5 | all | 위 모델 모두 실행, 공유 모델의 중복 학습 방지 |

`1,3`처럼 여러 모델을 선택할 수 있습니다. 명령행에서 바로 지정할 수도 있습니다.

```bash
uv run --locked stock pipeline --models cnn
uv run --locked stock pipeline --models cnn_mean,transformer,mfd
uv run --locked stock pipeline --models all --years 2020:2026
uv run --locked stock pipeline --models transformer --year 2026
```

별도 옵션이 없으면 **2020~2026년 평가**를 실행합니다. 여러 모델의 설정이 같은 체크포인트
경로를 사용하면서 학습 조건은 다르면 오류로 중단합니다. 모델 JSON은 서로 자동 동기화되지 않습니다.

## 2. 프로그램 실행 순서

```mermaid
flowchart TD
    A["UV 환경 준비"] --> B["활성 데이터 해시·날짜·필수 피처 검증"]
    B -->|실패| X["중단 · 오류 로그 기록"]
    B -->|통과| C["모델 선택"]
    C --> D["선택한 Transformer 계열의 43개 피처 구성 확인"]
    D --> E["선택한 CNN의 이미지 캐시 준비"]
    E --> F["모델별 · 평가연도별 새 가중치 학습"]
    F --> G["매 epoch 검증 · 최적 가중치 저장"]
    G --> H["해당 연도 전용 모델로 점수 생성"]
    H --> I["CNN 평균 / MFD 점수 처리"]
    I --> J["연도별 OOS 점수 연결"]
    J --> K["모델별 연속 Q1~Q5 백테스트"]
    K --> L["성과 · NAV · 거래 · 로그 저장"]
```

선택하지 않은 모델의 준비 단계는 건너뜁니다. 실제 코드에서는 CNN을 연도별로 학습한 직후
그 연도의 점수를 저장하며, Transformer/MFD 점수와 CNN 평균은 필요한 학습이 끝난 뒤 처리합니다.
여러 평가연도의 점수는 연결한 뒤 모델마다 한 번의 연속 백테스트에 사용합니다.

| 하고 싶은 작업 | 명령 |
|---|---|
| 입력 준비까지만 | `uv run --locked stock pipeline --models cnn_mean --prepare-only` |
| Transformer 데이터·피처 확인만 | `uv run --locked stock pipeline --models transformer --prepare-only` |
| 중단 후 완료 단계 재사용 | `uv run --locked stock pipeline --models all --resume` |
| raw 변경 후 데이터·피처 갱신부터 | `uv run --locked stock pipeline --refresh --models transformer` |
| 장치 직접 지정 | `uv run --locked stock pipeline --models cnn --device mps` |

`--prepare-only`라도 CNN을 선택하면 **실제 이미지를 생성**합니다.
`--resume`은 같은 실행 옵션으로 사용하세요. 완료 기록과 산출물 해시가 일치하는 단계만
건너뛰며, 중단된 epoch의 중간 가중치부터 이어 학습하는 기능은 아닙니다.
재사용 옵션 없이 다시 실행하면 기존 체크포인트·점수와 충돌할 수 있습니다.
파이프라인 밖에서 만든 결과는 완료 기록이 없으므로 자동 재사용하지 않습니다.

## 3. 학습·검증·테스트를 이해하기

### 연도별 rolling: 매년 새 모델을 만든다

기본 `train_years=7`은 **평가연도 직전 7년을 개발 구간으로 사용한다**는 뜻입니다.
7년마다 한 번 학습하는 것이 아닙니다. 매 평가연도마다 가중치를 처음부터 새로 학습합니다.

| 평가연도 | 개발 구간 | 최종 평가에 사용하는 모델 |
|---|---|---|
| 2020 | 2013~2019 | 2020년 전용 모델 |
| 2021 | 2014~2020 | 2021년 전용 모델 |
| 2022 | 2015~2021 | 2022년 전용 모델 |
| 2023 | 2016~2022 | 2023년 전용 모델 |
| 2024 | 2017~2023 | 2024년 전용 모델 |
| 2025 | 2018~2024 | 2025년 전용 모델 |
| 2026 | 2019~2025 | 2026년 전용 모델 |

각 개발 구간의 앞 80%는 학습, 뒤 20%는 검증에 사용합니다.
대략 5.6년/1.4년이지만 정확한 경계는 해당 구간의 거래일 수로 정합니다.
미래 수익률 라벨이 분할 경계를 넘는 표본은 제외합니다.

학습·검증에서는 `close[t+horizon]`이 결측·무한대·음수인 표본을 제외합니다.
관측된 0원은 손실 정답으로 유지하며, 결측 가격을 0원이나 직전 가격으로 채우지 않습니다.
연도별 `audit.json`에 제외 건수와 종목·신호일·정답일을 기록합니다.
이 탐색용 정책은 `observed_outcomes`로 체크포인트와 점수에 표시하며,
이전 `complete_outcomes` 산출물과 혼합하지 않습니다. 정답이 관측된 표본만 학습하므로
상장폐지 등 불리한 사례가 덜 반영될 수 있습니다.
예측 표본은 미래 정답 가격으로 걸러내지 않으며, 백테스트의 보유 종목 가격·체결 검사는 유지합니다.

### Epoch: 같은 모델이 학습 데이터를 한 바퀴 보는 것

연도별 모델 생성과 epoch 반복은 서로 다릅니다.

```text
2026년용 모델을 새로 초기화
  → 학습 표본 전체를 한 바퀴 보고 가중치 수정: epoch 1
  → 검증 표본으로 현재 모델 채점
  → 같은 학습 표본을 다시 보며 가중치 개선: epoch 2
  → 검증 표본으로 다시 채점
  → 최대 10 epoch까지 반복
  → 검증 손실이 가장 작았던 epoch의 가중치를 선택
  → 선택한 모델을 고정하고 2026년 점수 생성
```

각 epoch에서 모델을 다시 초기화하지 않습니다. 다음 평가연도용 모델을 만들 때 초기화합니다.
검증 오차가 3개 epoch 연속 개선되지 않으면 일찍 종료합니다(`patience=3`).

### 왜 중간에 검증 구간을 두나?

학습 데이터를 계속 반복해서 보면 그 데이터를 외워서 학습 오차만 줄어들 수 있습니다.
검증은 **얼마나 학습된 모델을 사용할지 고르는 과거 구간**입니다.
여기서는 가중치를 수정하지 않지만, 최적 epoch 선택과 조기 종료에 영향을 줍니다.

| 구분 | 하는 일 | 모델 개발에 쓰이나? |
|---|---|---|
| 학습 / Train | 오차를 줄이도록 가중치 수정 | 예 |
| 검증 / Validation | 최적 epoch 선택, 조기 종료 결정 | 예 |
| 테스트 / Test | 선택이 끝난 모델의 다음 연도 성능 평가 | 평가용 |
| OOS / Out-of-sample | 개발에 사용하지 않은 이후 구간에서 평가한다는 의미 | 현재는 연도별 테스트 구간 |

예를 들어 2026년 백테스트를 보고 최적 epoch를 고르면, 2026년 결과를 모델 개발에 이용한 셈입니다.
검증 구간은 그 선택을 2026년 이전 데이터 안에서 끝내기 위해 둡니다.
OOS 성과를 반복해서 확인하며 설정을 바꾸면 그 구간 역시 순수한 최종 평가로 보기 어렵습니다.

기본 2020~2026 전체 실행에서 CNN 하나는 7회, CNN 평균은 3종류 × 7년 = 21회,
Transformer는 7회 학습합니다. MFD는 별도로 학습하지 않습니다.
전체 선택에서는 CNN 20일과 Transformer의 중복 학습을 피하므로 총 28개의 연도별 모델을 만듭니다.
각 모델은 최대 10 epoch를 실행합니다.

## 4. 모델별 입력과 출력

| 모델 | 입력 | 구조·처리 | 출력 |
|---|---|---|---|
| CNN | 수정 OHLC·원거래량 차트 | 3층 CNN, 채널 32→64→128, dropout 0.3 | 상승 확률 |
| CNN 평균 | 5·20·60일 이미지 | 세 CNN의 확률을 동일가중 평균 | `(p5+p20+p60)/3` |
| Transformer | 60거래일 × 43특성 | d_model=64, heads=4, layers=3, ff=128 | 상승 확률 |
| MFD | 같은 Transformer의 full/pm/liq/tech 입력 view | view 간 순위 분산으로 선택, 기본 keep=0.8 | 선택 종목의 full 상승 확률 |

CNN 평균은 세 확률 중 하나라도 없으면 평균도 결측으로 둡니다.
MFD는 별도의 신경망이 아니며 같은 연도의 Transformer를 사용합니다.
MFD의 최종 값은 분산값이 아니라 선택된 종목의 원래 full 상승 확률입니다.
동점 때문에 선택 수가 정확히 80%는 아닐 수 있습니다.

### 이미지 길이와 예측기간은 별개

| 설정 | 의미 | 기본값 |
|---|---|---|
| `cnn_window` | CNN에 표시되는 거래일 수 | 단일 CNN은 20, 평균은 5·20·60 |
| `lookback` | Transformer 입력 거래일 수 | 60 |
| `horizon` | 학습 라벨의 미래 수익률 기간 | 20 |
| `train_years` | 각 연도 모델의 과거 개발 구간 | 7년 |
| `years` | 평가연도 목록 | 2020~2026 |

예를 들어 20일 CNN은 과거 20일을 그린 이미지로 미래 20거래일 후 종가 상승 여부를 학습합니다.
이미지의 이동평균 준비 구간까지 포함하면 5·20·60일 이미지에 필요한 과거 행은 각각 9·39·119개입니다.
각 이미지에는 그 window와 같은 길이의 이동평균선 하나가 들어갑니다.

이미지 캐시는 전체 유효 기간에 대해 만들지만, 시점 t 이미지에는 t 이후 데이터를 넣지 않습니다.
각 연도 학습에서는 캐시의 과거 행만 선택합니다. 이미지 정규화도 해당 이미지 안에서만 수행합니다.
Transformer 정규화 통계는 각 fold의 학습 구간에만 맞추고, 검증·추론에서는 그 통계를 그대로 사용합니다.

`horizon`은 백테스트 리밸런싱 간격이 아닙니다. 점수 생성에는 미래 라벨이 필요하지 않으므로,
마지막 날짜 뒤의 20일 가격이 없어도 과거 입력과 체크포인트가 있으면 추론할 수 있습니다.

## 5. 데이터는 어디에 있고 무엇을 쓰나?

```text
stock/
  input/
    raw/                       QW 엑셀 · 갱신 CSV · qw_BM.xlsx
    data/
      price.parquet            수정 OHLC · 원거래량 · 총시가총액
      raw_close.csv            원종가
      features/
        features_price.parquet 기본 40개 특성
      universe_k200.parquet     일자별 KOSPI200 편입 여부
      market.parquet           시장 구분
      status.parquet           거래 상태
      sector.parquet           WICS 업종
      float.parquet            유동 시가총액
      shares.parquet           상장 주식 수
      benchmark.parquet        지수
      manifest.json            원본·산출물 해시와 경고
    old/                       갱신 과정에서 이전 묶음 보관 시 생성
```

현재 가격·보조 CSV 갱신 범위는 1999-12-28~2026-08-31, 6,572개 날짜·1,144개 종목입니다.
`price.parquet`는 날짜가 행이고 논리적으로 `(필드, 종목코드)`가 열인 넓은 표입니다.
저장된 열 이름은 tuple의 문자열 표현이며 `Market`이 이를 해석합니다.

`raw_close.csv`는 Excel 통합문서가 아닌 CSV입니다.
원종가 × 원거래량으로 거래대금을 계산해 turnover·amihud·pimpact 특성에 사용합니다.
수정가격과 원거래량을 바로 곱해 거래대금 단위가 어긋나는 것을 피하기 위한 별도 입력입니다.
수정 O/H/L의 범위 검사에는 수정 C를 사용합니다.

Transformer 기본 특성 40개는 `update`에서 생성합니다.
`Market.panel()`은 여기에 당시 유니버스 기준 3개 횡단면 특성을 계산해 43개 입력을 구성합니다.
시장·거래상태·업종은 신경망 입력에 직접 넣지 않습니다. 다만 turnover는 총시가총액을 사용합니다.
재무·컨센서스 자료는 사용하지 않습니다.

### QW 데이터를 갱신한 뒤

Windows QW 환경에서 `input/raw/QW Auto Refresh.xlsm`을 갱신하고 저장합니다.
매크로는 같은 폴더에 항목별 `qw_*.csv`를 생성합니다.
지수는 `qw_BM.xlsx`의 저장된 값을 직접 읽으므로 별도 parquet를 만들 필요가 없습니다.

```bash
uv run --locked stock update
# 또는 갱신부터 모델 실행까지
uv run --locked stock pipeline --refresh --models transformer
```

프로그램은 Excel 매크로를 실행하지 않습니다. 원본이 같으면 갱신 명령은 검증된 데이터를 재사용합니다.
원본 변경 시 새 데이터와 피처를 만든 뒤 활성 묶음을 교체합니다.
이전 묶음은 `old`에 보관될 수 있으며 자동 삭제하지 않습니다.
`input`은 Git에서 제외되어 있으므로 Git clone만으로 데이터가 따라오지 않습니다.

### 시작할 때 무엇을 검증하나?

파일 누락, 해시 불일치, 필수 피처 누락, 날짜 축 불일치 등 입력 무결성 문제는 실행을 중단합니다.
다음은 기록된 경고이며 실행을 막는 오류가 아닙니다.

- 수정 OHLC 범위 불일치 전체 2,738건 중 당일 KOSPI200 해당 건은 허용된 2003년 4건.
- 2026-08-31 KOSPI200 201개: 사용자 확인에 따른 한화머시너리 추가 편입 상황.
- 시가총액 0값 2건: turnover 계산에서는 결측 처리.
- QW CSV의 이름 없는 후행 107개 열: 변환에서 제외하고 원본·제외 수치를 보존.

이 검증은 공급자 파일의 당시 정보 정확성까지 증명하지는 않습니다.
과거 수정주가의 사후 개정 같은 공급자 측 한계는 남습니다.

## 6. 백테스트는 어떻게 진행되나?

설정은 모델 JSON과 분리된 `configs/backtest.json`에 있습니다.

| 설정 | 기본값 | 의미 |
|---|---|---|
| `universe` | kospi200 | kospi200 / kospi / all 중 신규 매수 후보 선택 |
| `execution` | actual | 거래정지 보유분 유지; strict는 기존 오류 중단 방식 |
| `rebalance` | month_end | 실제 마지막 거래일 기준 월말 리밸런싱 |
| `lag` | 0 | 현재 설정은 신호일 종가 체결 가정; 1이면 다음 거래일 종가 |
| `start` | 2020-01-01 | 평가 시작일 |
| `end` | 2026-08-31 | 평가·청산 종료일 |
| `buy_bps / sell_bps` | 0 / 0 | 매수·매도 비용, 1bp=0.01% |
| `initial_cash` | 1,000,000 | Q 포트폴리오별 초기 자금 |

파이프라인에서는 선택한 평가연도와 JSON 기간의 교집합을 사용합니다.
`--year 2020`이라면 2026년까지 현금 평가가 늘어나지 않도록 2020년 안으로 제한합니다.
`score_end=2026-07-31`은 모델 점수 생성 종료일입니다. 8월 데이터는 마지막 신호의 청산 평가에 씁니다.

학습 대상은 모델 JSON의 `training_universe` (`kospi` 또는 `kospi200`), 백테스트 대상은
`backtest.json`의 `universe` (`kospi200`, `kospi`, `all`)로 독립적으로 선택합니다.
현재 모델 JSON은 `kospi`, 백테스트 JSON은 `kospi200`입니다.
학습 범위를 바꾸면 새 모델 학습과 점수 생성이 필요하며, 기존 모델을 자동 변환하지 않습니다.
`all`은 저장된 점수가 있는 종목에 대해 지수·시장 필터를 끄는 옵션이지, 없는 점수를 생성하는 옵션이 아닙니다.
`kospi`는 당일 시장 구분 `KS`, `kospi200`은 당일 편입 여부를 사용합니다.
현재 구성종목을 과거에 소급 적용하지 않습니다. 정상 거래상태도 신호일 기준으로 적용한 뒤
상승 확률로 5분위 포트폴리오를 만듭니다.
Q1이 가장 낮은 점수, Q5가 가장 높은 점수이며 각 분위 안에서 동일 금액으로 투자합니다.

월말 신호에서 `lag`만큼 뒤의 거래일 종가에 진입하고 다음 월말에 매도를 시도합니다.
기본 lag=1에서는 청산부터 다음 진입까지 현금 구간이 있습니다.
수량은 진입 시 정한 소수 수량을 보유기간 동안 고정하고, 일별 자산은 `현금 + Σ(가격 × 수량)`으로 계산합니다.
수정가격 기준 수량이며 실제 정수 주식 주문이나 호가·시장충격을 구현한 것은 아닙니다.
현금배당을 별도로 더하지 않은 가격 수익률입니다.

`lag=0`도 선택할 수 있지만 같은 종가로 신호를 만들고 체결했다고 가정하는 낙관적 비교 옵션입니다.
주간은 `week_end`, 고정 거래일 간격은 `trading_days`와 `step`을 설정합니다.
`step`은 month_end/week_end에서는 사용하지 않습니다.

Transformer/MFD는 기본적으로 최근 60일 중 최소 57일의 선택한 학습 대상 이력을 요구합니다.
CNN과 대상 종목 수가 다를 수 있습니다. 학습 때 보지 못한 종목도 점수 대상에서 제외됩니다.
`execution=actual`에서는 매도일 거래량·가격·거래상태가 체결 조건을 만족하지 않으면
보유 수량을 유지하고 이후 거래일마다 매도를 재시도합니다. 묶인 자금은 새 매수에 사용할 수 없습니다.
진입 시 체결할 수 없는 종목의 배정액은 현금으로 남기며, 다른 종목에 재배분하지 않습니다.
일별 평가가격이 없으면 마지막 관측 가격을 유지하고 오래된 평가값이라는 기록을 남깁니다.
종료일에도 팔 수 없는 보유분은 `open_positions.csv`에 남기고 `info.json`을 미정산 상태로 표시합니다.
합병 대가·분할 신주·상장폐지 정산액을 데이터 없이 만들어내지 않습니다. 해당 기업행사 정산을 반영하기
전의 결과는 잠정 평가이며 확정 실현수익률이 아닙니다.
`events.csv`에 체결 불가·평가 결측 이벤트를 저장합니다.
`execution=strict`는 기존처럼 진입·청산 가격/거래량 문제가 있으면 중단합니다.

## 7. 설정 파일과 코드 구조

| 파일 / 폴더 | 책임 |
|---|---|
| `run.py` | 명령행 인자와 실행 명령 배분 |
| `pipeline.py` | 검증·모델 선택·단계 순서·완료 기록·재개 |
| `configs/config.json` | 공통 데이터 설정, 기존 단일 명령 기본값 |
| `configs/cnn.json / configs/cnn_mean.json` | 단일 CNN / 세 CNN 평균 설정 |
| `configs/transformer.json / configs/mfd.json` | Transformer / MFD 설정 |
| `configs/backtest.json` | 평가 날짜·리밸런싱·비용·자금 |
| `core/` | Config·Data enum·Paths·Device·로그 |
| `data/` | Raw·Refresh·Features·Market·Cache·Fold·Scaler |
| `cnn/` | CNN 네트워크·이미지 렌더러·확률 평균 |
| `transformer/` | Transformer 네트워크·특성 그룹 |
| `mfd/` | 4개 view의 순위 분산과 선택 |
| `train/` | 학습·검증·체크포인트·추론 |
| `backtest/` | 점수 출처·선택·달력·장부·성과·저장 |
| `tests/` | 프로그램 검증 코드, 모델 이름이 아님 |

모델 공통 기본값은 `batch=64`, `epochs=10`, `patience=3`, `lr=0.0001`,
`validation=0.2`, `workers=0`입니다.
Mac/Windows의 메모리 복제를 피하려고 workers는 0만 지원합니다.
`configs/`의 기본 설정 파일은 프로젝트 루트 기준으로 `input/data`와 `out`을 해석합니다.
그 밖의 사용자 지정 JSON은 JSON 파일 위치 기준으로 상대 경로를 해석합니다.
공유 모델의 학습 조건을 변경할 때는 함께 실행하는 JSON도 일치시켜야 합니다.

단일 단계 명령도 사용할 수 있습니다. 이때 모델별 JSON을 명시하면 설정 혼동을 줄일 수 있습니다.

```bash
uv run --locked stock inspect
uv run --locked stock images --config configs/cnn_mean.json
uv run --locked stock train --config configs/transformer.json --year 2026
uv run --locked stock score --config configs/transformer.json --year 2026
uv run --locked stock score --config configs/mfd.json --year 2026
uv run --locked stock backtest --model transformer
```

단독 backtest에서 `scores=null`이면 `configs/`의 해당 모델 JSON에 지정한 연도별 점수를 읽습니다.
`--scores 경로`로 직접 지정할 수도 있습니다. 백테스트 명령 자체는 학습이나 추론을 하지 않습니다.

## 8. 결과와 로그 읽기

```text
out/
  logs/pipeline-날짜-시간.log
  pipeline/단계식별값.json
  images/5 또는 20 또는 60/
  cnn_20_20/2026/model.pt
  cnn_20_20/2026/audit.json
  cnn_20_20/2026/scores/cnn/full.parquet
  cnn_mean_20/2026/scores/cnn_mean/full.parquet
  transformer_60_20/2026/model.pt
  transformer_60_20/2026/scores/transformer/full.parquet
  transformer_60_20/2026/scores/mfd_0.8/final.parquet
  backtest/모델/식별값/
```

콘솔과 로그 파일에서 단계 시작·완료·재사용·소요시간·결과 경로를 확인할 수 있습니다.
학습은 epoch별 학습/검증 손실과 30초 간격 배치 진행을 출력합니다.
점수 계산도 30초 간격으로 표본 처리량을 표시합니다.
입력 구성과 파일 해시 계산에는 배치 로그가 없는 시간이 있을 수 있습니다.

| 백테스트 파일 | 내용 |
|---|---|
| `scores.parquet` | 평가에 사용한 점수 |
| `returns.csv` | 예정 진입·종료 구간별 NAV 수익률; 지연 매도의 실제 체결일은 trades.csv |
| `nav.csv / equity.csv` | 일별 자산가치 / 초기 자금 대비 배수 |
| `holdings.csv / trades.csv` | 보유 수량 / 매매 금액·비용·현금 흐름 |
| `metrics.csv` | 누적수익률·CAGR·변동성·Sharpe·최대낙폭 |
| `events.csv / open_positions.csv` | 지연 체결·평가 결측 이벤트 / 종료일 미정산 잔고 |
| `info.json` | 설정·데이터와 점수 출처·체결 가정·미정산 상태 |

데이터·점수의 해시와 학습 경계를 확인하며, 다른 snapshot의 점수를 섞지 않습니다.
새 실험은 모델 JSON의 `out`을 새로운 폴더로 지정하세요.
기존 출처 기록이 없는 체크포인트와 점수는 이 프로그램에서 다시 생성해야 합니다.

## 9. 검증 범위와 관련 문서

파이프라인 관련 회귀 테스트31개, UV 설치·진입점과 Mac ARM64 wheel 해석,
실제 데이터의 사전 검증 경로를 확인했습니다.
이후 7년 기본값 변경에 대한 관련 테스트15개도 통과했습니다.
Mac에서의 실제 전체 학습·이미지 생성 시간과 MPS 연산은 아직 측정하지 않았습니다.

- [프로그램 실행 검증](docs/pipeline-check.md)
- [최신 실제 데이터 검사](docs/verified_data.json)
- [코드와 데이터 최종 검증](docs/final.md)
- [작업별 검증 이력](docs/check.md)

`docs/data.json`, `docs/download.json`은 과거 진단 기록이며 최신 데이터 상태는
`verified_data.json`과 현재 `input/data/manifest.json`을 기준으로 확인합니다.

## 저장된 백테스트 결과

[2026-09-17 결과·그래프·매매 예외 기록](results/20260917/README.md)을 저장소에 포함했습니다.
기존 코스피200 학습 모델을 사용한 결과이며, 미정산 보유분이 포함된 잠정 성과입니다.
