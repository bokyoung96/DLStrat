# 모델과 JSON 설정

모델 이름은 cnn, transformer, mfd이다. 테스트용/운영용 모델 구분을 사용하지 않는다.
tests/는 프로그램 회귀 테스트를 담은 폴더이다.

## 실행 설정

stock 폴더의 cnn.json, transformer.json, mfd.json을 --config로 지정한다.
설정 파일과 데이터 경로는 같은 stock 폴더를 기준으로 해석하므로 어느 PC로 옮겨도 동일하다.
기존 config.json은 --config 생략 시 사용하는 기본 설정으로 유지한다.
각 JSON은 독립된 실행 설정이며, 공통 파일을 자동 상속하지 않는다.

```bash
python run.py images --config cnn.json
python run.py train --config cnn.json --year 2025
python run.py score --config cnn.json --year 2025

python run.py train --config transformer.json --year 2025
python run.py score --config transformer.json --year 2025
python run.py score --config mfd.json --year 2025
```

mfd는 동일 Transformer checkpoint에4개 view를 적용하는 후처리 방식이다.
독립적인 세 번째 신경망을 학습하지 않으며 train --config mfd.json은 거부한다.
Transformer의 입력 길이/예측기간을 바꾸면 mfd 설정도 같은 실험에 맞춘다.
실제 추론 신경망 구조·정규화는 checkpoint에 저장된 설정을 따른다.

## 주요 값

| 항목 | cnn | transformer | mfd |
|---|---|---|---|
| model | cnn | transformer | mfd |
| 모델 입력 | OHLCV 차트 | 가격 파생43특성 | 동일 Transformer의4개 view |
| 입력 기간 | cnn_window=20 | lookback=60 | lookback=60 |
| 예측 기간 | horizon=20 | horizon=20 | horizon=20 |
| 네트워크 폭 | 채널32/64/128, 코드 고정 | d_model=64 | 공유 checkpoint |
| 깊이 | convolution3개, 코드 고정 | layers=3 | 공유 checkpoint |
| attention heads | 해당 없음 | heads=4 | 공유 checkpoint |
| feed-forward 폭 | 해당 없음 | ff=128 | 공유 checkpoint |
| dropout | 0.3, 코드 고정 | drop=0.1 | 공유 checkpoint |
| 유효 입력일 비율 | 이미지 준비 이력100% | min_valid=0.95 | min_valid=0.95 |
| MFD 선택 | 해당 없음 | 해당 없음 | keep=0.8 |

cnn.json에는 Transformer 전용 layers/drop 등의 키를 넣지 않았다.
CNN의 채널과 dropout은 JSON에서 바꾸는 값이 아니며 cnn/model.py의 고정 구조이다.
min_valid도 현재 CNN 이미지 생성에는 적용되지 않는다.

## CNN 고정 구조

- 입력:1채널, 원본0~255 값. 상승/비상승2개 출력.
- Conv → BatchNorm → LeakyReLU(0.01) → MaxPool을3회 적용.
- 채널32 →64 →128. stride와 dilation은(1,1), max pooling은(2,1).
- Flatten 뒤 dropout0.3, 최종 선형 분류층. Xavier 초기화.
- 각 차트에는 기간과 동일한 이동평균1개가 포함된다.

| cnn_window | 이미지 높이×너비 | convolution kernel 순서 | 이동평균용 최소 원천 이력 |
|---|---|---|---|
|5|32×15|(3,2)/(3,2)/(3,2)|9일|
|20|64×60|(5,3)/(3,3)/(3,3)|39일|
|60|96×180|(5,3)/(5,3)/(3,3)|119일|

## Transformer 및 MFD

43개 특성은 price7/momentum11/volatility12/liquidity4/technical9개로 나눈다.
d_model64일 때 그룹 투영 차원은12/16/16/10/10이다.
시간축 Transformer 출력의 평균과 GRN을 거쳐2개 분류 출력을 만든다.
위 표는 실행 JSON의 값이며 Transformer 클래스 생성자의 생략 기본값과 혼동하면 안 된다.

MFD view는 full43개, pm18개, liq16개(변동성+유동성), tech9개이다.
나머지 입력은0으로 마스킹하며 동일한 가중치를 사용한다.
기본 선택 기준은4view 순위의 dispersion이고, keep0.8 이하 분위의 종목을 남긴다.
동률을 같이 처리하므로 반드시 정확히80%를 남기는 것은 아니다.
최종 점수는 선택된 종목의 원래 full 상승 확률이다.

## 공통 실행 값

| JSON 키 | 값 | 의미 |
|---|---|---|
|data / out|input/data / out|입력·출력 경로|
|device|auto|사용 가능한 MPS → CUDA → CPU|
|train_years|5|평가연도 전 개발 구간|
|validation|0.2|개발 날짜 중 마지막20%를 검증에 사용|
|years|[2025,2026]|평가연도. --year로 개별 실행 가능|
|batch|64|학습·추론 배치 크기|
|epochs / patience|10 / 3|최대 epoch / 검증 개선 대기|
|lr / seed|0.0001 / 42|Adam 학습률 / 난수 seed|
|workers|0|데이터 로더 프로세스 수|

손실함수는 CrossEntropy, optimizer는 Adam으로 코드에 고정돼 있다.
MFD는 학습을 재실행하지 않으므로 JSON의 학습 관련 값이 새 MFD 학습을 뜻하지 않는다.

## 백테스트 설정 분리

backtest.json은 모델 설정과 독립적이다. cnn/transformer/mfd/config.json에는 매매 비용을 넣지 않는다.

| 키 | 기본값 | 의미 |
|---|---|---|
|data / out|input/data / out|평가 데이터·결과 경로|
|model|transformer|cnn / cnn_mean / transformer / mfd|
|scores|null|직접 지정할 점수 parquet. null이면 선택 모델 JSON의 years/out에서 저장 점수 자동 조회|
|start|null|최초 허용 신호일 YYYY-MM-DD, 해당 날짜 포함|
|end|null|마지막 허용 청산일 YYYY-MM-DD, 해당 날짜 포함|
|rebalance|month_end|월말 month_end / 주말 week_end / 거래일 간격 trading_days|
|lag|1|신호에서 진입까지 지연 거래일.0허용|
|step|20|trading_days 모드에서만 사용하는 보유 거래일|
|buy_bps / sell_bps|0 / 0|매수·매도 비용(bp), 1bp=0.01%|
|initial_cash|1000000|각 Q 포트폴리오의 최초 현금, 소수 수량 계산 기준|

null 날짜는 가용 범위를 모두 사용한다. 월말 모드는 실제 월별 마지막 거래일 신호→lag거래일 뒤 진입→
다음 월말 청산이다. 마지막 end/가용 가격 날짜가 월중이면 그날 잔여 보유분을 청산한다.
기본 backtest.json에는 월말 모드에서 무시되는 step을 넣지 않았다.
trading_days 모드에서는 entry+step이 end 또는 데이터 끝을 넘으면 해당 거래는 평가하지 않는다.
평가할 거래가 없으면 빈 성과 파일 대신 오류를 낸다. 모델 horizon20은 예측기간이며 달력 월의
실제 보유 거래일 수와 같다는 뜻이 아니다. 월말 점수가 없으면 이전 날짜를 임의 대입하지 않는다.

```bash
python run.py backtest --config backtest.json --scores out/transformer_60_20/2025/scores/transformer/full.parquet
```

## 유지하기로 한 운용 정책과 남은 수정

cnn_mean.json은 5/20/60일 CNN을 같은 horizon(기본20)으로 각각 학습·추론하고 확률을 동일가중 평균하는 설정이다.
독립적인 네 번째 신경망을 학습하는 것이 아니라 CNN 세 개를 결합한다. 세 점수가 모두 있는 날짜·종목만 평균한다.
backtest.json의 model=cnn_mean, scores=null이면 해당 설정의 years에 있는 세 CNN 저장 점수를 직접 평균한다.
week_end는 금요일 기준 주의 마지막 실제 거래일을 사용한다. lag 및 마지막 부분 기간 청산은 month_end와 같다.

- Transformer/MFD의 기본60일 중 최소57일 K200 편입 이력 조건은 유지한다. CNN에는 같은 과거 편입일 조건이 없음을 비교 시 고려한다.
- lag=0 허용을 유지하고, 기본 lag1도 변경하지 않는다. 같은 날 종가를 관측하고 그 종가로 체결하는 결과는 lag1과 구분해서 해석한다.
- 일정 가격 차트는 중앙선으로 렌더링하며, 캐시 생성 중 원본 변경을 감지하고 BOM 설정을 지원하도록 수정했다.
- MFD는 네 확률이 모두 있는 종목만 순위 계산 전에 포함하도록 수정했다.
- 모델 JSON의 score_end는2026-07-31로 설정했다. score_start는 선택 사항이다. 이미지5/20/60에 필요한 과거 이력은9/39/119일이고 horizon과 별개이다.
- 자세한 최종 검증 및 다운로드 후 확인 항목은 final.md를 참조한다.
