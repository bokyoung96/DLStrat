# 최종 검증 결과

## 2026-09-16 완료 판정

코드 검토와 갱신 데이터 검증을 완료했다. 현재 데이터는 1999-12-28~2026-08-31의
6,572개 거래일과 1,144개 종목을 포함한다. 원본 13개 CSV의 모든 이름 있는 셀과
변환 결과, 활성 데이터 10개와 입출력 SHA256이 일치한다. 이전 활성 묶음
`input/old/60152cf7a3bf`도 해시를 검증한 뒤 사용자 요청에 따라 삭제했다.

2026-07-31 기준 CNN 5/20/60 입력은 각각 200종목이며 미래 가격 행 없이 생성 가능하다.
Transformer/MFD는 체크포인트 종목 필터 전 195종목이다. 총시가총액과 유동시가총액은
서로 다른 데이터임을 확인했다. 사용자 요청에 따라 모델 학습·추론·점수·이미지·실제 성과
백테스트는 실행하지 않았다. 상세 기계 판독 결과는 `verified_data.json`이며 `data.json`과
`download.json`은 갱신 전 진단 기록이다.

수정 OHLC 범위 검사는 수정 O/H/L/C끼리 수행했으며 원종가 C를 혼용하지 않았다. 전체 종목
2,738건 중 당일 KOSPI200 표본은 사용자가 허용한 2003년 4건이다. 원본을 고치지 않고 경고로
유지한다. 시가총액은 음수 0건, 0값 2건이다. 7월 31일 KOSPI200은 200개이고 8월 31일은
한화머시너리 추가 편입으로 원본상 201개인 정상적인 전환 상태다. QW의 이름 없는 후행 107개 열은 모델 종목으로 해석하지 않고, 원본 CSV를
보존한 채 제외 열·셀 수와 원본 해시를 manifest에 기록한다.

갱신 후 데이터 관련 회귀 테스트 42개 중 41개가 통과했고 Windows 심볼릭 링크 권한 1개만
건너뛰었다. mypy 42개 소스와 flake8도 통과했다. 아래 내용은 코드·합성 검증 과정과 근거다.

# 코드·합성 검증 계획과 근거

Scope: CNN 5/20/60, CNN probability mean, Transformer, MFD, rolling training, signal timing, quantity accounting, performance analysis and durable output.

Required evidence:

1. Perturb or remove observations after 2026-07-31 and prove that input windows and fixed-checkpoint scores on/before that date are unchanged. Cover 5/20/60 CNN history (including moving-average warmup), Transformer features/scaling and MFD cross-sectional computation.
2. Prove train/validation labels finish before their respective cutoffs. Inference eligibility must not require future labels. Distinguish input lookback from label horizon.
3. Add explicit scoring date bounds so 2026-08-31 data can value positions while scores stop at 2026-07-31. Verify month/week calendar semantics and long-lookback availability without using future rows.
4. Verify quantity times price accounting, transaction costs, cash intervals, daily NAV, terminal liquidation, independently reconciled returns and daily performance statistics.
5. Verify saved scores, holdings/trades, daily NAV, period returns, statistics and provenance. Interrupted writes must not masquerade as complete outputs.
6. Review model architecture/checkpoint reuse and common data provenance for CNN mean. Fix concrete errors with regressions; preserve user-approved historical membership policy and lag=0 option, explicitly identify same-close execution assumption.
7. Run full synthetic regression/static checks and record remaining external-data limitations. Do not claim zero bias merely from passing tests. Actual updated source coverage and point-in-time completeness remain unverified until available.

Implementation sequencing: inspect current code and two independent review lanes; add failing regressions for concrete findings; implement small changes; integrate quantity ledger and performance reporting; run requirement-level verification and update this report with evidence.

## 현재 판정

코드·합성 검증과 실제 갱신 데이터의 해시·스키마·입력 가능성 검증을 완료했다. 계산상 미래 참조는 차단했지만 공급업체가 과거 값을 언제 수정했는지까지 복원할 수 없으므로 point-in-time 정확성을 절대 보장하지는 않는다.

| 요구사항 | 수정·검증 근거 | 상태 |
|---|---|---|
| 가격×수량 | Ledger의 고정 소수 수량, 실제 일자 NAV, 거래비용, 재진입 전 청산, 현금 공백. 기간 수익률과 청산 NAV 독립 대사 | 통과 |
| 결과 저장 | scores.parquet, returns.csv, nav.csv, equity.csv, holdings.csv, trades.csv, metrics.csv, info.json. 저장본을 다시 읽어 p×q와 지표 대사 | 통과 |
| 성과 분석 | 일별 NAV 기준 CAGR/변동성/Sharpe(무위험금리0)/최대낙폭. 첫 매수비용 이전 초기 현금 기준 포함. 마지막 청산 이후 평가 종료일까지 현금 유지 | 통과 |
| 저장 실패 | 점수·평균·백테스트는 임시 폴더 완성 후 게시. 실패 시 최종 폴더 미생성·재시도. 학습 model.pt도 데이터 변경 검사 후 게시 | 통과 |
| 미래 참조 | 합성2019~2026-08-31의8월 값을1000배 변경하거나 제거해도7월까지 전체 피처·훈련 스케일러 동일.6월30일/7월31일 실제 고정 가중치 CNN5/20/60·평균·TF4view·MFD 출력 동일 | 통과 |
| 학습 라벨 | horizon5/20/60 경계 검사. 훈련/검증 대상의 미래 가격 누락 시 학습 중단, 명시된0원 종료가격은 손실로 유지 | 통과 |
| 날짜 설정 | config/cnn/cnn_mean/transformer/mfd.json score_end=2026-07-31, backtest.json end=2026-08-31. latest도 점수 범위 준수.7월31일 신호→8월31일 청산 | 통과 |
| 출처·재사용 | schema2, 입력창/예측기간/학습 경계/완료 라벨 정책/체크포인트·데이터 해시 검증. 모델·연도 간 다른 snapshot 혼합 거부. 계산 전후 변경 검사 | 통과 |
| 이미지·MFD 안정성 | 캐시 SHA256 및 생성 전후 검사, 일정 가격 중앙선, 네 view 완전 관측 후 순위, BOM 설정 지원 | 통과 |
| 실제 공급자 데이터 |8월31일까지 가격·보조자료와7월31일 입력 가능 종목, 거래상태·수정주가·편입자료 및 파일 해시 | 통과(원본 경고 유지) |

최종 코드 실행: unittest142개 중141개 통과, Windows 심볼릭 링크 권한1개 건너뜀(22.025초). mypy42개 소스·flake8 통과. 갱신 후에는 모델을 실행하지 않고 데이터·피처·스키마 관련42개 중41개 통과, 동일 권한1개 건너뜀으로 재검증했다. 실제 모델 학습·이미지 생성·시장 성과 비교 및 Mac MPS 실기 검증은 하지 않았다.

## 날짜 및 해석상 조건

- CNN 입력5/20/60의 이동평균 준비 기간은 각각9/39/119개의 과거 거래일이다. 미래5/20/60일을 입력으로 쓰는 구조가 아니다. 공통 예측 horizon은20이며, 이를60으로 바꾸더라도 추론에는 미래60일 가격이 필요하지 않는다. 해당 라벨을 평가하려면 미래 관측이 추가로 필요하다.
- Transformer 입력은60일이지만252일 수익률 등 피처 준비 기간도 필요하다. 실제 표본 수는 결측과 편입 이력 정책에 따라 달라진다.
- p×q의 q는 수정가격에 대응하는 소수 수량이다. 실제 정수 주문·호가·시장충격·체결량 제약은 구현한 것이 아니다. 현금배당을 별도로 더한 총수익률도 아니다.
- lag0은 이전 사용자 결정대로 남겨 둔 낙관적 당일 종가 비교 옵션이며 기본값은1이다. 해당 가정은 결과 info.json에 기록한다.
- 신규 편입 종목의 과거 편입 조건은 사용자 결정대로 유지했다. CNN과 TF/MFD의 대상 표본이 같지 않을 수 있으므로 성과 차이를 순수 모델 효과로만 해석할 수 없다.
- 최신 다운로드로 과거 수정주가·편입 이력이 개정됐다면, 현재 파일만으로 당시 투자자가 알았던 정보였는지 확정할 수 없다. 상장폐지 가격과 공급자 point-in-time 정의가 필요하다.
- 기존 출처 없는 점수는 재생성해야 하고, 완료 라벨 정책 이전 체크포인트는 재학습해야 한다. 모델 계층 자체는 그대로이며 검증·실행·저장 경로를 강화했다.

## 변경 파일 묶음

- backtest/ledger.py, metrics.py, output.py, job.py, source.py, conf.py: 수량 회계·성과·저장·출처.
- train/run.py, core/conf.py, cnn/mean.py 및 모델JSON: 학습 라벨 검사·날짜 제한·출처 검증·안전한 게시.
- data/cache.py, cnn/image.py, mfd/score.py, data/update.py: 기존 안정성 문제 수정.
- tests/test_ledger.py, test_final.py, test_causality.py, test_stability.py 및 기존 통합 테스트: 회계·저장·편향 회귀 검증.
- README.md, docs/models.md, review.md, check.md: 사용법과 검증 상태 갱신.
