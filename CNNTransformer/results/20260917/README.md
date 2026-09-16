# 2026-09-17 백테스트 결과

기존 KOSPI200 학습 모델의 2020-01-31~2026-08-31 평가 결과입니다.
현재 모델 설정의 `training_universe: kospi`로 재학습한 결과는 아닙니다.
미정산 종목과 기업행사 정산 누락으로 성과는 잠정치입니다.

- [성과·실행 조건·코드 변경 보고서](report-20260917.md)
- [전체 누적 수익률 비교](charts/all_models_return.png)
- [전체 낙폭·MDD 비교](charts/all_models_drawdown.png)
- [BM 대비 모든 분위 성과](charts/performance_vs_bm.csv)
- [거래 불가·매도 지연 요약](execution-event-summary.csv)
- [건별 지연 매도 및 미정산](execution-exceptions.csv)
- [전체 이벤트와 당일 가격·거래량·상태](execution-events.csv)
- [체결 조건 및 NAV 검증](execution-validation.json)

모델별 폴더에는 점수, 일별 NAV, 수익률, 거래·보유 내역, 이벤트, 미정산 잔고와 출처 해시를 보존했습니다.
`info.json`의 원본 입력/체크포인트 경로는 실행 당시의 로컬 출처 기록입니다.
원본 시장 데이터, 학습 체크포인트, 대용량 이미지 캐시는 이 결과 패키지에 포함하지 않았습니다.
`benchmark.csv`는 그래프에 사용한 날짜의 KOSPI200 가격지수이며 배당을 포함하지 않습니다.

그래프 재생성 (프로젝트 학습 환경 변경 없음):

```bash
uv run --no-project --with matplotlib --with pandas --with pyarrow python CNNTransformer/results/20260917/charts/plot_performance.py
```

PNG와 PDF, 그래프 입력 CSV, 생성 스크립트를 함께 저장했습니다.
