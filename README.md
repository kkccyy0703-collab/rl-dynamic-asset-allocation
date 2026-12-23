# 정기적 현금유입을 고려한 강화학습 기반 동적 자산배분 전략 (G-Learning & GIRL)

**인하대학교 산업경영공학과 산업공학종합설계 최종 프로젝트**  
- **작성자**: 김우상  
- **지도교수**: 이우기 교수님  
- **핵심 키워드**: Goal-Based Wealth Management, Reinforcement Learning, G-Learning, GIRL (Gradient Inverse Reinforcement Learning), Dynamic Asset Allocation, Periodic Cash Inflows

---

## 1. 연구 개요 (Overview)
본 저장소는 **정기적 현금유입(적립식 납입)**과 **정해진 투자 마감 기한(25분기)**을 가진 장기 투자자를 위해, 엔트로피 정규화 기반 강화학습(**G-Learning**)과 역강화학습 파라미터 최적화(**GIRL**)를 결합한 동적 자산배분 프레임워크의 전체 시뮬레이션 데이터와 구현 코드를 포함합니다.

고변동성 시장 환경($\sigma_m = 25\%$, 99개 위험자산 + 무위험자산, 300개 몬테카를로 경로 중 150 학습 / 150 Out-of-Sample 평가)에서 전통적 전략(DCA, 60/40, All-Weather, TAA)과 성능을 비교 검증하였습니다.

---

## 2. 저장소 구조 (Repository Structure)
```text
rl-dynamic-asset-allocation/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── market_sim.py                      # GBM + 단일팩터 CAPM 99개 자산 시뮬레이터
│   ├── g_learning.py                      # G-Learning, GIRL 및 4대 비교 전략 구현
│   └── run_experiments.py                 # 전체 실험 실행 및 결과/시각화 자동 생성
├── data/
│   └── simulated_market_returns.csv       # 대표 고변동성 시나리오 분기별 수익률 데이터
└── results/
    ├── performance_summary.csv            # 전략별 정량 성과 비교표
    ├── wealth_trajectory.png              # 자산 성장 궤적 vs 목표 벤치마크 그래프
    ├── sharpe_and_tracking_comparison.png # 샤프 지수 및 목표 추종 오차(RMSE) 비교
    └── dynamic_glidepath.png              # 투자 기간별 동적 위험자산 비중 변화(Glidepath)
```

---

## 3. 실행 방법 (Quick Start)
```bash
pip install -r requirements.txt
python src/run_experiments.py
```

---

## 4. 주요 실험 결과 (Out-of-Sample Results)

| Strategy                     |   sharpe_ratio |   cagr_pct |   ann_vol_pct |   mdd_pct |   final_wealth_usd |   median_wealth_usd |   total_contrib_usd |   goal_achievement_pct |   goal_tracking_rmse_pct |
|:-----------------------------|---------------:|-----------:|--------------:|----------:|-------------------:|--------------------:|--------------------:|-----------------------:|-------------------------:|
| DCA (Equal-Weight)           |         0.3516 |       8.48 |         24.61 |    -34.79 |            18957   |             16420.4 |             11664.8 |                   48.7 |                    87.58 |
| 60/40 Portfolio              |         0.3471 |       6.43 |         14.77 |    -21.24 |            16448.2 |             15503.2 |             11664.8 |                   37.3 |                    72.95 |
| All-Weather (Risk Parity)    |         0.3517 |       6.09 |         13.09 |    -18.65 |            16118.6 |             15380.4 |             11664.8 |                   34.7 |                    71.07 |
| Tactical Allocation (TAA)    |         0.2753 |       6.06 |         15.69 |    -22.05 |            16416   |             14643.3 |             11664.8 |                   32   |                    74.65 |
| G-Learning (Proposed)        |         0.5106 |       9.7  |         16.76 |    -21.29 |            15820.5 |             15778.7 |             11664.8 |                   33.3 |                    15.57 |
| G-Learning + GIRL (Proposed) |         0.5082 |       9.53 |         16.34 |    -20.76 |            16319.2 |             16346.4 |             11999.7 |                   42   |                    10.91 |

![Wealth Trajectory](results/wealth_trajectory.png)
![Sharpe and Goal Tracking RMSE](results/sharpe_and_tracking_comparison.png)
![Dynamic Glidepath](results/dynamic_glidepath.png)

---

## 5. 참고 문헌 (References)
- Dixon, M., Halperin, I., & Bilokon, P. (2020). *Machine Learning in Finance: From Theory to Practice*. Springer.
- Leukam, F., Koffi, R. S., & Djagba, P. *Portfolio Optimization with Financial Goals and Fixed Investment Horizon using Reinforcement Learning*.
- Markowitz, H. (1952). Portfolio Selection. *The Journal of Finance*, 7(1), 77-91.
