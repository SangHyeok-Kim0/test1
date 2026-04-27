# LS-ND: NLoS 검출 기반 Least Squares 측위 알고리즘

## 1. 개요

LS-ND (Least Squares with NLoS Detection)는 다중 기지국 환경에서 일부 기지국으로부터의 거리 측정값이 NLoS(Non-Line-of-Sight) 경로로 인해 양의 편향을 갖는 상황을 다루기 위한 알고리즘이다. 기본 아이디어는 측정값 중 NLoS로 의심되는 기지국을 **사전에 검출하여 제거한 뒤** 남은 LoS 측정값들만으로 비선형 최소제곱(Nonlinear Least Squares)을 수행하는 것이다.

NLoS 검출에는 모든 3-BS 조합으로부터 얻은 위치 추정값들의 분포를 활용하여, 각 기지국이 위치 추정에 기여하는 방향(잔차 투영, residual projection)으로 점수를 매기고 임계값으로 hard decision을 수행한다.

## 2. 시스템 모델

사용자의 위치를 $\mathbf{p} \in \mathbb{R}^2$, $i$번째 기지국 위치를 $\mathbf{b}_i$라 하자. 측정된 거리는 다음과 같이 모델링된다.

$$
\hat{d}_i = \|\mathbf{p} - \mathbf{b}_i\| + n_i + b_i^{\text{NLoS}}
$$

여기서 $n_i$는 측정 잡음, $b_i^{\text{NLoS}} \geq 0$은 NLoS 경로에 의한 편향이다. LoS인 경우 $b_i^{\text{NLoS}} = 0$, NLoS인 경우 양의 값을 가진다.

## 3. 알고리즘

### 3.1 기본 LS 측위

모든 기지국을 사용하는 비선형 LS는 다음 문제를 푼다.

$$
\hat{\mathbf{p}}_{\text{LS}} = \arg\min_{\mathbf{p}} \sum_{i=1}^{N} \left( \hat{d}_i - \|\mathbf{p} - \mathbf{b}_i\| \right)^2
$$

본 구현에서는 Levenberg-Marquardt 알고리즘으로 푼다 (`scipy.optimize.least_squares(method='lm')`).

### 3.2 잔차 투영 점수 (Residual Projection Score)

각 사용자에 대해 가능한 모든 3-BS 조합 $\mathcal{C} = \{c_1, c_2, \ldots, c_M\}$ (단, 일직선상 BS 조합은 제외)에서 LS를 수행하여 위치 추정값 집합 $\{\hat{\mathbf{p}}^{(m)}\}_{m=1}^{M}$을 얻는다. 이를 PEL(Position Estimate List)이라 한다.

기지국 $i$에 대한 점수는 다음과 같이 정의한다.

- $\mathcal{P}_{\text{in}}(i)$: BS $i$를 포함하는 조합의 위치 추정값 집합
- $\mathcal{P}_{\text{out}}(i)$: BS $i$를 포함하지 **않는** 조합의 위치 추정값 집합

$$
\Delta_i = \text{median}(\mathcal{P}_{\text{in}}(i)) - \text{median}(\mathcal{P}_{\text{out}}(i))
$$

$$
\mathbf{r}_i = \frac{\bar{\mathbf{p}} - \mathbf{b}_i}{\|\bar{\mathbf{p}} - \mathbf{b}_i\|}, \quad \bar{\mathbf{p}} = \text{mean}(\mathcal{P}_{\text{all}})
$$

$$
s_i = \sqrt{\hat{d}_i} \cdot (\Delta_i \cdot \mathbf{r}_i)
$$

$\mathbf{r}_i$는 PEL의 평균 위치에서 BS $i$를 향하는 단위 벡터의 반대 방향이다. NLoS 편향이 있는 BS $i$는 그 BS를 포함하는 LS 추정 결과를 BS로부터 멀어지는 방향(즉 $\mathbf{r}_i$ 방향)으로 끌어당기는 경향이 있으므로, $s_i$가 양수로 크게 나타나면 NLoS일 가능성이 높다.

### 3.3 Hard Decision

각 사용자별로 점수 벡터 $\{s_i\}_{i=1}^{N}$의 중앙값과 MAD(Median Absolute Deviation)를 이용하여 임계값을 정하고, 이를 초과하는 BS를 제거한다.

$$
\tau = \text{median}(s) + k_{\text{res}} \cdot \text{MAD}(s)
$$

$$
\mathcal{N}_{\text{NLoS}} = \{ i \,|\, s_i \geq 0 \text{ 그리고 } s_i \geq \tau \}
$$

단, 너무 많은 BS가 제거되어 측위에 필요한 최소 개수($\geq 5$개)가 남지 않으면, 점수가 가장 높은 순서대로 일부만 제거한다.

### 3.4 최종 측위

$$
\hat{\mathbf{p}}_{\text{LS-ND}} = \arg\min_{\mathbf{p}} \sum_{i \notin \mathcal{N}_{\text{NLoS}}} \left( \hat{d}_i - \|\mathbf{p} - \mathbf{b}_i\| \right)^2
$$

## 4. Pseudocode

```
Input : BS_positions (2 x N), d_hat (N x U), p (2 x U), k_res
Output: p_hat_LS (2 x U), p_hat_LS_ND (2 x U)

# Baseline LS
for u = 1..U:
    p_hat_LS[:,u] = LS(d_hat[:,u], BS_positions, p_init=p[:,u])

# 3-BS 조합 생성 (일직선 제외)
CombIDX = build_combinations(N, BS_positions)

# 모든 조합으로 PEL 계산
for u = 1..U:
    for m = 1..M:
        CDA_p_hat[u,m,:] = LS(d_hat[CombIDX[m], u],
                              BS_positions[:, CombIDX[m]],
                              p_init=p[:,u])

# Residual Projection Score 계산
for u = 1..U:
    for i = 1..N:
        score[i,u] = compute_residual_projection(...)

# Hard Decision + 재측위
for u = 1..U:
    NLoS_set = hard_decision(score[:,u], k_res)
    keep     = setdiff(1..N, NLoS_set)
    p_hat_LS_ND[:,u] = LS(d_hat[keep,u],
                          BS_positions[:,keep],
                          p_init=p[:,u])
```

## 5. 코드 구조

| 함수명 | 역할 |
|---|---|
| `is_collinear` | 3개 BS의 일직선 여부 판별 (PEL 품질 보호) |
| `least_sq` | LM 알고리즘 기반 비선형 LS |
| `build_combinations` | 일직선 조합을 제외한 nC3 조합 |
| `compute_cda_p_hat` | 조합별 LS 위치 추정값(PEL) 생성 |
| `compute_residual_projection_score` | $s_i$ 계산 |
| `hard_decision_remove` | 임계값 기반 NLoS BS 검출 |
| `main` | 데이터 로딩, LS와 LS-ND 비교, CDF 플롯 |

## 6. 하이퍼파라미터

| 이름 | 의미 | 기본값 |
|---|---|---|
| `k_res` | 임계값 $\tau$의 MAD 가중치 | `0.01` |
| `min_kept` | 최소로 남겨둘 BS 개수 | `5` |

`k_res`가 작을수록 더 공격적으로 NLoS BS를 제거하고, 클수록 보수적으로 제거한다. 데이터셋 특성에 따라 cross-validation으로 조정할 수 있다.

## 7. 결과 해석

평가 지표:
- **MAE**: 평균 절대 오차
- **Median**: 중앙값 오차 (이상치에 강건한 대표값)
- **p95, p99**: 상위 5%/1% 사용자의 오차 (worst-case 성능)

LoS 비율이 낮은 환경(NLoS가 많은 환경)에서 LS는 NLoS 편향을 직접 받아 큰 오차를 보이는 반면, LS-ND는 NLoS BS를 제거함으로써 MAE와 worst-case 오차 모두 크게 개선되는 것을 확인할 수 있다. CDF 곡선에서 LS-ND는 LS보다 왼쪽 위로 이동한 형태로 나타난다.

## 8. 장단점 및 한계

**장점**
- LS의 단순한 구조를 유지하면서 NLoS 환경에서의 성능을 개선
- BS 단위로 검출하므로 결과가 해석 가능

**한계**
- $\binom{N}{3}$개의 LS 문제를 사전에 풀어야 하므로 $N$이 크면 계산량이 급증
- 모든 BS가 NLoS인 사용자에 대해서는 검출 자체가 무의미
- `k_res`가 데이터에 의존적이며, 잘못 설정 시 오히려 LoS BS를 제거할 수 있음
- 점수 산출에 ground-truth 정보가 사용되지 않으므로, NLoS 편향이 작은 경우 검출이 어려움

## 9. 결론

LS-ND는 PEL 분포를 이용한 통계적 NLoS 검출과 표준 LS를 결합한 단순하고 효과적인 측위 알고리즘이다. 본 보고서에서는 알고리즘의 수학적 정의, 코드 구조, 사용법을 정리하였고, NLoS 환경에서 baseline LS 대비 유의미한 성능 개선을 확인하였다.
