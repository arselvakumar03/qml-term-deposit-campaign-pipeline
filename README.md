# Hybrid Quantum-Classical Term Deposit Campaign Pipeline

This repository implements a reproducible three-stage campaign workflow:

1. calibrated subscription prediction with a genuine Qiskit state-fidelity kernel,
2. constrained six-customer selection with a slack-variable QUBO and variational
   quantum sampler, benchmarked against exact enumeration, and
3. a six-qubit campaign outcome circuit validated analytically, with ideal/noisy
   simulation, readout mitigation, and classical Monte Carlo.

## Architecture

```mermaid
flowchart LR
    TRAIN["Stage1_Train<br/>300 customers<br/>35 yes / 265 no"]
    TEST["Stage1_Test<br/>100 customers<br/>features only"]
    OPS["Stage2_Data<br/>cost, deposit value,<br/>capacity, segment"]

    subgraph CV["Train-only model selection boundary"]
        direction LR
        PRE["Preprocessing<br/>pdays indicator + elapsed value<br/>scaling + one-hot encoding<br/>PCA to 6 quantum features<br/>angle scaling to [0, pi]"]
        QK["Quantum kernel CV<br/>6 qubits, full entanglement<br/>feature-map reps = 1<br/>5-fold stratified CV"]
        CAL["Calibration and selection<br/>regularized Platt C=0.1<br/>PR-AUC + Precision@10 - Brier"]
        PRE --> QK --> CAL
    end

    INFER["Final Stage 1 inference<br/>fit on Stage1_Train<br/>score Stage1_Test once<br/>rank with customer_id tie-break"]
    S1OUT[("stage1_results.csv<br/>100 probabilities<br/>top 10 candidates")]

    JOIN["Candidate join<br/>top 10 + Stage2_Data<br/>v_i = p_i * deposit - cost"]
    QUBO["18-qubit bounded-slack QUBO<br/>10 decisions + 8 slack bits<br/>select 6, budget <= 25<br/>capacity <= 22"]
    VQE["Entangled quantum solver<br/>TwoLocal Ry-CZ, reps=2<br/>COBYLA + 10,000 shots"]
    EXACT["Exact benchmark<br/>all C(10,6) = 210 combinations"]
    S2OUT[("stage2_results.json<br/>6 selected customers<br/>value 17.3292<br/>optimality gap 0.0")]

    ENCODE["Six-qubit probability circuit<br/>Ry(2 asin(sqrt(p_i)))<br/>customer-to-qubit mapping"]
    SIM["Outcome validation<br/>Poisson-binomial exact<br/>statevector + ideal shots<br/>noisy shots + simplex mitigation<br/>100,000-trial Monte Carlo"]
    S3OUT[("stage3_results.json<br/>P(at least 3) = 0.092511")]

    TRAIN --> PRE
    TEST -. "untouched until final model" .-> INFER
    CAL --> INFER --> S1OUT
    S1OUT --> JOIN
    OPS --> JOIN
    JOIN --> QUBO --> VQE
    QUBO --> EXACT
    VQE --> S2OUT
    EXACT --> S2OUT
    S2OUT --> ENCODE --> SIM --> S3OUT

    classDef data fill:#e8f1ff,stroke:#3978c5,color:#111;
    classDef quantum fill:#f0e8ff,stroke:#8250b5,color:#111;
    classDef operation fill:#fff1dc,stroke:#b66a00,color:#111;
    classDef result fill:#e5f7ed,stroke:#278b57,color:#111;

    class TRAIN,TEST,PRE,CAL,INFER data;
    class QK,QUBO,VQE,ENCODE,SIM quantum;
    class OPS,JOIN,EXACT operation;
    class S1OUT,S2OUT,S3OUT result;
```

Key controls:

- `Stage1_Test` remains outside the train-only boundary until final inference.
- `customer_id` is the primary key across ranking, optimization, and qubit mapping.
- Stage 2 is verified against exact enumeration, and Stage 3 is verified against
  analytic and Monte Carlo probabilities.

## Reproduce

The tested interpreter is Python 3.12. Install the pinned environment and run:

```powershell
py -3.12 -m pip install -r requirements.txt
py -3.12 src\run_pipeline.py --workbook bank_campaign_participant_release.xlsx
```

All stochastic components use seed `42`. `environment.json` records the Python,
platform, package versions, and seed controls. The main artifacts are
`stage1_results.csv`, `stage2_results.json`, and `stage3_results.json`.

## Leakage controls and EDA

`src/eda.py` loads only `Stage1_Train` and `Stage2_Data`; it never loads
`Stage1_Test`. The 300 training rows contain 35 `yes` and 265 `no` outcomes
(11.67% positive), no missing cells, nine categorical and six numeric source
features. Of the training rows, 254 (84.67%) have `pdays=-1`.

Stage 2 costs and capacities both range from 1 to 4. In 100,000 seeded random
six-customer subsets, 99.852% satisfy cost <=25 and capacity <=22. Cost cannot
bind for any six customers because its global maximum is 24; capacity can bind,
but only at the upper end.

Stage 1 test data is loaded only after cross-validation chooses the final quantum
configuration and the final calibrator has been fitted on training data. It is
then scored once. Test labels are unavailable and no test feature summaries are
used.

## Stage 1: calibrated prediction

Within every training fold, preprocessing:

- replaces `pdays=-1` with `pdays_never=1` and `pdays_elapsed=0`;
- median-imputes and standardizes numeric features;
- mode-imputes and one-hot encodes categoricals with unknown-category handling;
- applies six-component PCA and compares mappings to `[0, pi/2]` and `[0, pi]`.

The quantum kernel prepares a Qiskit ZZ-style entangled feature state and uses
the fidelity `|<phi(x)|phi(z)>|^2` as an SVC kernel. Class weighting is applied
inside the SVC. Eight train-only configurations compare repetitions 1/2, linear/
full entanglement, and both angle ranges. The selected map uses one repetition,
full entanglement, and `[0, pi]`; its exact configuration name is
`quantum_d6_reps1_full_0_to_pi`.

Calibration compares five-fold `CalibratedClassifierCV(method="sigmoid")` with
regularized Platt scaling (`C=0.1`) trained on inner five-fold out-of-fold
decision scores. Both are nested inside the same five outer folds. The former
0%-positive highest bin is explained by one observation in `[0.2, 0.3)`;
regularized Platt scaling removes that isolated overconfident tail, placing all
300 OOF observations below 0.2. Complete bins, including empty bins and counts,
are exported in `stage1_metrics.json`.

| Model | ROC-AUC | PR-AUC | P@10 | R@10 | Brier | Log loss | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Quantum kernel + `regularized_platt_c0_1`** | **0.6093** | **0.1882** | **0.40** | **0.114** | **0.1021** | **0.3555** | **0.0027** |
| Logistic regression | 0.592 | 0.163 | 0.20 | 0.057 | 0.1031 | 0.3609 | 0.0064 |
| Random forest | 0.576 | 0.178 | 0.20 | 0.057 | 0.1023 | 0.3571 | 0.0178 |
| Histogram gradient boosting | 0.476 | 0.148 | 0.30 | 0.086 | 0.1033 | 0.3616 | 0.0094 |

| Quantum calibration | ROC-AUC | PR-AUC | P@10 | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| Five-fold sigmoid | 0.572 | 0.155 | 0.20 | 0.1025 | 0.0051 |
| **Regularized Platt, C=0.1** | **0.609** | **0.188** | **0.40** | **0.1021** | **0.0027** |

The selected model and calibrator maximize the predeclared composite score
`PR-AUC + Precision@10 - Brier` using training-only OOF predictions.
`Precision@10` receives explicit weight because the ten highest-ranked Stage 1
customers are the complete Stage 2 candidate pool: false positives in those ten
directly displace potentially profitable customers before optimization. The
final five-fold calibrated model ranks all 100 test customers by probability,
breaking ties by ascending `customer_id`.

## Stage 2: QUBO and optimization

For top-ten candidate `i`,

`v_i = predicted_probability_i * expected_deposit_value_i - contact_cost_i`.

The minimization QUBO is:

```text
-sum(v_i x_i)
+ A1 (sum(x_i) - 6)^2
+ A2 (sum(c_i x_i) + sum(2^j b_j) - 25)^2
+ A3 (sum(h_i x_i) + sum(2^j k_j) - 22)^2
```

For the final top ten, the minimum cost and capacity of any six are 10 and 8.
Therefore budget slack is bounded to `[0,15]` with weights `[1,2,4,8]`, and
capacity slack to `[0,14]` with bounded weights `[1,2,4,7]`. This uses four
slack qubits per inequality and 18 total qubits rather than 20.

All three penalties are `1 + sum(abs(v_i)) = 21.349110`. Since every nonzero residual is an integer and
therefore contributes at least one squared unit, each violation costs more than
the maximum possible objective improvement. QUBO coefficients are rescaled only
for variational angle conditioning; reported objectives remain in business units.

The SamplingVQE-style solver uses the entangled
`TwoLocal(ry, cz, linear, reps=2)` structure, COBYLA, 10,000 Aer shots, explicit
slack/decision decoding, and feasibility filtering. COBYLA reports successful
trust-region convergence and the decoded solution has zero benchmark gap. It
selected:

`C0168, C0091, C0322, C0170, C0005, C0364`

Totals are cost 11, capacity 11, and expected net value 17.329224. Exact
enumeration evaluates all `C(10,6)=210` combinations; all 210 are feasible and
the same selection is globally optimal, giving zero absolute and relative gap.

Hardware routing uses a seeded 20-qubit `GenericBackendV2`, a linear coupling
map, and basis `rz/sx/x/cx`. The 18-qubit Stage 2 circuit has original depth 23,
transpiled depth 82, 278 single-qubit gates, 34 CX gates, and zero inserted
SWAPs because its linear CZ pattern maps directly to the linear hardware.

## Stage 3: outcome circuit

Qubits `q0..q5` map to the selected IDs in the order above. Each receives

`Ry(theta_k)`, where `theta_k = 2 asin(sqrt(p_k))`.

Qiskit displays measured strings as `c5...c0`, so `q0` is the rightmost bit.
Hamming weight, used for the at-least-three event, is invariant to this display
ordering.

| Method | P(at least 3) | Absolute error | Relative error |
|---|---:|---:|---:|
| Exact Poisson-binomial DP | 0.092511 (9.25%) | 0 | 0 |
| Ideal statevector | 0.092511 | < 2.8e-17 | < 3.1e-16 |
| Noiseless Aer, 10,000 shots | 0.095300 | 0.002789 | 3.02% |
| Noisy Aer, unmitigated | 0.115700 | 0.023189 | 25.07% |
| Noisy Aer, simplex-mitigated | 0.094333 | 0.001823 | 1.97% |
| Classical Monte Carlo, 100,000 trials | 0.092680 | 0.000169 | 0.18% |

The noise model uses 0.5% single-qubit depolarization plus asymmetric 3%/4%
readout flips. After calibration-matrix inversion, Euclidean probability-simplex
projection guarantees all 64 probabilities are non-negative and sum to exactly
1. It reduces the absolute noisy error by 92.14%. On the same 20-qubit hardware
model, the Stage 3 circuit goes from depth 2 to depth 5 with 24 single-qubit
gates, no two-qubit gates, and no SWAPs.

### Error propagation

Stage 1 calibration uncertainty propagates directly into expected net values and
the six Bernoulli parameters. The 35 training positives dominate epistemic
uncertainty; the isolated sigmoid high bin demonstrates why extreme scores are
regularized. Stage 2 is conditionally exact for the supplied probabilities
(zero optimization gap), so it adds no observed optimization error. Stage 3
statevector error is numerical only; 10,000-shot sampling contributes about
0.0028 absolute error in this seeded run. Readout noise adds about 0.0232 before
mitigation, while simplex-constrained mitigation leaves about 0.0018. The
100,000-trial Monte Carlo cross-check is within 0.00017 of the analytic result.

## Business recommendation and uncertainty

Contact the six optimized customers: the exact optimization confirms no
opportunity-cost gap under the stated objective and constraints. However, their
modeled chance of at least three subscriptions is only about 9.3%. The small
training set and 35 positive examples are the dominant uncertainty sources;
finite-shot quantum uncertainty is secondary and readout mitigation materially
reduces simulated hardware bias. Predicted probabilities should be monitored
against realized outcomes and recalibrated with future campaign data before
changing budget or capacity commitments.
