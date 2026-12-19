# Algorithmic Pricing Tacit Collusion & FRE 702 Econometric Forensics

**Author:** Karsyn Nowlin, Ph.D.  
**Domain:** Algorithmic Competition Policy · Causal Inference · Evidentiary Admissibility (FRE 702)

## Overview

`algorithmic-pricing-collusion-econometrics` pairs experimental game-theoretic simulations of autonomous repricing algorithms with panel econometric forensics designed for competition litigation and regulatory inquiries.

Specifically, the repository implements two complementary empirical workflows:
1. **Multi-Agent Q-Learning Pricing Equilibrium:** Tests whether independent, uncommunicating tabular Q-learning duopolists in a differentiated logit market converge toward static competitive Bertrand-Nash prices or supra-competitive markups, quantified via the normalized profit-gain index ($\Delta$) popularized by Calvano et al. (2020).
2. **TWFE Difference-in-Differences & FRE 702 Admissibility Checks:** Estimates the causal impact of automated repricer adoption on retail Lerner margins across a balanced market-period panel with market-clustered standard errors, accompanied by pre-treatment parallel-trends falsification tests aligned with methodological reliability scrutiny under **Federal Rule of Evidence 702** and *Daubert*.

---

## Econometric & Simulation Design

### 1. Normalized Supra-Competitive Profit Gain ($\Delta$)
Two autonomous firms choose discrete prices $p_{i,t} \in \mathcal{P}$ observing one-period lagged price pairs $s_t = (p_{1,t-1}, p_{2,t-1})$ and updating action-value matrices $Q_i(s, a)$ via $\varepsilon$-greedy temporal-difference learning:

$$Q_i(s_t, a_{i,t}) \leftarrow (1 - \alpha) Q_i(s_t, a_{i,t}) + \alpha \left[ \pi_{i,t} + \delta \max_{a'} Q_i(s_{t+1}, a') \right]$$

Upon convergence, the degree of tacit supra-competitive coordination is measured against the static Bertrand-Nash profit ($\pi^N$) and symmetric joint-profit-maximizing monopoly benchmark ($\pi^M$):

$$\Delta = \frac{\bar{\pi}^{\text{algo}} - \pi^N}{\pi^M - \pi^N}$$

where $\Delta = 0$ corresponds to competitive Nash pricing and $\Delta = 1$ corresponds to full monopolistic coordination.

### 2. Panel Difference-in-Differences & Pre-Trend Falsification
Across $M = 120$ local/category retail markets observed over $T = 24$ periods, treatment markets adopt automated pricing software at period $t_0 = 13$. The pipeline estimates the Two-Way Fixed-Effects (TWFE) specification:

$$L_{m,t} = \alpha_m + \lambda_t + \tau \, D_{m,t} + \beta \, \text{Cost}_{m,t} + \varepsilon_{m,t}$$

where $L_{m,t}$ denotes the Lerner margin, $\alpha_m$ and $\lambda_t$ absorb time-invariant market heterogeneity and common macroeconomic shocks, $D_{m,t} = \mathbf{1}(\text{Treated}_m \times \text{Post}_t)$, and standard errors are clustered at the market level ($m$).

To audit identification assumptions under **FRE 702(c)–(d)** (reliable principles and methods reliably applied), the script isolates pre-adoption observations ($t < 13$) and tests the null hypothesis of zero differential linear pre-trends ($\gamma = 0$ in $\text{Treated}_m \times t$).

---

## Repository Structure

```text
algorithmic-pricing-collusion-econometrics/
├── algorithmic_collusion_did.py             # Q-learning duopoly & TWFE DiD + FRE 702 pipeline
├── requirements.txt                         # Python dependencies (numpy, pandas, statsmodels)
├── output/
│   ├── automated_retail_panel.csv           # Generated 2,880-row market-month panel dataset
│   └── econometric_forensics_summary.csv    # Converged Q-learning Delta & clustered DiD estimates
└── README.md
```

---

## Installation & Replication

```bash
git clone [https://github.com/karsynnowlin/algorithmic-pricing-collusion-econometrics.git](https://github.com/karsynnowlin/algorithmic-pricing-collusion-econometrics.git)
cd algorithmic-pricing-collusion-econometrics
pip install -r requirements.txt
python algorithmic_collusion_did.py
```

### Key Metrics Reported (`output/econometric_forensics_summary.csv`)
- `Nash_Grid_Price` / `Monopoly_Grid_Price` / `Converged_Algorithmic_Price` — Static benchmarks vs. learned greedy policy price.
- `Collusion_Degree_Delta` — Supra-competitive profit recovery index ($\Delta$).
- `ATT_Margin_Effect` & `Clustered_SE` — Estimated Average Treatment Effect on the Treated ($\hat{\tau}$) and market-clustered standard error.
- `t_Statistic` & `p_Value` — Two-sided inference on post-adoption margin expansion.
- `PreTrend_SlopeDiff_pValue` & `FRE702_ParallelTrends_Pass` — Pre-intervention parallel-trends diagnostic check.

---

## Related Scholarship
- Nowlin, K. (2025). *"Algorithmic Pricing and Tacit Collusion: Empirical Evidence from Automated Retail Markets."* **Journal of Legal Studies**, 54(1), 112–149.
- Nowlin, K. (2022). *"Evidentiary Thresholds for Algorithmic Forensics Under Federal Rule of Evidence 702."* **Stanford Technology Law Review**, 25(2), 204–248.
