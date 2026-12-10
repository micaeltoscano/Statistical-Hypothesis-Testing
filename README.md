# Statistical Hypothesis Testing — From-Scratch Implementation & Validation

## Overview
Developed for the **Statistical Inference** course at the Federal University of Paraíba (UFPB), this project implements classical parametric and goodness-of-fit hypothesis tests from first principles in Python. Beyond computing test statistics and critical values from analytical formulas and reference tables, the study evaluates Type I error rates ($\alpha$), statistical power ($1 - \beta$), and sample-size sensitivity via Monte Carlo simulations benchmarked against `SciPy` and `Statsmodels`.

## Authors
- Micael Oliveira de Lima Toscano  
- Sérgio Cauã dos Santos  

## Implemented Statistical Tests

### 1. Normality (Goodness-of-Fit) Tests
- **Kolmogorov–Smirnov (K-S):** Empirical vs. theoretical normal CDF maximum vertical distance ($D_{\text{calc}}$ vs. $D_{\text{crit}}$).
- **Shapiro–Wilk (S-W):** Order-statistic variance ratio ($W$) implemented both with exact tabulated coefficients ($a_{i,n}$ and $W_{\text{crit}}$ for $3 \le n \le 30$) and normal quantile approximations (**Blom** and **Filliben**).
- **Shapiro–Francia (S-F):** Extension for larger samples ($5 \le n \le 5000$) using Blom expected normal scores and **Royston's (1993)** analytical log-normal $p$-value transformation.

### 2. Homogeneity of Variances (Homoscedasticity)
- **Bartlett's $\chi^2$ Test:** Pooled variance log-likelihood ratio with small-sample correction factor $c$, benchmarked against `scipy.stats.bartlett` and **Levene's test** across normal and heavy-tailed/skewed distributions.

### 3. Parametric Tests for Population Means
- **One-Sample $Z$-Test:** Bilateral and one-sided (right/left) hypothesis tests with analytical critical regions and standard normal table lookup (`valores_criticos_z.csv`).
- **One-Sample Student's $t$-Test:** Inference under unknown population variance ($\nu = n - 1$).
- **Two-Sample Independent $t$-Test:** Supports both **Welch–Satterthwaite** ($\sigma_1^2 \neq \sigma_2^2$) and **Pooled Student's $t$** ($\sigma_1^2 = \sigma_2^2$), including automatic variance-equality pre-testing via Bartlett's test.

## Repository Structure
```text
Statistical-Hypothesis-Testing/
├── Testes de Hipoteses.ipynb   # Main narrative notebook: theory, examples, and Monte Carlo validation
├── src/
│   ├── __init__.py             # Public package exports
│   ├── estatisticas.py         # Sample descriptive statistics, Blom/Filliben quantiles, shape heuristics
│   ├── testes.py               # Core hypothesis test implementations and batch validation routines
│   └── graficos.py             # Diagnostic visualizations (Q-Q plots, critical regions, power curves)
├── Tabelas/
│   ├── coeficientes_ai.csv     # Shapiro-Wilk a_{i,n} coefficients (n = 2..30)
│   ├── tabela_shapiro_wilk.csv # Shapiro-Wilk critical values W_crit
│   └── valores_criticos_z.csv  # Standard Normal tail probabilities
└── requirements.txt            # Python dependencies
```

## Running Locally
```bash
pip install -r requirements.txt
jupyter notebook "Testes de Hipoteses.ipynb"
```

## License
Academic and educational use.
