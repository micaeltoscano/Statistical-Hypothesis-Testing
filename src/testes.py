"""Implementações dos testes estatísticos de hipóteses e rotinas de validação em lote."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import anderson, bartlett, chi2, levene, norm, normaltest, shapiro, t, ttest_1samp
from statsmodels.stats.weightstats import ztest

from .estatisticas import algoritmo_filliben, blom

DIRETORIO_TABELAS = Path(__file__).resolve().parent.parent / "Tabelas"


@lru_cache(maxsize=4)
def _carregar_tabela_csv(nome_arquivo: str) -> pd.DataFrame:
    caminho = DIRETORIO_TABELAS / nome_arquivo
    if not caminho.exists():
        raise FileNotFoundError(f"Tabela não encontrada em: {caminho}")
    return pd.read_csv(caminho)


def consultar_pvalor_cauda_tabela_z(z_positivo: float) -> float:
    """Consulta a área na cauda direita P(Z >= z) na tabela `valores_criticos_z.csv`."""
    df_z = _carregar_tabela_csv("valores_criticos_z.csv").set_index("z")
    z_clip = min(max(abs(float(z_positivo)), 0.0), float(df_z.index.max()) + 0.09)
    linha = round(np.floor(z_clip * 10.0) / 10.0, 1)
    coluna = f"{round(z_clip - linha, 2):.2f}"
    if linha not in df_z.index:
        linha = float(df_z.index.max())
    if coluna not in df_z.columns:
        coluna = "0.09"
    return float(df_z.loc[linha, coluna])


# =============================================================================
# 3.1 - Teste de Kolmogorov-Smirnov (uma amostra / aderência à Normal)
# =============================================================================


def teste_kolmogorov_smirnov(
    dados: Sequence[float],
    significancia: float = 0.05,
) -> tuple[pd.DataFrame, float, float, float, bool, bool]:
    """Implementa o teste de aderência de Kolmogorov-Smirnov para a distribuição Normal."""
    arr = np.asarray(dados, dtype=float)
    n = len(arr)
    if n < 2:
        raise ValueError("A amostra deve conter pelo menos 2 observações.")

    media_dados = float(np.mean(arr))
    desvio_padrao = float(np.std(arr, ddof=1))

    x_i, freq_absoluta = np.unique(arr, return_counts=True)
    freq_acumulada = np.cumsum(freq_absoluta)
    freq_observada = freq_acumulada / n
    freq_observada_anterior = np.concatenate(([0.0], freq_observada[:-1]))

    valores_normalizados = (x_i - media_dados) / desvio_padrao
    freq_esperada = norm.cdf(valores_normalizados)

    dif_superior = np.abs(freq_observada - freq_esperada)
    dif_inferior = np.abs(freq_esperada - freq_observada_anterior)

    d_calc = float(np.max(np.maximum(dif_superior, dif_inferior)))
    d_critico = float(stats.ksone.ppf(1.0 - significancia, n))

    _, p_valor_scipy = stats.kstest(arr, norm(loc=media_dados, scale=desvio_padrao).cdf)
    p_valor_scipy = float(p_valor_scipy)

    df_frequencias = pd.DataFrame(
        {
            "X_i": x_i,
            "Frequência Absoluta": freq_absoluta,
            "Frequência Acumulada": freq_acumulada,
            "F_obs(X_i)": freq_observada,
            "Z_i": valores_normalizados,
            "F_esp(X_i)": freq_esperada,
            "|F_esp - F_obs(X_i)|": dif_superior,
            "|F_esp - F_obs(X_{i-1})|": dif_inferior,
        }
    )

    rejeita_ks = bool(d_calc > d_critico)
    rejeita_scipy = bool(p_valor_scipy < significancia)
    return df_frequencias, d_calc, d_critico, p_valor_scipy, rejeita_ks, rejeita_scipy


def resultados_testes_ks(
    amostras: Sequence[Sequence[float]],
    significancia: float = 0.05,
    nomes: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Executa o teste KS implementado e o `scipy.stats.kstest` para uma coleção de amostras."""
    registros = []
    for idx, amostra in enumerate(amostras):
        _, d_calc, d_critico, p_scipy, rejeita_ks, rejeita_scipy = teste_kolmogorov_smirnov(
            amostra, significancia=significancia
        )
        nome = nomes[idx] if nomes is not None else f"Amostra_{idx + 1}"
        registros.append(
            {
                "Amostra": nome,
                "D_calculado": d_calc,
                "D_critico": d_critico,
                "p_valor_scipy": p_scipy,
                "KS Implementado": "Não Normal" if rejeita_ks else "Normal",
                "SciPy (kstest)": "Não Normal" if rejeita_scipy else "Normal",
            }
        )
    return pd.DataFrame(registros)


# =============================================================================
# 3.2 - Teste de Shapiro-Wilk
# =============================================================================


def w_critico(n: int, alfa: float = 0.05) -> float:
    """Obtém o valor crítico tabelado de Shapiro-Wilk para 3 <= n <= 30."""
    if not (3 <= n <= 30):
        raise ValueError("A tabela de W crítico suporta amostras com tamanho entre 3 e 30.")

    df = _carregar_tabela_csv("tabela_shapiro_wilk.csv")
    col_alfa = f"{float(alfa):g}"
    if col_alfa not in df.columns:
        raise ValueError(f"Nível de significância {alfa} não disponível na tabela: {list(df.columns)}")

    return float(df.loc[n - 3, col_alfa])


def shapiro_wilk_aproximado(
    dados: Sequence[float],
    quantis_teoricos: Sequence[float],
) -> tuple[float, pd.DataFrame]:
    """Calcula a estatística W de Shapiro-Wilk usando quantis teóricos normalizados."""
    dados_ordenados = np.sort(np.asarray(dados, dtype=float))
    quantis = np.asarray(quantis_teoricos, dtype=float)
    n = len(dados_ordenados)

    norma = np.linalg.norm(quantis)
    a = quantis / norma

    m = n // 2
    b = 0.0
    linhas = []

    for i in range(m):
        peso = float(np.abs(a[n - 1 - i]))
        dif = float(dados_ordenados[n - 1 - i] - dados_ordenados[i])
        termo = peso * dif
        b += termo
        linhas.append(
            {
                "i": i + 1,
                "Par (n-i, i+1)": f"({n - i}, {i + 1})",
                "a_i,n": peso,
                "x_(n-i+1)": float(dados_ordenados[n - 1 - i]),
                "x_(i)": float(dados_ordenados[i]),
                "a_i,n * (x_sup - x_inf)": termo,
            }
        )

    denominador = float(np.sum((dados_ordenados - np.mean(dados_ordenados)) ** 2))
    w_calc = float((b**2) / denominador) if denominador > 0 else np.nan
    return w_calc, pd.DataFrame(linhas)


def shapiro_wilk_tabela(dados: Sequence[float]) -> tuple[float, pd.DataFrame]:
    """Calcula a estatística W de Shapiro-Wilk usando os coeficientes tabelados a_{i,n} (n <= 30)."""
    dados_ordenados = np.sort(np.asarray(dados, dtype=float))
    n = len(dados_ordenados)
    if not (3 <= n <= 30):
        raise ValueError("A tabela de coeficientes a_{i,n} suporta amostras com tamanho 3 <= n <= 30.")

    df_coef = _carregar_tabela_csv("coeficientes_ai.csv")
    m = n // 2
    b = 0.0
    linhas = []

    for i in range(m):
        coef = float(df_coef.loc[i, str(n)])
        dif = float(dados_ordenados[n - 1 - i] - dados_ordenados[i])
        termo = coef * dif
        b += termo
        linhas.append(
            {
                "i": i + 1,
                "Par (n-i, i+1)": f"({n - i}, {i + 1})",
                "a_i,n": coef,
                "x_(n-i+1)": float(dados_ordenados[n - 1 - i]),
                "x_(i)": float(dados_ordenados[i]),
                "a_i,n * (x_sup - x_inf)": termo,
            }
        )

    denominador = float(np.sum((dados_ordenados - np.mean(dados_ordenados)) ** 2))
    w_calc = float((b**2) / denominador) if denominador > 0 else np.nan
    return w_calc, pd.DataFrame(linhas)


def resultados_dados_shapiro_wilk(
    dados: Sequence[float],
    alfa: float = 0.05,
) -> dict[str, Any]:
    """Avalia uma amostra pelo teste de Shapiro-Wilk (Filliben, Blom, Tabela e SciPy)."""
    dados_ordenados = np.sort(np.asarray(dados, dtype=float))
    n = len(dados_ordenados)

    quantis_filliben = algoritmo_filliben(n)
    quantis_blom = blom(n)

    w_filliben, df_filliben = shapiro_wilk_aproximado(dados_ordenados, quantis_filliben)
    w_blom, df_blom = shapiro_wilk_aproximado(dados_ordenados, quantis_blom)
    w_scipy, p_scipy = shapiro(dados_ordenados)
    w_scipy, p_scipy = float(w_scipy), float(p_scipy)

    if 3 <= n <= 30:
        w_tab, df_tab = shapiro_wilk_tabela(dados_ordenados)
        w_crit = w_critico(n, alfa)
        rejeita_proprio = bool(w_tab < w_crit)
    else:
        w_tab, df_tab = np.nan, pd.DataFrame()
        w_crit = np.nan
        rejeita_proprio = bool(p_scipy < alfa)

    rejeita_scipy = bool(p_scipy < alfa)

    resumo = {
        "W_Filliben": w_filliben,
        "W_Blom": w_blom,
        "W_Tabela": w_tab,
        "W_Crítico": w_crit,
        "Alpha": alfa,
        "W (SciPy)": w_scipy,
        "p-valor (SciPy)": p_scipy,
        "Rejeita H0 (W_Tabela < W_Crítico)": "Rejeita" if rejeita_proprio else "Não Rejeita",
        "Shapiro-Wilk Implementado": "Não Normal" if rejeita_proprio else "Normal",
        "Shapiro-Wilk (SciPy)": "Não Normal" if rejeita_scipy else "Normal",
    }

    return {
        "resumo": resumo,
        "quantis_filliben": quantis_filliben,
        "quantis_blom": quantis_blom,
        "tabela_filliben": df_filliben,
        "tabela_blom": df_blom,
        "tabela_coeficientes": df_tab,
    }


def analisar_lote_shapiro_wilk(
    amostras: Mapping[str, Sequence[float]],
    alfa: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Executa o teste de Shapiro-Wilk em lote e separa amostras rejeitadas e não rejeitadas."""
    registros = []
    quantis_blom_dict: dict[str, np.ndarray] = {}

    for nome, dados in amostras.items():
        saida = resultados_dados_shapiro_wilk(dados, alfa=alfa)
        linha = {"Amostra": nome, **saida["resumo"]}
        registros.append(linha)
        quantis_blom_dict[nome] = saida["quantis_blom"]

    df_resultados = pd.DataFrame(registros)
    rejeitadas = df_resultados[df_resultados["Shapiro-Wilk Implementado"] == "Não Normal"].copy()
    nao_rejeitadas = df_resultados[df_resultados["Shapiro-Wilk Implementado"] == "Normal"].copy()
    return df_resultados, rejeitadas, nao_rejeitadas, quantis_blom_dict


def testar_normalidade_bibliotecas(
    amostras: Mapping[str, Sequence[float]],
    alfa: float = 0.05,
) -> pd.DataFrame:
    """Compara Anderson-Darling, D'Agostino-Pearson e Shapiro-Wilk (SciPy) em um lote de amostras."""
    indice_ad = {0.15: 0, 0.10: 1, 0.05: 2, 0.025: 3, 0.01: 4}
    idx_crit_ad = indice_ad.get(round(alfa, 3), 2)

    import warnings

    registros = []
    for nome, dados in amostras.items():
        arr = np.asarray(dados, dtype=float)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            ad_res = anderson(arr, dist="norm")
            ad_status = "Normal" if ad_res.statistic < ad_res.critical_values[idx_crit_ad] else "Não Normal"

        if len(arr) >= 8:
            _, p_dago = normaltest(arr)
            dago_status = "Normal" if p_dago >= alfa else "Não Normal"
        else:
            dago_status = "N/A (n<8)"

        _, p_shap = shapiro(arr)
        shap_status = "Normal" if p_shap >= alfa else "Não Normal"

        registros.append(
            {
                "Amostra": nome,
                "Anderson-Darling": ad_status,
                "D'Agostino-Pearson": dago_status,
                "Shapiro-Wilk (SciPy)": shap_status,
            }
        )

    return pd.DataFrame(registros).set_index("Amostra")


# =============================================================================
# 3.3 - Teste de Shapiro-Francia
# =============================================================================


def shapiro_francia(dados: Sequence[float]) -> tuple[float, float]:
    """
    Calcula a estatística W' de Shapiro-Francia e o respectivo p-valor analítico
    pela aproximação log-normal de Royston (1993) para 5 <= n <= 5000.
    """
    dados_ordenados = np.sort(np.asarray(dados, dtype=float))
    n = len(dados_ordenados)
    if not (5 <= n <= 5000):
        raise ValueError("O teste de Shapiro-Francia requer tamanho amostral entre 5 e 5000.")

    media = float(np.mean(dados_ordenados))
    m = blom(n)
    a = m / np.linalg.norm(m)

    numerador = float(np.sum(a * dados_ordenados) ** 2)
    denominador = float(np.sum((dados_ordenados - media) ** 2))
    w_calc = numerador / denominador
    w_clip = min(max(w_calc, 1e-12), 1.0 - 1e-12)

    # Aproximação de Royston (1993), equivalente ao nortest::sf.test em R
    u = np.log(n)
    v = np.log(u)
    mu_y = -1.2725 + 1.0521 * (v - u)
    sigma_y = 1.0308 - 0.26758 * (v + 2.0 / u)
    z_sf = (np.log(1.0 - w_clip) - mu_y) / sigma_y
    p_valor_sf = float(1.0 - norm.cdf(z_sf))

    return float(w_calc), p_valor_sf


def resultados_sf(dados: Sequence[float], alfa: float = 0.05) -> tuple[dict[str, Any], np.ndarray]:
    """Avalia uma amostra pelo teste de Shapiro-Francia e confronta com `scipy.stats.shapiro`."""
    dados_ordenados = np.sort(np.asarray(dados, dtype=float))
    n = len(dados_ordenados)

    quantis_blom = blom(n)
    w_sf, p_sf = shapiro_francia(dados_ordenados)
    w_scipy, p_scipy = shapiro(dados_ordenados)

    rejeita_sf = bool(p_sf < alfa)
    rejeita_scipy = bool(p_scipy < alfa)

    resumo = {
        "W' (Shapiro-Francia)": w_sf,
        "p-valor (Royston S-F)": p_sf,
        "W (SciPy S-W)": float(w_scipy),
        "p-valor (SciPy S-W)": float(p_scipy),
        "Rejeita H0 (S-F)?": "Sim" if rejeita_sf else "Não",
        "Shapiro-Francia Implementado": "Não Normal" if rejeita_sf else "Normal",
        "Shapiro-Wilk (SciPy)": "Não Normal" if rejeita_scipy else "Normal",
    }
    return resumo, quantis_blom


def analisar_lote_shapiro_francia(
    amostras: Mapping[str, Sequence[float]],
    alfa: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Executa o teste de Shapiro-Francia em um dicionário de amostras."""
    registros = []
    quantis_blom_dict: dict[str, np.ndarray] = {}

    for nome, dados in amostras.items():
        resumo, q_blom = resultados_sf(dados, alfa=alfa)
        registros.append({"Amostra": nome, **resumo})
        quantis_blom_dict[nome] = q_blom

    df_resultados = pd.DataFrame(registros)
    rejeitadas = df_resultados[df_resultados["Shapiro-Francia Implementado"] == "Não Normal"].copy()
    nao_rejeitadas = df_resultados[df_resultados["Shapiro-Francia Implementado"] == "Normal"].copy()
    return df_resultados, rejeitadas, nao_rejeitadas, quantis_blom_dict


# =============================================================================
# 4.1 - Teste Qui-Quadrado de Bartlett (Homogeneidade de Variâncias)
# =============================================================================


def bartlett_teste(alfa: float, *amostras: Sequence[float]) -> tuple[float, float, float]:
    """Implementa o teste Qui-Quadrado de Bartlett para homocedasticidade entre k >= 2 grupos."""
    grupos = [np.asarray(a, dtype=float) for a in amostras]
    k = len(grupos)
    if k < 2:
        raise ValueError("São necessárias pelo menos 2 amostras para o teste de Bartlett.")

    n_i = np.array([len(g) for g in grupos], dtype=float)
    if np.any(n_i <= 1):
        raise ValueError("Cada grupo deve ter tamanho amostral maior que 1.")

    n_total = float(np.sum(n_i))
    s2_i = np.array([np.var(g, ddof=1) for g in grupos], dtype=float)

    gl_total = n_total - k
    s2_agrupada = float(np.sum((n_i - 1.0) * s2_i) / gl_total)

    q = gl_total * np.log(s2_agrupada) - float(np.sum((n_i - 1.0) * np.log(s2_i)))
    c = 1.0 + (1.0 / (3.0 * (k - 1.0))) * (float(np.sum(1.0 / (n_i - 1.0))) - (1.0 / gl_total))

    b_calc = float(q / c)
    graus_liberdade = k - 1
    p_valor = float(1.0 - chi2.cdf(b_calc, df=graus_liberdade))
    chi2_crit = float(chi2.ppf(1.0 - alfa, df=graus_liberdade))

    return b_calc, p_valor, chi2_crit


def resultados_bartlett(alfa: float, *dados: Sequence[float]) -> dict[str, Any]:
    """Compara o teste de Bartlett implementado com `scipy.stats.bartlett`."""
    grupos = [np.asarray(d, dtype=float) for d in dados]
    b_calc, p_valor, chi2_crit = bartlett_teste(alfa, *grupos)
    stat_scipy, p_scipy = bartlett(*grupos)

    rejeita_proprio = bool(p_valor < alfa)
    rejeita_scipy = bool(p_scipy < alfa)

    return {
        "B_calc": b_calc,
        "p_valor": p_valor,
        "chi2_crit": chi2_crit,
        "B_calc (SciPy)": float(stat_scipy),
        "p_valor (SciPy)": float(p_scipy),
        "Bartlett Implementado": "Não Homogênea" if rejeita_proprio else "Homogênea",
        "Bartlett (SciPy)": "Não Homogênea" if rejeita_scipy else "Homogênea",
    }


def analisar_lote_bartlett(
    amostras_dict: Mapping[str, Sequence[Sequence[float]]],
    alfa: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Executa o teste de Bartlett implementado e o teste de Levene em múltiplos cenários."""
    registros = []
    for nome, grupos in amostras_dict.items():
        grupos_float = [np.asarray(g, dtype=float) for g in grupos]
        res = resultados_bartlett(alfa, *grupos_float)
        _, p_levene = levene(*grupos_float, center="mean")
        registros.append(
            {
                "Amostra": nome,
                **res,
                "Levene (SciPy)": "Não Homogênea" if p_levene < alfa else "Homogênea",
            }
        )

    df_res = pd.DataFrame(registros)
    nao_homogeneas = df_res[df_res["Bartlett Implementado"] == "Não Homogênea"].copy()
    homogeneas = df_res[df_res["Bartlett Implementado"] == "Homogênea"].copy()
    return df_res, nao_homogeneas, homogeneas


# =============================================================================
# 5.1 - Teste Z para uma amostra
# =============================================================================


def teste_z_amostra(
    amostra: Sequence[float],
    mu_0: float,
    tipo_teste: str = "bilateral",
    alfa: float = 0.05,
    sigma: float | None = None,
) -> dict[str, Any]:
    """
    Executa o teste Z para média de uma amostra.
    Se `sigma` populacional não for informado, estima pelo desvio-padrão amostral (ddof=1),
    alinhando-se à convenção de `statsmodels.stats.weightstats.ztest`.
    """
    arr = np.asarray(amostra, dtype=float)
    n = len(arr)
    x_barra = float(np.mean(arr))
    desvio = float(sigma) if sigma is not None else float(np.std(arr, ddof=1))
    erro_padrao = float(desvio / np.sqrt(n))
    z_calc = float((x_barra - mu_0) / erro_padrao)

    if tipo_teste == "bilateral":
        p_valor = float(2.0 * (1.0 - norm.cdf(abs(z_calc))))
        z_crit = float(norm.ppf(1.0 - alfa / 2.0))
        rejeita = bool(abs(z_calc) > z_crit)
    elif tipo_teste == "direita":
        p_valor = float(1.0 - norm.cdf(z_calc))
        z_crit = float(norm.ppf(1.0 - alfa))
        rejeita = bool(z_calc > z_crit)
    elif tipo_teste == "esquerda":
        p_valor = float(norm.cdf(z_calc))
        z_crit = float(norm.ppf(alfa))
        rejeita = bool(z_calc < z_crit)
    else:
        raise ValueError("`tipo_teste` deve ser 'bilateral', 'direita' ou 'esquerda'.")

    return {
        "media_amostral": x_barra,
        "mu_0": float(mu_0),
        "n": n,
        "sigma": desvio,
        "erro_padrao": erro_padrao,
        "z_calc": z_calc,
        "z_crit": z_crit,
        "p_valor": p_valor,
        "p_cauda_tabela_z": consultar_pvalor_cauda_tabela_z(abs(z_calc)),
        "tipo_teste": tipo_teste,
        "alfa": alfa,
        "rejeita_h0": rejeita,
    }


def comparar_lote_teste_z(
    amostras: Mapping[str, Sequence[float]],
    mu_0: float = 0.0,
    tipo_teste: str = "bilateral",
    alfa: float = 0.05,
) -> pd.DataFrame:
    """Compara o teste Z implementado com `statsmodels.stats.weightstats.ztest` em lote."""
    alt_map = {"bilateral": "two-sided", "direita": "larger", "esquerda": "smaller"}
    registros = []

    for nome, amostra in amostras.items():
        res = teste_z_amostra(amostra, mu_0=mu_0, tipo_teste=tipo_teste, alfa=alfa)
        stat_lib, p_lib = ztest(amostra, value=mu_0, alternative=alt_map[tipo_teste])
        registros.append(
            {
                "Amostra": nome,
                "x̄ (média)": res["media_amostral"],
                "n": res["n"],
                "s": res["sigma"],
                "Erro Padrão": res["erro_padrao"],
                "z_calc": res["z_calc"],
                "z_calc (statsmodels)": float(stat_lib),
                "p_valor": res["p_valor"],
                "p_valor (statsmodels)": float(p_lib),
                "Rejeita_H0": res["rejeita_h0"],
                "Rejeita_H0 (statsmodels)": bool(p_lib < alfa),
            }
        )

    return pd.DataFrame(registros)


# =============================================================================
# 5.2 - Teste t de Student para uma amostra
# =============================================================================


def teste_t_amostra(
    amostra: Sequence[float],
    mu_0: float,
    tipo_teste: str = "bilateral",
    alfa: float = 0.05,
) -> dict[str, Any]:
    """Executa o teste t de Student para a média de uma amostra com variância desconhecida."""
    arr = np.asarray(amostra, dtype=float)
    n = len(arr)
    gl = n - 1
    x_barra = float(np.mean(arr))
    desvio = float(np.std(arr, ddof=1))
    erro_padrao = float(desvio / np.sqrt(n))
    t_calc = float((x_barra - mu_0) / erro_padrao)

    if tipo_teste == "bilateral":
        t_crit = float(t.ppf(1.0 - alfa / 2.0, df=gl))
        p_valor = float(2.0 * (1.0 - t.cdf(abs(t_calc), df=gl)))
        rejeita = bool(abs(t_calc) > t_crit)
    elif tipo_teste == "direita":
        t_crit = float(t.ppf(1.0 - alfa, df=gl))
        p_valor = float(1.0 - t.cdf(t_calc, df=gl))
        rejeita = bool(t_calc > t_crit)
    elif tipo_teste == "esquerda":
        t_crit = float(t.ppf(alfa, df=gl))
        p_valor = float(t.cdf(t_calc, df=gl))
        rejeita = bool(t_calc < t_crit)
    else:
        raise ValueError("`tipo_teste` deve ser 'bilateral', 'direita' ou 'esquerda'.")

    return {
        "media_amostral": x_barra,
        "mu_0": float(mu_0),
        "n": n,
        "gl": gl,
        "s": desvio,
        "erro_padrao": erro_padrao,
        "t_calc": t_calc,
        "t_crit": t_crit,
        "p_valor": p_valor,
        "tipo_teste": tipo_teste,
        "alfa": alfa,
        "rejeita_h0": rejeita,
    }


def comparar_lote_teste_t(
    amostras: Mapping[str, Sequence[float]],
    mu_0: float = 0.0,
    tipo_teste: str = "bilateral",
    alfa: float = 0.05,
) -> pd.DataFrame:
    """Compara o teste t de uma amostra implementado com `scipy.stats.ttest_1samp`."""
    alt_map = {"bilateral": "two-sided", "direita": "greater", "esquerda": "less"}
    registros = []

    for nome, amostra in amostras.items():
        res = teste_t_amostra(amostra, mu_0=mu_0, tipo_teste=tipo_teste, alfa=alfa)
        t_lib, p_lib = ttest_1samp(amostra, popmean=mu_0, alternative=alt_map[tipo_teste])
        registros.append(
            {
                "Amostra": nome,
                "x̄ (média)": res["media_amostral"],
                "n": res["n"],
                "s": res["s"],
                "Erro Padrão": res["erro_padrao"],
                "t_calc": res["t_calc"],
                "t_calc (SciPy)": float(t_lib),
                "p_valor": res["p_valor"],
                "p_valor (SciPy)": float(p_lib),
                "Rejeita_H0": res["rejeita_h0"],
                "Rejeita_H0 (SciPy)": bool(p_lib < alfa),
            }
        )

    return pd.DataFrame(registros)


# =============================================================================
# 5.3 - Teste t para comparação de duas médias independentes
# =============================================================================


def teste_t_comparacao(
    amostra1: Sequence[float],
    amostra2: Sequence[float],
    nivel_significancia: float = 0.05,
    variancias_iguais: bool | None = False,
) -> dict[str, Any]:
    """
    Teste t bilateral para duas amostras independentes.
    - `variancias_iguais=False`: Caso 1 (Welch-Satterthwaite, variâncias heterogêneas).
    - `variancias_iguais=True`: Caso 2 (variância combinada S_p, variâncias homogêneas).
    - `variancias_iguais=None`: Decide automaticamente pelo teste de Bartlett ao nível `nivel_significancia`.
    """
    a1 = np.asarray(amostra1, dtype=float)
    a2 = np.asarray(amostra2, dtype=float)
    n1, n2 = len(a1), len(a2)
    media1, media2 = float(np.mean(a1)), float(np.mean(a2))
    var1, var2 = float(np.var(a1, ddof=1)), float(np.var(a2, ddof=1))

    if variancias_iguais is None:
        _, p_bartlett, _ = bartlett_teste(nivel_significancia, a1, a2)
        usar_var_iguais = bool(p_bartlett >= nivel_significancia)
    else:
        usar_var_iguais = bool(variancias_iguais)

    if not usar_var_iguais:
        # Caso 1: Welch-Satterthwaite
        t_calc = (media1 - media2) / np.sqrt(var1 / n1 + var2 / n2)
        numerador_gl = (var1 / n1 + var2 / n2) ** 2
        denominador_gl = ((var1 / n1) ** 2) / (n1 - 1) + ((var2 / n2) ** 2) / (n2 - 1)
        graus_liberdade = float(numerador_gl / denominador_gl)
        metodo = "Welch (variâncias diferentes)"
    else:
        # Caso 2: Student com variância combinada (pooled)
        sp = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
        t_calc = (media1 - media2) / (sp * np.sqrt(1.0 / n1 + 1.0 / n2))
        graus_liberdade = float(n1 + n2 - 2)
        metodo = "Student agrupado (variâncias iguais)"

    t_calc = float(t_calc)
    t_critico = float(t.ppf(1.0 - nivel_significancia / 2.0, graus_liberdade))
    p_valor = float(2.0 * (1.0 - t.cdf(abs(t_calc), df=graus_liberdade)))
    rejeita = bool(abs(t_calc) > t_critico)

    return {
        "t_calc": t_calc,
        "graus_liberdade": graus_liberdade,
        "t_critico": t_critico,
        "p_valor": p_valor,
        "rejeita_h0": rejeita,
        "variancias_iguais": usar_var_iguais,
        "metodo": metodo,
    }
