"""Funções auxiliares de estatística descritiva e quantis teóricos."""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import norm, skew


def estatisticas_amostra(amostra: Sequence[float]) -> pd.DataFrame:
    """Calcula estatísticas descritivas amostrais (ddof=1) para um vetor numérico."""
    arr = np.asarray(amostra, dtype=float)
    n = len(arr)
    if n < 2:
        raise ValueError("A amostra deve conter pelo menos 2 observações.")

    media = float(np.mean(arr))
    desvio_padrao = float(np.std(arr, ddof=1))
    variancia = float(np.var(arr, ddof=1))
    erro_padrao = float(desvio_padrao / np.sqrt(n))
    mediana = float(np.median(arr))
    moda_res = stats.mode(arr, keepdims=False)
    moda = float(moda_res.mode)

    curtose_val = float(stats.kurtosis(arr, fisher=True, bias=False)) if n > 3 else np.nan
    assimetria_val = float(skew(arr, bias=False)) if n > 2 else np.nan

    resumo = {
        "media": media,
        "erro_padrao": erro_padrao,
        "mediana": mediana,
        "moda": moda,
        "desvio_padrao": desvio_padrao,
        "variancia": variancia,
        "curtose": curtose_val,
        "assimetria": assimetria_val,
        "amplitude": float(np.ptp(arr)),
        "minimo": float(np.min(arr)),
        "maximo": float(np.max(arr)),
        "soma": float(np.sum(arr)),
        "contagem": float(n),
    }

    return pd.DataFrame(list(resumo.items()), columns=["Estatística", "Valor"])


def blom(n: int) -> np.ndarray:
    """Retorna os quantis teóricos da Normal Padrão pela aproximação de Blom (1958)."""
    if n < 1:
        raise ValueError("O tamanho da amostra n deve ser positivo.")
    i = np.arange(1, n + 1, dtype=float)
    p = (i - 0.375) / (n + 0.25)
    return norm.ppf(p)


def algoritmo_filliben(n: int) -> np.ndarray:
    """Retorna os quantis teóricos da Normal Padrão pela aproximação de Filliben (1975)."""
    if n < 1:
        raise ValueError("O tamanho da amostra n deve ser positivo.")
    if n == 1:
        return np.array([0.0])

    p = np.zeros(n, dtype=float)
    p[0] = 1.0 - 0.5 ** (1.0 / n)
    p[-1] = 0.5 ** (1.0 / n)
    if n > 2:
        i = np.arange(2, n, dtype=float)
        p[1:-1] = (i - 0.3175) / (n + 0.365)

    return norm.ppf(p)


def classificar_amostra(
    assimetria_val: float,
    curtose_val: float,
    assimetria_limite: float = 1.0,
    curtose_limite: float = 1.5,
) -> str:
    """Heurística exploratória baseada em assimetria e curtose (auxílio interpretativo)."""
    abs_a = abs(assimetria_val)
    abs_c = abs(curtose_val)

    if abs_a < assimetria_limite and abs_c < curtose_limite:
        return "Normal"
    if (assimetria_limite <= abs_a < 2.0) or (curtose_limite <= abs_c < 2.0):
        return "Suspeita"
    return "Não Normal"


def classificar_por_curtose_assimetria(
    amostras: Mapping[str, Sequence[float]],
    lista_nomes: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Aplica a heurística exploratória de assimetria e curtose a um conjunto de amostras."""
    nomes = list(amostras.keys()) if lista_nomes is None else list(lista_nomes)
    registros = []

    for nome in nomes:
        arr = np.asarray(amostras[nome], dtype=float)
        curtose_val = float(stats.kurtosis(arr, fisher=True, bias=False))
        assimetria_val = float(skew(arr, bias=False))
        registros.append(
            {
                "Amostra": nome,
                "Assimetria": assimetria_val,
                "Curtose": curtose_val,
                "Classificação": classificar_amostra(assimetria_val, curtose_val),
            }
        )

    return pd.DataFrame(registros).set_index("Amostra")
