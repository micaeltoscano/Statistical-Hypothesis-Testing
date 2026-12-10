"""Funções de visualização para os testes estatísticos de hipóteses."""

from __future__ import annotations

from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2, norm, t


def plot_histograma(
    amostra: Sequence[float],
    bins: int = 10,
    titulo: str = "Histograma",
    xlabel: str = "Valores",
    ylabel: str = "Frequência",
) -> None:
    """Exibe o histograma de uma única amostra."""
    plt.figure(figsize=(7, 4))
    plt.hist(amostra, bins=bins, color="salmon", edgecolor="black", alpha=0.75)
    plt.title(titulo)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()


def plot_grade_histogramas(
    amostras: Sequence[Sequence[float]],
    titulos: Sequence[str] | None = None,
    bins: int = 10,
    colunas: int = 3,
    titulo_geral: str | None = None,
) -> None:
    """Exibe uma grade compacta de histogramas para evitar dezenas de figuras empilhadas."""
    qtd = len(amostras)
    linhas = int(np.ceil(qtd / colunas))
    fig, axes = plt.subplots(linhas, colunas, figsize=(4.5 * colunas, 3.2 * linhas))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, dados in enumerate(amostras):
        ax = axes_flat[idx]
        ax.hist(dados, bins=bins, color="salmon", edgecolor="black", alpha=0.75)
        rotulo = titulos[idx] if titulos is not None else f"Amostra {idx + 1}"
        ax.set_title(rotulo, fontsize=10)
        ax.set_xlabel("Valor", fontsize=9)
        ax.set_ylabel("Frequência", fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    for idx in range(qtd, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    if titulo_geral:
        fig.suptitle(titulo_geral, fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.show()


def plotar_diagnostico_normalidade(
    dados: Sequence[float],
    quantis_teoricos: Sequence[float],
    w_calculado: float,
    nome_teste: str = "Shapiro-Wilk",
    subtitulo: str | None = None,
) -> None:
    """Plota Boxplot, Q-Q Plot e Histograma com KDE em uma linha de 3 painéis."""
    dados_ordenados = np.sort(np.asarray(dados, dtype=float))
    quantis = np.asarray(quantis_teoricos, dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4))

    # Painel 1: Boxplot
    sns.boxplot(y=dados_ordenados, ax=axes[0], color="skyblue")
    axes[0].set_title("Boxplot da Amostra")
    axes[0].set_ylabel("Valores")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    # Painel 2: Q-Q Plot
    axes[1].scatter(
        quantis,
        dados_ordenados,
        alpha=0.75,
        color="royalblue",
        edgecolor="black",
        linewidth=0.4,
        label=f"Dados (W = {w_calculado:.4f})",
    )
    coef = np.polyfit(quantis, dados_ordenados, 1)
    reta = np.poly1d(coef)
    x_range = np.linspace(float(np.min(quantis)), float(np.max(quantis)), 100)
    axes[1].plot(x_range, reta(x_range), color="crimson", linestyle="--", label="Ajuste linear")
    axes[1].set_xlabel("Quantis Teóricos")
    axes[1].set_ylabel("Dados Ordenados")
    axes[1].set_title(f"Q-Q Plot ({nome_teste})")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    # Painel 3: Histograma + KDE no eixo explícito axes[2]
    sns.histplot(dados_ordenados, kde=True, stat="density", alpha=0.6, color="steelblue", ax=axes[2])
    media_val = float(np.mean(dados_ordenados))
    axes[2].axvline(media_val, color="crimson", linestyle="--", label=f"Média: {media_val:.2f}")
    axes[2].set_title("Histograma e Densidade")
    axes[2].set_xlabel("Valores")
    axes[2].set_ylabel("Densidade")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)

    if subtitulo:
        fig.suptitle(subtitulo, fontsize=12, fontweight="bold", y=1.03)

    plt.tight_layout()
    plt.show()


def plotar_poder_rejeicao_por_alfa(
    df_poder: pd.DataFrame,
    titulo: str = "Poder de Rejeição do Teste de Shapiro-Wilk para Distribuições Não Normais",
) -> None:
    """Exibe gráfico comparativo da porcentagem de rejeição por distribuição e nível de significância."""
    plt.figure(figsize=(9, 4.8))
    ax = sns.barplot(
        data=df_poder,
        x="Distribuição",
        y="Taxa de Rejeição (%)",
        hue="Alpha",
        palette="Set2",
        edgecolor="black",
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", fontsize=9, padding=2)

    plt.title(titulo)
    plt.ylabel("Porcentagem de Rejeição (%)")
    plt.xlabel("Distribuição Geradora")
    plt.ylim(0, 112)
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.legend(title="Nível α")
    plt.tight_layout()
    plt.show()


def plotar_rejeicoes_amostras_normais(
    alfas: Sequence[float],
    rejeicoes: Sequence[int],
    total_amostras: int,
) -> None:
    """Plota a taxa empírica de Erro Tipo I (rejeição de amostras normais) frente ao nível α."""
    plt.figure(figsize=(7, 4.5))
    rotulos = [f"α = {a:.2f}" for a in alfas]
    bars = plt.bar(rotulos, rejeicoes, color="skyblue", edgecolor="black", width=0.5)

    for bar, alfa in zip(bars, alfas):
        yval = bar.get_height()
        pct = (yval / total_amostras) * 100.0
        esperado = alfa * total_amostras
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            yval + max(rejeicoes) * 0.02 + 1,
            f"{int(yval)} ({pct:.1f}%)\nesperado ≈ {int(esperado)}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.title(f"Rejeições em {total_amostras} Amostras Normais (Taxa Empírica de Erro Tipo I)")
    plt.xlabel("Nível de Significância")
    plt.ylabel("Quantidade de Amostras Rejeitadas")
    plt.ylim(0, max(rejeicoes) * 1.25 + 10)
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.show()


def plotar_graficos_bartlett(
    b_calc: float,
    *grupos: Sequence[float],
    alfa: float = 0.05,
    nomes: Sequence[str] | None = None,
) -> None:
    """Plota Boxplot, curvas de densidade e região crítica Qui-Quadrado para o teste de Bartlett."""
    k = len(grupos)
    graus_liberdade = k - 1
    chi2_crit = float(chi2.ppf(1.0 - alfa, df=graus_liberdade))
    p_valor = float(1.0 - chi2.cdf(b_calc, df=graus_liberdade))

    if nomes is None:
        nomes = [f"Grupo {i + 1}" for i in range(k)]

    df = pd.DataFrame(
        {
            "Valores": np.concatenate([np.asarray(g, dtype=float) for g in grupos]),
            "Grupo": np.concatenate([[nomes[i]] * len(grupos[i]) for i in range(k)]),
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    sns.boxplot(x="Grupo", y="Valores", hue="Grupo", data=df, ax=axes[0], palette="Set2", legend=False)
    axes[0].set_title("Boxplot - Variabilidade dos Grupos")
    axes[0].tick_params(axis="x", rotation=30)

    sns.kdeplot(data=df, x="Valores", hue="Grupo", fill=True, ax=axes[1], palette="Set2")
    axes[1].set_title("Densidade - Distribuição dos Grupos")

    limite_x = max(15.0, b_calc * 1.4, chi2_crit * 1.6)
    x = np.linspace(0.001, limite_x, 600)
    y = chi2.pdf(x, df=graus_liberdade)
    axes[2].plot(x, y, "b-", linewidth=2, label=f"Qui-Quadrado (gl={graus_liberdade})")

    axes[2].fill_between(
        x, 0, y, where=(x <= chi2_crit), color="lightgreen", alpha=0.4, label="Não Rejeição H₀"
    )
    axes[2].fill_between(
        x, 0, y, where=(x >= chi2_crit), color="salmon", alpha=0.35, label=f"Região Crítica (α={alfa})"
    )
    axes[2].axvline(b_calc, color="navy", linestyle="--", linewidth=2, label=f"B_calc = {b_calc:.3f} (p={p_valor:.4f})")
    axes[2].axvline(chi2_crit, color="darkgreen", linestyle=":", linewidth=2, label=f"χ²_crit = {chi2_crit:.3f}")

    axes[2].set_title("Teste de Bartlett - Distribuição Qui-Quadrado")
    axes[2].set_xlabel("Estatística B")
    axes[2].set_ylabel("Densidade")
    axes[2].legend(loc="upper right", fontsize=8)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def plotar_regiao_critica(
    estatistica_calc: float,
    valor_critico: float,
    tipo_teste: str = "bilateral",
    distribuicao: str = "z",
    gl: float | None = None,
    titulo: str | None = None,
) -> None:
    """Plota a curva de densidade (Normal Padrão ou t de Student) e destaca a região crítica."""
    alcance = max(4.2, abs(estatistica_calc) * 1.25, abs(valor_critico) * 1.35)
    x = np.linspace(-alcance, alcance, 600)

    if distribuicao.lower() == "z":
        y = norm.pdf(x, 0, 1)
        rotulo_dist = "Normal Padrão N(0, 1)"
        simbolo = "z"
    elif distribuicao.lower() == "t":
        if gl is None:
            raise ValueError("Graus de liberdade `gl` são obrigatórios para a distribuição t.")
        y = t.pdf(x, df=gl)
        rotulo_dist = f"t de Student (gl = {gl:.0f})" if float(gl).is_integer() else f"t de Student (gl = {gl:.2f})"
        simbolo = "t"
    else:
        raise ValueError("`distribuicao` deve ser 'z' ou 't'.")

    plt.figure(figsize=(8, 4.5))
    plt.plot(x, y, "b-", linewidth=2, label=rotulo_dist)

    crit_abs = abs(valor_critico)
    if tipo_teste == "bilateral":
        plt.fill_between(
            x, 0, y, where=(x <= -crit_abs) | (x >= crit_abs), color="crimson", alpha=0.28, label="Região crítica"
        )
        plt.axvline(-crit_abs, color="crimson", linestyle="--", linewidth=1.6, label=f"-{simbolo}_crit = {-crit_abs:.3f}")
        plt.axvline(crit_abs, color="crimson", linestyle="--", linewidth=1.6, label=f"+{simbolo}_crit = {crit_abs:.3f}")
    elif tipo_teste == "direita":
        plt.fill_between(x, 0, y, where=(x >= crit_abs), color="crimson", alpha=0.28, label="Região crítica")
        plt.axvline(crit_abs, color="crimson", linestyle="--", linewidth=1.6, label=f"{simbolo}_crit = {crit_abs:.3f}")
    elif tipo_teste == "esquerda":
        plt.fill_between(x, 0, y, where=(x <= -crit_abs), color="crimson", alpha=0.28, label="Região crítica")
        plt.axvline(-crit_abs, color="crimson", linestyle="--", linewidth=1.6, label=f"{simbolo}_crit = {-crit_abs:.3f}")
    else:
        raise ValueError("`tipo_teste` deve ser 'bilateral', 'direita' ou 'esquerda'.")

    plt.axvline(
        estatistica_calc,
        color="forestgreen",
        linestyle="-.",
        linewidth=2.2,
        label=f"{simbolo}_calc = {estatistica_calc:.3f}",
    )

    plt.title(titulo or f"Região de Rejeição - Teste {simbolo.upper()} ({tipo_teste})")
    plt.xlabel(simbolo)
    plt.ylabel("Densidade de Probabilidade")
    plt.legend(fontsize=8.5)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
