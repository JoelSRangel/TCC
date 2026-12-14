"""
Figura do espaço vetorial de um modelo KGE: os vetores das entidades projetados em duas dimensões
pela PCA, com as 5 categorias semânticas mais frequentes em cores e as outras em cinza.

Este arquivo tem só o código comum. Rode um dos três scripts, um por modelo:
    python analises/figuras/espaco_vetorial_transe.py
    python analises/figuras/espaco_vetorial_complex.py
    python analises/figuras/espaco_vetorial_rotate.py
Cada um aceita --semente N (0 a 4) para desenhar outra execução; o padrão é a execução 0.

Os vetores são os do experimento 1 (grade ampliada), os mesmos do agrupamento do experimento 3, com
a mesma preparação: nos modelos complexos (ComplEx e RotatE), parte real e parte imaginária
concatenadas; todos os vetores com comprimento 1. O Silhouette do título é a média das 5 execuções,
lida do resultado do experimento 3 (o mesmo valor da tabela do texto).

A projeção mostra só uma parte da variação dos vetores: a porcentagem de cada eixo aparece no rótulo
do eixo e no terminal, e deve ir para a legenda da figura no texto. A figura não mostra o texto de
nenhuma entidade, só pontos e nomes de categorias; no terminal aparecem só contagens.

Precisa do matplotlib e do scikit-learn, então roda no ambiente conda do projeto (no WSL):
    conda activate tcc_graphs
    cd /mnt/d/TCC
    python analises/figuras/espaco_vetorial_transe.py
Os arquivos (.pdf e .png) são salvos nesta mesma pasta.
"""
import argparse
import collections
import importlib.util
import json
import os
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from sklearn.decomposition import PCA

PASTA = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(PASTA))
PASTA_VETORES = os.path.join(RAIZ, "results", "experimento1_ampliado_vetores")
RESULTADO_EXP3 = os.path.join(RAIZ, "results", "experimento3_agrupamento_experimento1_ampliado.json")
N_CATEGORIAS = 5
# Uma cor por categoria, da mais frequente para a menos frequente. Conferidas: contraste de 3:1 ou
# mais com o fundo branco e cores distinguíveis entre si com protanopia, deuteranopia e tritanopia.
CORES = ("#0099BB", "#B8860B", "#117733", "#EE3377", "#332288")
CINZA = "#BDBDBD"
LARGURA = 6.3  # polegadas, aproximadamente a largura do texto na página (16 cm), como em gerar_figuras.py

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})


def br(valor, casas=1):
    """Número no formato do texto: vírgula decimal e sinal de menos."""
    return f"{valor:.{casas}f}".replace(".", ",").replace("-", "−")


def carregar_experimento3():
    """O arquivo do experimento 3 começa com número, então é carregado pelo caminho."""
    spec = importlib.util.spec_from_file_location(
        "experimento3", os.path.join(RAIZ, "experimentos", "03_agrupamento.py"))
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def silhouette_medio(modelo):
    """Silhouette das categorias, média das 5 execuções, do resultado do experimento 3 (None se faltar)."""
    if not os.path.exists(RESULTADO_EXP3):
        return None
    with open(RESULTADO_EXP3, encoding="utf-8") as f:
        modelos = json.load(f)["modelos"]
    return modelos[modelo]["categorias"]["silhouette"]["media"] if modelo in modelos else None


def desenhar(modelo):
    argumentos = argparse.ArgumentParser(description=f"Figura do espaço vetorial do {modelo} (projeção PCA).")
    argumentos.add_argument("--semente", type=int, default=0,
                            help="execução do experimento 1, de 0 a 4 (padrão: 0)")
    args = argumentos.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    arquivo = os.path.join(PASTA_VETORES, f"{modelo}_semente{args.semente}.npz")
    if not os.path.exists(arquivo):
        sys.exit(f"Não encontrei {os.path.relpath(arquivo, RAIZ)}. Rode antes o experimento 1 (grade ampliada).")
    exp3 = carregar_experimento3()
    dados = np.load(arquivo)
    x = exp3.preparar(dados["vetores"])
    categorias = np.array([exp3.categoria(e.split("|", 1)[1]) for e in dados["ids"]])

    pca = PCA(n_components=2, svd_solver="full")
    p = pca.fit_transform(x)
    variancia = 100 * pca.explained_variance_ratio_

    total = len(categorias)
    contagem = collections.Counter(categorias)
    principais = [c for c, _ in sorted(contagem.items(), key=lambda kv: (-kv[1], kv[0]))[:N_CATEGORIAS]]
    cor = dict(zip(principais, CORES))
    outras = ~np.isin(categorias, principais)
    n_outras = len(contagem) - len(principais)
    silhouette = silhouette_medio(modelo)

    print(f"{modelo}, execução {args.semente} ({os.path.relpath(arquivo, RAIZ)})")
    print(f"   {total} entidades, {len(contagem)} categorias")
    print(f"   Variância mantida pela projeção: eixo 1 {br(variancia[0])}%, eixo 2 {br(variancia[1])}%,"
          f" total {br(variancia.sum())}%")
    if silhouette is not None:
        print(f"   Silhouette das categorias (média das 5 execuções, experimento 3): {br(silhouette, 2)}")
    print("   Categorias em cor:")
    for c in principais:
        print(f"      {c}: {contagem[c]} entidades ({br(100 * contagem[c] / total)}%)")
    print(f"   Outras {n_outras} categorias, em cinza: {int(outras.sum())} entidades"
          f" ({br(100 * outras.sum() / total)}%)")

    fig, ax = plt.subplots(figsize=(LARGURA, 4.9))
    fig.subplots_adjust(left=0.1, right=0.64, bottom=0.11, top=0.86)
    ax.scatter(p[outras, 0], p[outras, 1], s=3, color=CINZA, alpha=0.5, linewidths=0, rasterized=True)
    # As 5 categorias em ordem aleatória (fixa), para nenhuma ficar sempre por cima das outras.
    ordem = np.random.default_rng(0).permutation(total)
    sel = ordem[~outras[ordem]]
    ax.scatter(p[sel, 0], p[sel, 1], s=5, c=[cor[c] for c in categorias[sel]], alpha=0.8, linewidths=0,
               rasterized=True)

    ax.set_title(modelo, loc="left", fontsize=10, fontweight="bold", pad=16 if silhouette is not None else 6)
    if silhouette is not None:
        ax.text(0, 1.015, f"Silhouette das categorias: {br(silhouette, 2)} (média das 5 execuções)",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5, color="#444444")
    ax.set_xlabel(f"Componente principal 1 ({br(variancia[0])}% da variância)")
    ax.set_ylabel(f"Componente principal 2 ({br(variancia[1])}% da variância)")
    ax.set_box_aspect(1)                          # área do gráfico quadrada
    ax.set_aspect("equal", adjustable="datalim")  # mesma escala nos dois eixos
    formato = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
    ax.xaxis.set_major_formatter(formato)
    ax.yaxis.set_major_formatter(formato)
    ax.tick_params(labelsize=7, colors="#555555")
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color("#999999")

    marcas = [Line2D([], [], marker="o", ls="", ms=5, color=cor[c],
                     label=textwrap.fill(f"{c} ({br(100 * contagem[c] / total)}%)", 28)) for c in principais]
    marcas.append(Line2D([], [], marker="o", ls="", ms=5, color=CINZA,
                         label=f"Outras {n_outras} categorias ({br(100 * outras.sum() / total)}%)"))
    ax.legend(handles=marcas, loc="center left", bbox_to_anchor=(1.04, 0.5), frameon=False, fontsize=7.5,
              title=f"Categoria semântica\n(% das {total:,} entidades)".replace(",", "."), title_fontsize=7.5,
              alignment="left", handletextpad=0.3, labelspacing=0.9)

    nome = f"espaco_vetorial_{modelo.lower()}" + (f"_semente{args.semente}" if args.semente else "")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(PASTA, f"{nome}.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"   Figura: {os.path.relpath(os.path.join(PASTA, nome), RAIZ)}.pdf e .png")


if __name__ == "__main__":
    sys.exit("Este arquivo tem só o código comum. Rode espaco_vetorial_transe.py, "
             "espaco_vetorial_complex.py ou espaco_vetorial_rotate.py.")
