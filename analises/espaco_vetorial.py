"""
Espaço vetorial de um modelo KGE em duas dimensões (PCA), com as 5 categorias mais frequentes em cores.

Usa os vetores do experimento 1 (grade ampliada), preparados como no experimento 3. A figura mostra só pontos e nomes de
categorias.

Saída: results/figuras/espaco_vetorial_<modelo>.pdf e .png

Uso (ambiente conda):
    python analises/espaco_vetorial.py TransE
    python analises/espaco_vetorial.py RotatE --semente 2    # outra execução, de 0 a 4
"""
import argparse
import collections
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

from corpus import RAIZ

sys.path.append(os.path.join(RAIZ, "experimentos"))
from comum import carregar, ler_json, relativo  # noqa: E402

SAIDA = os.path.join(RAIZ, "results", "figuras")
PASTA_VETORES = os.path.join(RAIZ, "results", "experimento1_ampliado_vetores")
RESULTADO_EXP3 = os.path.join(RAIZ, "results", "experimento3_agrupamento_experimento1_ampliado.json")
N_CATEGORIAS = 5
# cores distinguíveis também com daltonismo
CORES = ("#0099BB", "#B8860B", "#117733", "#EE3377", "#332288")
CINZA = "#BDBDBD"
LARGURA = 6.3  # polegadas: a largura do texto na página

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})


def br(valor, casas=1):
    """Número no formato do texto: vírgula decimal e sinal de menos."""
    return f"{valor:.{casas}f}".replace(".", ",").replace("-", "−")


def silhouette_medio(modelo):
    """Média das 5 execuções no experimento 3, ou None se ele não foi rodado."""
    if not os.path.exists(RESULTADO_EXP3):
        return None
    modelos = ler_json(RESULTADO_EXP3)["modelos"]
    return modelos[modelo]["categorias"]["silhouette"]["media"] if modelo in modelos else None


class Projecao:
    """Os vetores de um modelo em duas dimensões e as categorias das entidades."""

    def __init__(self, arquivo):
        exp3, dados = carregar("03_agrupamento.py"), np.load(arquivo)
        pca = PCA(n_components=2, svd_solver="full")
        self.pontos = pca.fit_transform(exp3.preparar(dados["vetores"]))
        self.variancia = 100 * pca.explained_variance_ratio_
        self.categorias = np.array([exp3.categoria(e.split("|", 1)[1]) for e in dados["ids"]])
        self.total, self.contagem = len(self.categorias), collections.Counter(self.categorias)
        em_ordem = sorted(self.contagem.items(), key=lambda kv: (-kv[1], kv[0]))
        self.cor = dict(zip((c for c, _ in em_ordem[:N_CATEGORIAS]), CORES))
        self.outras = ~np.isin(self.categorias, list(self.cor))
        self.n_outras = len(self.contagem) - len(self.cor)

    def fracao(self, quantas):
        return f"{br(100 * quantas / self.total)}%"

    def descrever(self):
        v = self.variancia
        print(f"   {self.total} entidades, {len(self.contagem)} categorias")
        print(f"   Variância mantida pela projeção: eixo 1 {br(v[0])}%, eixo 2 {br(v[1])}%, total {br(v.sum())}%")

    def descrever_cores(self):
        print("   Categorias em cor:")
        for c in self.cor:
            print(f"      {c}: {self.contagem[c]} entidades ({self.fracao(self.contagem[c])})")
        print(f"   Outras {self.n_outras} categorias, em cinza: {int(self.outras.sum())} entidades"
              f" ({self.fracao(self.outras.sum())})")


def formatar_eixos(ax, variancia):
    ax.set_xlabel(f"Componente principal 1 ({br(variancia[0])}% da variância)")
    ax.set_ylabel(f"Componente principal 2 ({br(variancia[1])}% da variância)")
    ax.set_box_aspect(1)
    ax.set_aspect("equal", adjustable="datalim")
    formato = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
    ax.xaxis.set_major_formatter(formato)
    ax.yaxis.set_major_formatter(formato)
    ax.tick_params(labelsize=7, colors="#555555")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#999999")


def desenhar_legenda(ax, projecao):
    def marca(cor, nome):
        return Line2D([], [], marker="o", ls="", ms=5, color=cor, label=nome)

    marcas = [marca(cor, textwrap.fill(f"{c} ({projecao.fracao(projecao.contagem[c])})", 28))
              for c, cor in projecao.cor.items()]
    marcas.append(marca(CINZA, f"Outras {projecao.n_outras} categorias ({projecao.fracao(projecao.outras.sum())})"))
    ax.legend(handles=marcas, loc="center left", bbox_to_anchor=(1.04, 0.5), frameon=False, fontsize=7.5,
              title=f"Categoria semântica\n(% das {projecao.total:,} entidades)".replace(",", "."), title_fontsize=7.5,
              alignment="left", handletextpad=0.3, labelspacing=0.9)


def desenhar(modelo, projecao, silhouette):
    p, outras = projecao.pontos, projecao.outras
    fig, ax = plt.subplots(figsize=(LARGURA, 4.9))
    fig.subplots_adjust(left=0.1, right=0.64, bottom=0.11, top=0.86)
    ax.scatter(p[outras, 0], p[outras, 1], s=3, color=CINZA, alpha=0.5, linewidths=0, rasterized=True)
    # em ordem aleatória, para nenhuma categoria ficar sempre por cima
    ordem = np.random.default_rng(0).permutation(projecao.total)
    sel = ordem[~outras[ordem]]
    cores = [projecao.cor[c] for c in projecao.categorias[sel]]
    ax.scatter(p[sel, 0], p[sel, 1], s=5, c=cores, alpha=0.8, linewidths=0, rasterized=True)
    ax.set_title(modelo, loc="left", fontsize=10, fontweight="bold", pad=16 if silhouette is not None else 6)
    if silhouette is not None:
        ax.text(0, 1.015, f"Silhouette das categorias: {br(silhouette, 2)} (média das 5 execuções)",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5, color="#444444")
    formatar_eixos(ax, projecao.variancia)
    desenhar_legenda(ax, projecao)
    return fig


def main():
    argumentos = argparse.ArgumentParser(description="Espaço vetorial de um modelo KGE (projeção PCA).")
    argumentos.add_argument("modelo", choices=("TransE", "TransE-128", "ComplEx", "RotatE"))
    argumentos.add_argument("--semente", type=int, default=0, help="execução do experimento 1, de 0 a 4 (padrão: 0)")
    args = argumentos.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    arquivo = os.path.join(PASTA_VETORES, f"{args.modelo}_semente{args.semente}.npz")
    if not os.path.exists(arquivo):
        sys.exit(f"Não encontrei {relativo(arquivo)}. Rode antes o experimento 1 (grade ampliada).")
    projecao, silhouette = Projecao(arquivo), silhouette_medio(args.modelo)
    print(f"{args.modelo}, execução {args.semente} ({relativo(arquivo)})")
    projecao.descrever()
    if silhouette is not None:
        print(f"   Silhouette das categorias (média das 5 execuções, experimento 3): {br(silhouette, 2)}")
    projecao.descrever_cores()

    fig = desenhar(args.modelo, projecao, silhouette)
    nome = f"espaco_vetorial_{args.modelo.lower()}" + (f"_semente{args.semente}" if args.semente else "")
    os.makedirs(SAIDA, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(SAIDA, f"{nome}.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"   Figura: {relativo(os.path.join(SAIDA, nome))}.pdf e .png")


if __name__ == "__main__":
    main()
