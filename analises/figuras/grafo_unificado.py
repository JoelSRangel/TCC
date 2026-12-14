"""
Figura do grafo das anotações unificado: os conceitos que têm pelo menos uma relação (nós) e as ligações entre eles
(arestas), com o maior componente conexo em azul e os outros componentes em cinza. Os conceitos sem nenhuma relação
ficam de fora. A chave de cada nó é a mesma do grafo no Neo4j: texto normalizado em maiúsculas + categoria do XML.

Só recebem o nome na figura os nós com pelo menos 200 ligações cujo texto já é citado no TCC (SEM e NEGA). No
terminal aparecem só contagens.

A posição dos nós é calculada pelo ForceAtlas2 (networkx), com semente fixa e os nós sempre na mesma ordem: rodar de
novo dá a mesma figura. Depois, os componentes pequenos são aproximados do maior, num anel em volta dele, e as pontas
mais afastadas do maior são trazidas para perto dele, só para a figura caber no slide. As ligações não mudam, e a
posição dos componentes pequenos não carrega informação, porque eles não se ligam ao resto.

As funções de desenho servem também para grafo_extraido.py (o grafo extraído do texto pela LLM).

Precisa do networkx e do matplotlib, então roda no ambiente conda do projeto (no WSL):
    conda activate tcc_graphs
    cd /mnt/d/TCC
    python analises/figuras/grafo_unificado.py
Na primeira vez leva uns 7 minutos. As posições ficam guardadas em results/ (fora do Git, porque trazem o texto dos
conceitos), e as execuções seguintes levam segundos; --refazer calcula tudo de novo.
Saída nesta pasta: grafo_unificado.png e grafo_unificado.pdf
"""
import argparse
import glob
import os
import sys
import time
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.collections import LineCollection

PASTA = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(PASTA))
POSICOES = os.path.join(RAIZ, "results", "grafo_unificado_posicoes.npz")
AZUL, CINZA, FUNDO, TINTA = "#1D5FA8", "#A9ADB4", "#FCFBF8", "#14213D"
GRAU_COM_NOME = 200
NOMES_NO_TEXTO = {"SEM", "NEGA"}  # os únicos nomes de conceito que a figura mostra: já estão no texto do TCC
LARGURA, ALTURA = 7.8, 5.6  # polegadas; a figura vai para um quadro de 700 x 503 px no slide


def br(n):
    return f"{n:,}".replace(",", ".")


def chave(texto, tag):
    return " ".join((texto or "").strip().upper().split()) + "|" + str(tag)


def triplas_das_anotacoes():
    """Arestas distintas (origem, tipo, destino) dos 998 XMLs, como em contar_nos_e_arestas.py."""
    triplas = set()
    arquivos = sorted(glob.glob(os.path.join(RAIZ, "data", "raw", "*.xml")))
    for arquivo in arquivos:
        raiz = ET.parse(arquivo).getroot()
        local = {a.get("id"): chave(a.get("text"), a.get("tag")) for a in raiz.findall(".//annotation")}
        for rel in raiz.findall(".//rel"):
            a1, a2 = rel.get("annotation1"), rel.get("annotation2")
            if a1 in local and a2 in local:
                triplas.add((local[a1], rel.get("reltype"), local[a2]))
    return triplas, len(arquivos)


def montar_grafo(triplas):
    """Grafo sem direção, com os nós sempre na mesma ordem, e as ligações de cada conceito contadas como no texto."""
    grafo = nx.Graph()
    ligacoes = {}
    for origem, _, destino in sorted(triplas):
        grafo.add_edge(origem, destino)
        ligacoes[origem] = ligacoes.get(origem, 0) + 1
        if destino != origem:
            ligacoes[destino] = ligacoes.get(destino, 0) + 1
    return grafo, ligacoes


def calcular_posicoes(grafo, iteracoes, refazer, caminho):
    """ForceAtlas2 com semente fixa; reaproveita as posições guardadas quando o grafo e as iterações são os mesmos."""
    nos = list(grafo.nodes())
    if not refazer and os.path.exists(caminho):
        guardado = np.load(caminho)
        if list(guardado["nos"]) == nos and int(guardado["iteracoes"]) == iteracoes:
            print("Posições reaproveitadas de", os.path.relpath(caminho, RAIZ))
            return dict(zip(nos, guardado["xy"]))
    inicio = time.time()
    pos = nx.forceatlas2_layout(grafo, max_iter=iteracoes, gravity=1.0, scaling_ratio=2.0, seed=42)
    print(f"Posições calculadas em {time.time() - inicio:.0f} s ({iteracoes} iterações)")
    os.makedirs(os.path.dirname(caminho), exist_ok=True)
    np.savez(caminho, nos=np.array(nos), xy=np.array([pos[v] for v in nos]), iteracoes=iteracoes)
    return pos


def aproximar_componentes(pos, componentes):
    """Leva cada componente pequeno, inteiro, para um anel em volta do maior, mantendo o ângulo e a ordem do raio.
    Os nós mais afastados do maior componente (os 5% de fora) são trazidos para perto dele, para não cruzarem o anel."""
    gigante = componentes[0]
    centro = np.mean([pos[v] for v in gigante], axis=0)
    distancias = {v: np.linalg.norm(pos[v] - centro) for v in gigante}
    raio_gigante = np.percentile(list(distancias.values()), 95)
    mais_longe = max(distancias.values())
    novo = dict(pos)
    for v, d in distancias.items():
        if d > raio_gigante:  # de raio_gigante até o mais longe passa a ir de raio_gigante a 1,15 x raio_gigante
            novo[v] = centro + (pos[v] - centro) / d * (raio_gigante + 0.15 * raio_gigante * (d - raio_gigante)
                                                         / (mais_longe - raio_gigante))
    centros = [np.mean([pos[v] for v in comp], axis=0) for comp in componentes[1:]]
    raios = [np.linalg.norm(c - centro) for c in centros]
    menor, maior = min(raios), max(raios)
    for comp, c, r in zip(componentes[1:], centros, raios):
        angulo = np.arctan2(c[1] - centro[1], c[0] - centro[0])
        raio = raio_gigante * (1.25 + 0.45 * (r - menor) / (maior - menor))
        alvo = centro + raio * np.array([LARGURA / ALTURA * np.cos(angulo), np.sin(angulo)])
        for v in comp:
            novo[v] = alvo + (pos[v] - c)
    return novo


def desenhar(grafo, ligacoes, componentes, pos, nome):
    gigante = componentes[0]
    fig, ax = plt.subplots(figsize=(LARGURA, ALTURA), dpi=200)
    fig.patch.set_facecolor(FUNDO)
    ax.set_facecolor(FUNDO)
    for cor, alfa, no_gigante in ((CINZA, 0.7, False), (AZUL, 0.35, True)):
        segmentos = [(pos[u], pos[v]) for u, v in grafo.edges() if (u in gigante) == no_gigante]
        ax.add_collection(LineCollection(segmentos, colors=cor, linewidths=0.35, alpha=alfa, zorder=1))
    for cor, no_gigante in ((CINZA, False), (AZUL, True)):
        nos = [v for v in grafo.nodes() if (v in gigante) == no_gigante]
        ax.scatter([pos[v][0] for v in nos], [pos[v][1] for v in nos], s=[1.5 + 0.45 * ligacoes[v] for v in nos],
                   color=cor, linewidths=0, alpha=0.9, zorder=2)
    # Rótulos afastados do nó, cada um para um lado, com uma linha fina até ele: os nós com nome ficam próximos.
    com_nome = sorted((v for v in grafo.nodes()
                       if ligacoes[v] >= GRAU_COM_NOME and v.rsplit("|", 1)[0] in NOMES_NO_TEXTO),
                      key=lambda v: pos[v][0])
    lados = [(-40, 30), (40, -30), (-40, -30), (40, 30)]
    for i, v in enumerate(com_nome):
        dx, dy = lados[i % len(lados)]
        ax.annotate(v.rsplit("|", 1)[0], pos[v], xytext=(dx, dy), textcoords="offset points", fontsize=18,
                    fontweight="bold", color=TINTA, zorder=3, ha="right" if dx < 0 else "left",
                    va="bottom" if dy > 0 else "top",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor=FUNDO, edgecolor="none", alpha=0.9),
                    arrowprops=dict(arrowstyle="-", color=TINTA, linewidth=0.9, shrinkA=0, shrinkB=3))
        print(f"   nó com nome na figura: {ligacoes[v]} ligações")
    ax.margins(0.02)
    ax.set_aspect("equal", adjustable="datalim")
    ax.axis("off")
    fig.tight_layout(pad=0.2)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(PASTA, f"{nome}.{ext}"), facecolor=FUNDO)
    plt.close(fig)
    print(f"Figura: {os.path.relpath(os.path.join(PASTA, nome), RAIZ)}.png e .pdf")


def gerar_figura(triplas, nome, caminho_posicoes):
    """Conta, calcula as posições e desenha. Usada por este script e por grafo_extraido.py."""
    argumentos = argparse.ArgumentParser(description=f"Figura {nome}.")
    argumentos.add_argument("--iteracoes", type=int, default=200, help="iterações do ForceAtlas2 (padrão: 200)")
    argumentos.add_argument("--refazer", action="store_true", help="calcula as posições de novo")
    args = argumentos.parse_args()

    grafo, ligacoes = montar_grafo(triplas)
    componentes = sorted(nx.connected_components(grafo), key=len, reverse=True)
    gigante = componentes[0]
    n = grafo.number_of_nodes()
    print(f"Conceitos com pelo menos uma relação: {br(n)}")
    print(f"Arestas distintas (origem, tipo, destino): {br(len(triplas))}; pares de conceitos ligados no desenho:"
          f" {br(grafo.number_of_edges() - nx.number_of_selfloops(grafo))}")
    fracao = str(round(100 * len(gigante) / n, 1)).replace(".", ",")
    print(f"Componentes conexos: {br(len(componentes))}; maior: {br(len(gigante))} conceitos ({fracao}%);"
          f" os outros {br(len(componentes) - 1)} somam {br(n - len(gigante))} conceitos;"
          f" o segundo maior tem {len(componentes[1])}")

    sem_lacos = grafo.copy()
    sem_lacos.remove_edges_from(list(nx.selfloop_edges(sem_lacos)))
    pos = aproximar_componentes(calcular_posicoes(sem_lacos, args.iteracoes, args.refazer, caminho_posicoes),
                                componentes)
    desenhar(sem_lacos, ligacoes, componentes, pos, nome)


def main():
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    triplas, n_arquivos = triplas_das_anotacoes()
    print(f"{n_arquivos} arquivos XML")
    gerar_figura(triplas, "grafo_unificado", POSICOES)


if __name__ == "__main__":
    main()
