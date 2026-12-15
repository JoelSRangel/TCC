"""
Estrutura do grafo nas duas modelagens: por menção (cada anotação é um nó) e unificada (cada conceito é um nó).

Se results/estatisticas_grafo.json existir (python -m src.graph_stats), confere os números com os do Neo4j.

Uso: python analises/estrutura_do_grafo.py
"""
import collections
import json
import os
import statistics
import sys

from corpus import RAIZ, ler_notas

ESTATISTICAS_NEO4J = os.path.join(RAIZ, "results", "estatisticas_grafo.json")


def ler_corpus():
    nos_mencao, arestas_mencao, nos_unif, ocorrencias = set(), [], set(), collections.Counter()
    for arquivo, anotacoes, relacoes in ler_notas():
        nos_mencao.update((arquivo, i) for i in anotacoes)
        nos_unif.update(conceito for conceito, _ in anotacoes.values())
        for o, tipo, d in relacoes:
            if o in anotacoes and d in anotacoes:
                arestas_mencao.append(((arquivo, o), (arquivo, d)))
                ocorrencias[(anotacoes[o][0], anotacoes[d][0], tipo)] += 1
    return nos_mencao, arestas_mencao, nos_unif, ocorrencias


def estrutura(nos, arestas):
    """Grau, nós isolados e componentes conexos, com o grafo tratado como não direcionado."""
    grau = collections.Counter()
    pai = {n: n for n in nos}

    def raiz_de(x):
        while pai[x] != x:
            pai[x] = pai[pai[x]]
            x = pai[x]
        return x

    for a, b, *_ in arestas:
        grau[a] += 1
        grau[b] += 1
        ra, rb = raiz_de(a), raiz_de(b)
        if ra != rb:
            pai[ra] = rb
    componentes = collections.Counter(raiz_de(n) for n in nos)
    graus = [grau[n] for n in nos]
    com_aresta = [g for g in graus if g > 0]
    isolados = len(graus) - len(com_aresta)
    return {
        "nos": len(nos),
        "arestas": len(arestas),
        "isolados": isolados,
        "componentes": len(componentes),
        "componentes_sem_isolados": len(componentes) - isolados,
        "maior_componente": max(componentes.values()),
        "nos_com_aresta": len(com_aresta),
        "grau_medio_todos": sum(graus) / len(graus),
        "grau_medio_com_aresta": sum(com_aresta) / len(com_aresta),
        "grau_mediano": statistics.median(graus),
        "grau_max": max(graus),
        "grau": grau,
    }


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    nos_m, arestas_m, nos_u, ocorrencias = ler_corpus()
    m = estrutura(nos_m, arestas_m)
    u = estrutura(nos_u, list(ocorrencias))

    print("1. Tabela da seção 4.1")
    linhas = [
        ("Nós", f"{m['nos']}", f"{u['nos']}"),
        ("Arestas", f"{m['arestas']}", f"{u['arestas']}"),
        ("Nós isolados", f"{m['isolados']} ({100 * m['isolados'] / m['nos']:.1f}%)",
         f"{u['isolados']} ({100 * u['isolados'] / u['nos']:.1f}%)"),
        ("Componentes conexos (sem os isolados)", f"{m['componentes_sem_isolados']}",
         f"{u['componentes_sem_isolados']}"),
        ("Maior componente conexo", f"{m['maior_componente']} nós", f"{u['maior_componente']} nós"),
        ("Grau médio dos nós com alguma aresta", f"{m['grau_medio_com_aresta']:.2f}",
         f"{u['grau_medio_com_aresta']:.2f}"),
        ("Grau máximo", f"{m['grau_max']}", f"{u['grau_max']}"),
    ]
    print(f"   {'':40s} {'Por menção':>16s} {'Unificado':>16s}")
    for nome, a, b in linhas:
        print(f"   {nome:40s} {a:>16s} {b:>16s}")

    print("\n2. Outros números da seção 4.1")
    uma_vez = sum(1 for c in ocorrencias.values() if c == 1)
    print(f"   arestas que aparecem uma única vez: {100 * uma_vez / len(ocorrencias):.1f}%  [texto: 89,8%]")
    print(f"   nós com alguma aresta: {u['nos_com_aresta']}  [texto: 7.961]")
    print(f"   maior componente / nós com aresta: {100 * u['maior_componente'] / u['nos_com_aresta']:.1f}%"
          "  [texto: 70,8%]")
    print(f"   grau médio considerando todos os nós: {u['grau_medio_todos']:.2f}"
          f" | mediana: {u['grau_mediano']}")

    print("\n3. Distribuição de grau dos nós com alguma aresta (grafo unificado)")
    print("   [texto: 64,6% com uma aresta, 17,6% com duas, três nós com mais de 100: 281, 207 e 124]")
    graus = [g for g in u["grau"].values() if g > 0]
    faixas = [(1, 1, "grau 1"), (2, 2, "grau 2"), (3, 9, "grau 3 a 9"),
              (10, 99, "grau 10 a 99"), (100, 10 ** 9, "grau 100 ou mais")]
    for minimo, maximo, nome in faixas:
        n = sum(1 for g in graus if minimo <= g <= maximo)
        print(f"   {nome:17s} {n:5d} nós ({100 * n / len(graus):.1f}%)")
    print("   nós de maior grau:")
    for conceito, g in u["grau"].most_common(3):
        texto, tag = conceito.split("|", 1)
        print(f"      {texto} [{tag}]: {g}")

    if not os.path.exists(ESTATISTICAS_NEO4J):
        return
    with open(ESTATISTICAS_NEO4J, encoding="utf-8") as f:
        neo4j = json.load(f)
    print("\n4. Conferência com as estatísticas calculadas no Neo4j")
    for campo, valor in (("total_nos", u["nos"]), ("total_arestas", u["arestas"]), ("nos_isolados", u["isolados"]),
                         ("num_componentes_conexos", u["componentes"]),
                         ("tamanho_maior_componente", u["maior_componente"]), ("grau_max", u["grau_max"])):
        igual = "ok" if float(neo4j[campo]) == float(valor) else "DIFERENTE"
        print(f"   {campo}: Neo4j {neo4j[campo]} | script {valor} -> {igual}")


if __name__ == "__main__":
    main()
