"""
Experimento 3b: o que cada entidade tem em comum, no grafo, com a de vetor mais próximo.

Classifica cada par pelo grafo de treino: equivalentes (as mesmas ligações), ligadas entre si, ligação em comum (um
vizinho em comum) ou outras.

Saída: results/experimento3b_vizinhos_estrutura.json

Uso (ambiente conda): python experimentos/03b_vizinhos_estrutura.py
"""
import collections
import os
import statistics
import sys

import numpy as np
from pykeen.triples import TriplesFactory

from comum import RAIZ, carregar, relativo, salvar_json

PASTA_VETORES = os.path.join(RAIZ, "results", "experimento1_ampliado_vetores")
SAIDA_JSON = os.path.join(RAIZ, "results", "experimento3b_vizinhos_estrutura.json")
GRUPOS = ("equivalentes", "ligadas entre si", "ligação em comum", "outras")

# Triplas, divisão e preparação dos vetores: as mesmas dos experimentos 1 e 3
retreino = carregar("01_retreino_kge.py")
agrupamento = carregar("03_agrupamento.py")


def estrutura(treino):
    """Ligações (relação, direção, outra entidade) e entidades vizinhas de cada entidade no treino."""
    ligacoes, vizinhos = collections.defaultdict(set), collections.defaultdict(set)
    for h, r, t in treino.mapped_triples.tolist():
        ligacoes[h].add((r, "sai", t))
        ligacoes[t].add((r, "entra", h))
        vizinhos[h].add(t)
        vizinhos[t].add(h)
    return {e: frozenset(s) for e, s in ligacoes.items()}, vizinhos


def mais_proximo(x, bloco=1000):
    """Índice e similaridade de cosseno da entidade mais parecida com cada uma (vetores já normalizados)."""
    indices, maiores = np.empty(len(x), dtype=int), np.empty(len(x))
    for inicio in range(0, len(x), bloco):
        similaridades = x[inicio:inicio + bloco] @ x.T
        linhas = np.arange(similaridades.shape[0])
        similaridades[linhas, inicio + linhas] = -np.inf  # ignora a própria entidade
        indices[inicio:inicio + bloco] = similaridades.argmax(axis=1)
        maiores[inicio:inicio + bloco] = similaridades.max(axis=1)
    return indices, maiores


def grupo(a, b, ligacoes, vizinhos):
    if ligacoes[a] == ligacoes[b]:
        return "equivalentes"
    if b in vizinhos[a]:
        return "ligadas entre si"
    if vizinhos[a] & vizinhos[b]:
        return "ligação em comum"
    return "outras"


def medir_execucao(semente, arquivo, treino, ligacoes, vizinhos):
    """A fração das entidades e a mediana da similaridade em cada grupo de pares."""
    conteudo = np.load(arquivo)
    entidades = np.array([treino.entity_to_id[rotulo] for rotulo in conteudo["ids"]])
    indices, maiores = mais_proximo(agrupamento.preparar(conteudo["vetores"]))
    grupos = np.array([grupo(entidades[i], entidades[j], ligacoes, vizinhos) for i, j in enumerate(indices)])
    execucao = {"semente": semente, "mediana": float(np.median(maiores))}
    for g in GRUPOS:
        no_grupo = maiores[grupos == g]
        execucao[g] = {"fracao": float(len(no_grupo) / treino.num_entities),
                       "mediana": float(np.median(no_grupo)) if len(no_grupo) else None}
    return execucao


def resumir(execucoes):
    """A média das sementes em cada grupo."""
    resumo = {"sementes": len(execucoes), "mediana": statistics.fmean(e["mediana"] for e in execucoes)}
    for g in GRUPOS:
        medianas = [e[g]["mediana"] for e in execucoes if e[g]["mediana"] is not None]
        resumo[g] = {"fracao": statistics.fmean(e[g]["fracao"] for e in execucoes),
                     "mediana": statistics.fmean(medianas) if medianas else None}
    return resumo


def imprimir(modelos):
    print("\n== A que grupo pertence o vizinho mais próximo: % das entidades (mediana da similaridade no grupo)")
    print("   média entre as sementes")
    print(f"   {'':11s}" + "".join(f"{g:>22s}" for g in GRUPOS) + f"{'todas':>10s}")
    for modelo, m in modelos.items():
        celulas = []
        for g in GRUPOS:
            mediana = m["resumo"][g]["mediana"]
            mostrada = "  -  " if mediana is None else f"{mediana:.3f}"
            celulas.append(f"{100 * m['resumo'][g]['fracao']:5.1f}% ({mostrada})")
        print(f"   {modelo:11s}" + "".join(f"{c:>22s}" for c in celulas) + f"{m['resumo']['mediana']:10.3f}")


def main():
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    fabrica = TriplesFactory.from_labeled_triples(triples=retreino.ler_triplas(retreino.PASTA_XML))
    treino, _, _ = fabrica.split(list(retreino.DIVISAO), random_state=retreino.SEMENTE_DIVISAO)
    ligacoes, vizinhos = estrutura(treino)
    n = treino.num_entities
    repeticoes = collections.Counter(ligacoes.values())
    com_equivalente = sum(1 for e in range(n) if repeticoes[ligacoes[e]] > 1) / n
    uma_ligacao = sum(1 for e in range(n) if len(ligacoes[e]) == 1) / n
    print(f"Grafo de treino: {n} entidades; {100 * uma_ligacao:.1f}% com uma única ligação;"
          f" {100 * com_equivalente:.1f}% têm pelo menos uma outra entidade com exatamente as mesmas ligações")

    modelos = {}
    for modelo, arquivos in agrupamento.vetores_por_modelo(PASTA_VETORES).items():
        execucoes = [medir_execucao(semente, arquivo, treino, ligacoes, vizinhos) for semente, arquivo in arquivos]
        modelos[modelo] = {"resumo": resumir(execucoes), "execucoes": execucoes}
    imprimir(modelos)
    salvar_json({"entidades": n, "fracao_uma_ligacao": uma_ligacao, "fracao_com_equivalente": com_equivalente,
                 "modelos": modelos}, SAIDA_JSON)
    print(f"\nResultados em {relativo(SAIDA_JSON)}")


if __name__ == "__main__":
    main()
