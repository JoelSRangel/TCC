"""
Por que o Hits@1 do TransE é zero: em quantas previsões o primeiro colocado é a própria entidade da pergunta.

Treina o TransE e o RotatE com a configuração do experimento 1 (semente 0) e mede Hits@1 e Hits@10 com e sem a própria
entidade entre os candidatos.

Uso (ambiente conda): python analises/transe_primeiro_lugar.py
"""
import collections
import os
import sys

import torch
from pykeen.triples import TriplesFactory

from corpus import RAIZ

sys.path.append(os.path.join(RAIZ, "experimentos"))
from comum import carregar, ler_json, preparar_terminal  # noqa: E402


def posicao(pontos, entidade):
    return int((pontos > pontos[entidade]).sum()) + 1


def medir(modelo, teste, conhecidas):
    """Acertos nas duas direções de cada tripla de teste, com e sem a própria entidade entre os candidatos.
    conhecidas: {lado: {o resto da tripla: entidades que completam uma tripla do grafo}}."""
    saida = collections.Counter()
    modelo.eval()
    with torch.no_grad():
        for lado, pontuar, resto, alvo, propria in (("destino", modelo.score_t, (0, 1), 2, 0),
                                                    ("origem", modelo.score_h, (1, 2), 0, 2)):
            for tripla, pontos in zip(teste.tolist(), pontuar(teste[:, resto]).clone()):
                certa, pergunta = tripla[alvo], tripla[propria]
                outras = conhecidas[lado][tuple(tripla[c] for c in resto)] - {certa}
                pontos[list(outras)] = float("-inf")  # avaliação filtrada
                saida["previsões"] += 1
                saida["a própria entidade em 1º"] += int(pontos.argmax()) == pergunta
                saida["Hits@1"] += posicao(pontos, certa) <= 1
                saida["Hits@10"] += posicao(pontos, certa) <= 10
                if pergunta != certa:
                    pontos[pergunta] = float("-inf")
                saida["Hits@1 sem a própria entidade"] += posicao(pontos, certa) <= 1
                saida["Hits@10 sem a própria entidade"] += posicao(pontos, certa) <= 10
    return saida


def main():
    preparar_terminal()
    retreino = carregar("01_retreino_kge.py")
    fabrica = TriplesFactory.from_labeled_triples(triples=retreino.ler_triplas(retreino.PASTA_XML))
    treino, validacao, teste = fabrica.split(list(retreino.DIVISAO), random_state=retreino.SEMENTE_DIVISAO)
    conhecidas = {"destino": collections.defaultdict(set), "origem": collections.defaultdict(set)}
    for parte in (treino, validacao, teste):
        for h, r, t in parte.mapped_triples.tolist():
            conhecidas["destino"][(h, r)].add(t)
            conhecidas["origem"][(r, t)].add(h)
    resumo = ler_json(os.path.join(RAIZ, "results", "experimento1_ampliado_resultados.json"))["resumo"]
    for nome in ("TransE", "RotatE"):
        modelo, _ = retreino.treinar(nome, resumo[nome]["dimensao"], resumo[nome]["configuracao"], 0, treino, validacao,
                                     retreino.MAX_EPOCAS)
        m = medir(modelo, teste.mapped_triples, conhecidas)
        total = m.pop("previsões")
        print(f"\n== {nome} (semente 0): {total} previsões no teste (origem e destino de {total // 2} ligações)")
        for chave, valor in m.items():
            print(f"   {chave:34s}{valor / total:7.1%}")


if __name__ == "__main__":
    main()
