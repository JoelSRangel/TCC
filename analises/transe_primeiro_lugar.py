"""
Por que o Hits@1 do TransE é zero: em quantas previsões o primeiro colocado é a própria entidade da pergunta.

Treina o TransE e o RotatE com a configuração do experimento 1 (semente 0) e mede Hits@1 e Hits@10 com e sem a própria
entidade entre os candidatos.

Uso (ambiente conda): python analises/transe_primeiro_lugar.py
"""
import collections
import importlib.util
import json
import logging
import os
import sys
import warnings

import torch
from pykeen.triples import TriplesFactory

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def carregar(nome, arquivo):
    spec = importlib.util.spec_from_file_location(nome, os.path.join(RAIZ, "experimentos", arquivo))
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def medir(modelo, teste, conhecidas):
    """Acertos nas duas direções de cada tripla de teste, com e sem a própria entidade entre os candidatos."""
    saida = collections.Counter()
    modelo.eval()
    with torch.no_grad():
        for lado, pontuar, colunas, alvo, propria in (("destino", modelo.score_t, (0, 1), 2, 0), ("origem", modelo.score_h, (1, 2), 0, 2)):
            pontos = pontuar(teste[:, colunas])
            for i, tripla in enumerate(teste.tolist()):
                s = pontos[i].clone()
                outras = conhecidas[lado][(tripla[colunas[0]], tripla[colunas[1]])] - {tripla[alvo]}
                s[list(outras)] = float("-inf")  # avaliação filtrada
                saida["previsões"] += 1
                saida["a própria entidade em 1º"] += int(s.argmax()) == tripla[propria]
                posicao = int((s > s[tripla[alvo]]).sum()) + 1
                saida["Hits@1"] += posicao <= 1
                saida["Hits@10"] += posicao <= 10
                if tripla[propria] != tripla[alvo]:
                    s[tripla[propria]] = float("-inf")
                posicao = int((s > s[tripla[alvo]]).sum()) + 1
                saida["Hits@1 sem a própria entidade"] += posicao <= 1
                saida["Hits@10 sem a própria entidade"] += posicao <= 10
    return saida


def main():
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    logging.getLogger("pykeen").setLevel(logging.ERROR)
    logging.getLogger("torch_max_mem").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", category=UserWarning)
    retreino = carregar("retreino", "01_retreino_kge.py")
    fabrica = TriplesFactory.from_labeled_triples(triples=retreino.ler_triplas(retreino.PASTA_XML))
    treino, validacao, teste = fabrica.split(list(retreino.DIVISAO), random_state=retreino.SEMENTE_DIVISAO)
    conhecidas = {"destino": collections.defaultdict(set), "origem": collections.defaultdict(set)}
    for parte in (treino, validacao, teste):
        for h, r, t in parte.mapped_triples.tolist():
            conhecidas["destino"][(h, r)].add(t)
            conhecidas["origem"][(r, t)].add(h)
    with open(os.path.join(RAIZ, "results", "experimento1_ampliado_resultados.json"), encoding="utf-8") as f:
        resumo = json.load(f)["resumo"]
    for nome in ("TransE", "RotatE"):
        c = resumo[nome]["configuracao"]
        modelo, _ = retreino.treinar(nome, resumo[nome]["dimensao"], c["perda"], c["negativos"], c["taxa"], 0, treino, validacao,
                                     retreino.MAX_EPOCAS)
        m = medir(modelo, teste.mapped_triples, conhecidas)
        total = m.pop("previsões")
        print(f"\n== {nome} (semente 0): {total} previsões no teste (origem e destino de {total // 2} ligações)")
        for chave, valor in m.items():
            print(f"   {chave:34s}{valor / total:7.1%}")


if __name__ == "__main__":
    main()
