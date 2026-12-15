"""
Experimento 0: predição de links da fase inicial, com 10 épocas e os valores padrão do PyKEEN.

Lê as triplas do Neo4j, divide em treino e teste (80/20, semente 42) e treina TransE, ComplEx e RotatE com as sementes 0
a 4.

Saída: results/link_prediction_resultados.json

Uso (ambiente conda, com o Neo4j rodando): python experimentos/00_predicao_preliminar.py
"""
import os
import statistics
import sys

import numpy as np
from neo4j import GraphDatabase
from pykeen.pipeline import pipeline
from pykeen.triples import TriplesFactory

from comum import RAIZ, relativo, salvar_json

sys.path.insert(0, RAIZ)
from config import NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER  # noqa: E402

SAIDA_JSON = os.path.join(RAIZ, "results", "link_prediction_resultados.json")
MODELOS = ("TransE", "ComplEx", "RotatE")
SEMENTES = (0, 1, 2, 3, 4)
TREINO = {"num_epochs": 10, "batch_size": 256}
# no JSON: (nome no texto, nome no PyKEEN)
METRICAS = {"mrr": ("MRR", "inverse_harmonic_mean_rank"), "hits_at_1": ("Hits@1", "hits_at_1"),
            "hits_at_3": ("Hits@3", "hits_at_3"), "hits_at_10": ("Hits@10", "hits_at_10")}


def consultar(consulta):
    """As linhas da resposta do Neo4j, como dicionários."""
    with GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD)) as driver, driver.session() as sessao:
        return [dict(linha) for linha in sessao.run(consulta)]


def ler_triplas():
    linhas = consultar("""
        MATCH (h:Entidade)-[r:CONECTA_A]->(t:Entidade)
        WHERE r.tipo IS NOT NULL
        RETURN h.id AS head, r.tipo AS relation, t.id AS tail
    """)
    if not linhas:
        raise ValueError("Nenhuma tripla no Neo4j: rode main.py antes.")
    return TriplesFactory.from_labeled_triples(
        triples=np.array([[l["head"], l["relation"], l["tail"]] for l in linhas], dtype=str))


def treinar(modelo, treino, teste, semente):
    """O resultado do PyKEEN com 64 valores por entidade; nos modelos complexos, 64 números complexos."""
    return pipeline(training=treino, testing=teste, model=modelo, model_kwargs={"embedding_dim": 64},
                    training_kwargs=TREINO, random_seed=semente, device="cpu")


def resumir(valores):
    """Média e desvio padrão."""
    return statistics.fmean(valores), statistics.pstdev(valores)


def main():
    triplas = ler_triplas()
    treino, teste = triplas.split([0.8, 0.2], random_state=42)
    print(f"{triplas.num_triples} triplas: {treino.num_triples} de treino e {teste.num_triples} de teste")

    execucoes, resumo = [], []
    for modelo in MODELOS:
        do_modelo = []
        for semente in SEMENTES:
            medidas = treinar(modelo, treino, teste, semente).metric_results.to_flat_dict()
            do_modelo.append({k: medidas[f"both.realistic.{no_pykeen}"] for k, (_, no_pykeen) in METRICAS.items()})
            print(f"{modelo}, semente {semente}: "
                  + ", ".join(f"{nome} {do_modelo[-1][k]:.4f}" for k, (nome, _) in METRICAS.items()))
        execucoes += [{"modelo": modelo, "seed": semente, **m} for semente, m in zip(SEMENTES, do_modelo)]
        linha = {"Modelo": modelo}
        for k, (nome, _) in METRICAS.items():
            linha[f"{nome}_media"], linha[f"{nome}_desvio"] = resumir([m[k] for m in do_modelo])
        resumo.append(linha)

    print(f"\nMédia ± desvio de {len(SEMENTES)} sementes")
    for linha in resumo:
        medidas = [f"{nome} {linha[f'{nome}_media']:.4f} ± {linha[f'{nome}_desvio']:.4f}"
                   for nome, _ in METRICAS.values()]
        print(f"{linha['Modelo']:8s} " + " | ".join(medidas))
    salvar_json({"seeds": SEMENTES, "execucoes_individuais": execucoes, "resumo": resumo}, SAIDA_JSON)
    print(f"Salvo em {relativo(SAIDA_JSON)}")


if __name__ == "__main__":
    main()
