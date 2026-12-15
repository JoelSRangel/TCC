"""
Resultados da fase inicial (10 épocas, valores padrão do PyKEEN) citados no texto para comparação.

Lê as saídas de experimentos/00_predicao_preliminar.py, experimentos/00b_agrupamento_preliminar.py e
src/rag_embeddings.py.

Uso (ambiente conda): python analises/resultados_preliminares.py
"""
import json
import os
import random
import statistics
import sys

import numpy as np

from corpus import RAIZ

RESULTS = os.path.join(RAIZ, "results")
AMOSTRA = 300


def ler(nome):
    with open(os.path.join(RESULTS, nome), encoding="utf-8") as f:
        return json.load(f)


def n(valor, casas):
    return f"{valor:.{casas}f}".replace(".", ",")


def mais_ou_menos(linha, medida):
    return f"{n(linha[medida + '_media'], 4)} ± {n(linha[medida + '_desvio'], 4)}"


def vizinho_mais_proximo(vetores, semente):
    """Similaridade de cosseno de cada entidade da amostra com a mais parecida (vetores de comprimento 1)."""
    amostra = random.Random(semente).sample(range(len(vetores)), AMOSTRA)
    similaridades = vetores[amostra] @ vetores.T
    similaridades[np.arange(AMOSTRA), amostra] = -np.inf
    return similaridades.max(axis=1)


def main():
    sys.stdout.reconfigure(encoding="utf-8")

    print("1. Predição de links  [texto: MRR 0,0048 no TransE, 0,0013 no ComplEx e 0,0357 no RotatE]")
    for linha in ler("link_prediction_resultados.json")["resumo"]:
        print(f"   {linha['Modelo']:8s} MRR {mais_ou_menos(linha, 'MRR')} | Hits@10 {mais_ou_menos(linha, 'Hits@10')}")

    print("\n2. Separação das categorias  [texto: Silhouette de -0,21 no TransE]")
    for linha in ler("clustering_resultados.json")["resumo"]:
        print(f"   {linha['Modelo']:8s} Silhouette {mais_ou_menos(linha, 'Silhouette')}"
              f" | Davies-Bouldin {mais_ou_menos(linha, 'DaviesBouldin')}")

    print(f"\n3. Vizinho mais próximo nos vetores do RotatE, {AMOSTRA} entidades  [texto: mediana 0,328]")
    vetores = np.load(os.path.join(RESULTS, "rag_embeddings.npz"), allow_pickle=True)["embeddings"].astype(np.float64)
    aleatorios = np.random.default_rng(1).normal(size=vetores.shape)
    aleatorios /= np.linalg.norm(aleatorios, axis=1, keepdims=True)
    print(f"   RotatE: {n(statistics.median(vizinho_mais_proximo(vetores, 0)), 3)}")
    print(f"   vetores ao acaso do mesmo tamanho: {n(statistics.median(vizinho_mais_proximo(aleatorios, 1)), 3)}")


if __name__ == "__main__":
    main()
