"""
Experimento 0b: agrupamento da fase inicial, com 10 épocas e os valores padrão do PyKEEN.

Treina TransE, ComplEx e RotatE no grafo inteiro (sementes 0 a 4) e mede Silhouette e Davies-Bouldin de duas formas: com
as categorias semânticas como grupos e com os grupos do K-means.

Saída: results/clustering_resultados.json

Uso (ambiente conda, com o Neo4j rodando): python experimentos/00b_agrupamento_preliminar.py
"""
import os
import sys

from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score

from comum import RAIZ, carregar, relativo, salvar_json

sys.path.insert(0, RAIZ)
from src.rag_embeddings import extrair_espaco_normalizado  # noqa: E402

SAIDA_JSON = os.path.join(RAIZ, "results", "clustering_resultados.json")
VALORES_K = (2, 3, 4, 5, 10, 15, 20, 25, 30)  # main() acrescenta o número de categorias do corpus

# Triplas, treino e resumo: os do experimento 0; categoria: a do experimento 3
predicao = carregar("00_predicao_preliminar.py")
agrupamento = carregar("03_agrupamento.py")


def ler_categorias():
    """A categoria de cada entidade."""
    linhas = predicao.consultar("MATCH (e:Entidade) RETURN e.id AS id, e.tag_type AS tag")
    return {l["id"]: agrupamento.categoria(l["tag"]) for l in linhas}


def medir(x, grupos):
    """Silhouette (cosseno, com amostra de 3 mil entidades) e Davies-Bouldin de uma divisão em grupos."""
    return (silhouette_score(x, grupos, metric="cosine", sample_size=3000, random_state=42),
            davies_bouldin_score(x, grupos))


def medir_kmeans(x, valores_k, semente):
    """{K: medidas} dos grupos do K-means."""
    medidas = {}
    for k in valores_k:
        grupos = KMeans(n_clusters=k, random_state=semente, n_init=10).fit_predict(x)
        silhouette, davies_bouldin = medir(x, grupos)
        medidas[k] = {"silhouette": silhouette, "davies_bouldin": davies_bouldin}
    return medidas


def avaliar(modelo, triplas, categorias, valores_k, semente):
    """Treina no grafo inteiro e mede os dois agrupamentos."""
    entidades, x = extrair_espaco_normalizado(predicao.treinar(modelo, triplas, triplas, semente))
    silhouette, davies_bouldin = medir(x, [categorias[e] for e in entidades])
    return {"modelo": modelo, "seed": semente, "silhouette_tag_type": silhouette,
            "davies_bouldin_tag_type": davies_bouldin, "kmeans": medir_kmeans(x, valores_k, semente)}


def resumir_modelo(modelo, execucoes, valores_k):
    """Média e desvio das sementes de um modelo e o K de maior Silhouette."""
    def medias(nome, valores):
        media, desvio = predicao.resumir(valores)
        return {f"{nome}_media": media, f"{nome}_desvio": desvio}

    por_k = {k: {**medias("silhouette", [e["kmeans"][k]["silhouette"] for e in execucoes]),
                 **medias("davies_bouldin", [e["kmeans"][k]["davies_bouldin"] for e in execucoes])} for k in valores_k}
    return {"Modelo": modelo, **medias("Silhouette", [e["silhouette_tag_type"] for e in execucoes]),
            **medias("DaviesBouldin", [e["davies_bouldin_tag_type"] for e in execucoes]),
            "kmeans_sweep": por_k, "kmeans_melhor_k": max(por_k, key=lambda k: por_k[k]["silhouette_media"])}


def main():
    triplas, categorias = predicao.ler_triplas(), ler_categorias()
    n_categorias = len(set(categorias.values()))
    valores_k = sorted({*VALORES_K, n_categorias})
    print(f"{triplas.num_triples} triplas, {n_categorias} categorias; K testados: {valores_k}")

    execucoes, resumo = [], []
    for modelo in predicao.MODELOS:
        do_modelo = []
        for semente in predicao.SEMENTES:
            e = avaliar(modelo, triplas, categorias, valores_k, semente)
            print(f"{modelo}, semente {semente}: Silhouette {e['silhouette_tag_type']:.4f},"
                  f" Davies-Bouldin {e['davies_bouldin_tag_type']:.4f}")
            do_modelo.append(e)
        execucoes += do_modelo
        resumo.append(resumir_modelo(modelo, do_modelo, valores_k))

    print(f"\nMédia ± desvio de {len(predicao.SEMENTES)} sementes")
    for linha in resumo:
        print(f"{linha['Modelo']:8s} Silhouette {linha['Silhouette_media']:.4f} ± {linha['Silhouette_desvio']:.4f} | "
              f"Davies-Bouldin {linha['DaviesBouldin_media']:.4f} ± {linha['DaviesBouldin_desvio']:.4f} | "
              f"K-means: maior Silhouette com K = {linha['kmeans_melhor_k']}")
    salvar_json({"seeds": predicao.SEMENTES, "k_values": valores_k, "tags_distintas": n_categorias,
                 "execucoes_individuais": execucoes, "resumo": resumo}, SAIDA_JSON)
    print(f"Salvo em {relativo(SAIDA_JSON)}")


if __name__ == "__main__":
    main()
