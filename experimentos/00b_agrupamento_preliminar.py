"""
Experimento 0b: agrupamento da fase inicial, com 10 épocas e os valores padrão do PyKEEN.

Treina TransE, ComplEx e RotatE no grafo inteiro (sementes 0 a 4) e mede Silhouette e Davies-Bouldin de duas formas: com as
categorias semânticas como grupos e com os grupos do K-means.

Saída: results/clustering_resultados.json

Uso (ambiente conda, com o Neo4j rodando): python experimentos/00b_agrupamento_preliminar.py
"""
import json
import os
import statistics
import sys

import numpy as np
import pandas as pd
from neo4j import GraphDatabase
from pykeen.pipeline import pipeline
from pykeen.triples import TriplesFactory
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
from config import NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
K_VALUES_BASE = [2, 3, 4, 5, 10, 15, 20, 25, 30]  # main() acrescenta o número de categorias do corpus
_TAG_MODIFIERS = {"Abbreviation", "Negation"}


def normalize_tag(raw_tag):
    """O tipo semântico principal: o primeiro que não é marcador de abreviação nem de negação."""
    parts = []
    for part in raw_tag.split("|"):
        if part not in parts:
            parts.append(part)

    substantive = [p for p in parts if p not in _TAG_MODIFIERS]
    if substantive:
        return substantive[0]
    return parts[0] if parts else raw_tag


def extract_triples_and_labels():
    """As triplas do grafo e a categoria de cada entidade."""
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    query_triples = """
    MATCH (h:Entidade)-[r:CONECTA_A]->(t:Entidade)
    WHERE r.tipo IS NOT NULL
    RETURN h.id AS head, r.tipo AS relation, t.id AS tail
    """

    query_labels = """
    MATCH (e:Entidade)
    RETURN e.id AS id, e.tag_type AS tag
    """

    with driver.session() as session:
        res_triples = session.run(query_triples)
        df_triples = pd.DataFrame([dict(r) for r in res_triples])

        res_labels = session.run(query_labels)
        df_labels = pd.DataFrame([dict(r) for r in res_labels])

    driver.close()

    if df_triples.empty or df_labels.empty:
        raise ValueError("Nenhuma tripla ou categoria no Neo4j: rode main.py antes.")

    df_triples = df_triples.astype(str)
    df_labels['id'] = df_labels['id'].astype(str)
    df_labels['tag'] = df_labels['tag'].astype(str).apply(normalize_tag)

    label_dict = dict(zip(df_labels['id'], df_labels['tag']))
    return df_triples, label_dict


def count_valid_tags(label_dict):
    tags = {t for t in label_dict.values() if t not in ("Unknown", "None")}
    return len(tags)


def extract_normalized_space(model_result, label_dict):
    """Os vetores das entidades com categoria (comprimento 1; partes real e imaginária concatenadas) e as categorias."""
    model = model_result.model
    triples_factory = model_result.training

    entity_representations = model.entity_representations[0]
    raw_embeddings = entity_representations().cpu().detach().numpy()

    if np.iscomplexobj(raw_embeddings) or 'complex' in str(raw_embeddings.dtype):
        vector_matrix = np.concatenate([raw_embeddings.real, raw_embeddings.imag], axis=1)
    else:
        vector_matrix = raw_embeddings

    ordered_tags = []
    valid_indices = []

    for entity_label, entity_id in triples_factory.entity_to_id.items():
        tag = label_dict.get(entity_label, "Unknown")
        if tag != "Unknown" and tag != "None":
            ordered_tags.append(tag)
            valid_indices.append(entity_id)

    X = vector_matrix[valid_indices]
    y = np.array(ordered_tags)

    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    X_normalizado = X / norms

    return X_normalizado, y


def tag_type_metrics(X_normalizado, y):
    """Silhouette e Davies-Bouldin com as categorias do corpus como grupos."""
    if len(set(y)) > 1:
        sil = silhouette_score(X_normalizado, y, metric='cosine', sample_size=3000, random_state=42)
        db = davies_bouldin_score(X_normalizado, y)
        return sil, db
    return 0.0, 0.0


def kmeans_sweep(X_normalizado, k_values, seed):
    """Silhouette e Davies-Bouldin dos grupos do K-means, para cada K."""
    n_samples = X_normalizado.shape[0]
    results = {}
    for k in k_values:
        if k < 2 or k >= n_samples:
            continue
        kmeans = KMeans(n_clusters=k, random_state=seed, n_init=10)
        labels_pred = kmeans.fit_predict(X_normalizado)
        if len(set(labels_pred)) < 2:
            continue
        sil = silhouette_score(X_normalizado, labels_pred, metric='cosine', sample_size=3000, random_state=42)
        db = davies_bouldin_score(X_normalizado, labels_pred)
        results[k] = {'silhouette': sil, 'davies_bouldin': db}
    return results


def run_single(model_name, triples_factory, label_dict, k_values, seed):
    result = pipeline(
        training=triples_factory,
        testing=triples_factory,
        model=model_name,
        model_kwargs=dict(embedding_dim=64),
        training_kwargs=dict(num_epochs=10, batch_size=256),
        random_seed=seed,
        device='cpu',
    )
    X_normalizado, y = extract_normalized_space(result, label_dict)
    sil_tag, db_tag = tag_type_metrics(X_normalizado, y)
    kmeans_results = kmeans_sweep(X_normalizado, k_values, seed)
    return sil_tag, db_tag, kmeans_results


def summarize(values):
    mean = statistics.fmean(values)
    std = statistics.pstdev(values) if len(values) > 1 else 0.0
    return mean, std


def main():
    df_triples, label_dict = extract_triples_and_labels()
    triples_factory = TriplesFactory.from_labeled_triples(
        triples=df_triples[['head', 'relation', 'tail']].values
    )

    n_tags = count_valid_tags(label_dict)
    K_VALUES = sorted(set(K_VALUES_BASE + [n_tags]))
    print(f"{len(df_triples)} triplas, {n_tags} categorias; K testados: {K_VALUES}")

    raw_runs = []
    summary_table = []

    for model_name in ('TransE', 'ComplEx', 'RotatE'):
        sils, dbs = [], []
        kmeans_per_k = {k: {'silhouette': [], 'davies_bouldin': []} for k in K_VALUES}

        for seed in SEEDS:
            sil, db, kmeans_results = run_single(model_name, triples_factory, label_dict, K_VALUES, seed)
            print(f"{model_name}, semente {seed}: Silhouette {sil:.4f}, Davies-Bouldin {db:.4f}")

            sils.append(sil)
            dbs.append(db)
            raw_runs.append({
                'modelo': model_name, 'seed': seed,
                'silhouette_tag_type': sil, 'davies_bouldin_tag_type': db,
                'kmeans': kmeans_results,
            })
            for k, metrics_k in kmeans_results.items():
                kmeans_per_k[k]['silhouette'].append(metrics_k['silhouette'])
                kmeans_per_k[k]['davies_bouldin'].append(metrics_k['davies_bouldin'])

        sil_mean, sil_std = summarize(sils)
        db_mean, db_std = summarize(dbs)

        kmeans_summary = {}
        for k in K_VALUES:
            sil_vals = kmeans_per_k[k]['silhouette']
            db_vals = kmeans_per_k[k]['davies_bouldin']
            if not sil_vals:
                continue
            s_mean, s_std = summarize(sil_vals)
            d_mean, d_std = summarize(db_vals)
            kmeans_summary[k] = {
                'silhouette_media': s_mean, 'silhouette_desvio': s_std,
                'davies_bouldin_media': d_mean, 'davies_bouldin_desvio': d_std,
            }

        melhor_k = max(kmeans_summary, key=lambda k: kmeans_summary[k]['silhouette_media']) if kmeans_summary else None

        summary_table.append({
            'Modelo': model_name,
            'Silhouette_media': sil_mean, 'Silhouette_desvio': sil_std,
            'DaviesBouldin_media': db_mean, 'DaviesBouldin_desvio': db_std,
            'kmeans_sweep': kmeans_summary,
            'kmeans_melhor_k': melhor_k,
        })

    print(f"\nMédia ± desvio de {len(SEEDS)} sementes")
    for row in summary_table:
        print(f"{row['Modelo']:8s} Silhouette {row['Silhouette_media']:.4f} ± {row['Silhouette_desvio']:.4f} | "
              f"Davies-Bouldin {row['DaviesBouldin_media']:.4f} ± {row['DaviesBouldin_desvio']:.4f} | "
              f"K-means: maior Silhouette com K = {row['kmeans_melhor_k']}")

    output_path = os.path.join(RAIZ, "results", "clustering_resultados.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"seeds": SEEDS, "k_values": K_VALUES, "tags_distintas": n_tags,
                   "execucoes_individuais": raw_runs, "resumo": summary_table},
                  f, ensure_ascii=False, indent=2)
    print(f"Salvo em {os.path.relpath(output_path, RAIZ)}")


if __name__ == "__main__":
    main()
