"""
Treina o RotatE no grafo inteiro e salva os vetores usados pelo protótipo de RAG.

Saídas: results/rag_embeddings.npz e results/rag_entity_metadata.json

Uso (com o Neo4j rodando): python -m src.rag_embeddings
"""
import json
import os

import numpy as np
import pandas as pd
from neo4j import GraphDatabase
from pykeen.pipeline import pipeline
from pykeen.triples import TriplesFactory

from config import NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER

MODELO = "RotatE"
SEED = 0
OUTPUT_DIR = "results"
EMBEDDINGS_PATH = os.path.join(OUTPUT_DIR, "rag_embeddings.npz")
METADATA_PATH = os.path.join(OUTPUT_DIR, "rag_entity_metadata.json")


def extrair_triplas_e_metadados():
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    query_triplas = """
    MATCH (h:Entidade)-[r:CONECTA_A]->(t:Entidade)
    WHERE r.tipo IS NOT NULL
    RETURN h.id AS head, r.tipo AS relation, t.id AS tail
    """
    query_metadados = """
    MATCH (e:Entidade)
    RETURN e.id AS id, e.text AS text, e.tag_type AS tag_type,
           e.ocorrencias AS ocorrencias
    """

    with driver.session() as session:
        df_triplas = pd.DataFrame([dict(r) for r in session.run(query_triplas)])
        df_metadados = pd.DataFrame([dict(r) for r in session.run(query_metadados)])

    driver.close()

    if df_triplas.empty:
        raise ValueError("Nenhuma tripla no Neo4j: rode main.py antes.")

    df_triplas = df_triplas.astype(str)
    df_metadados["id"] = df_metadados["id"].astype(str)
    return df_triplas, df_metadados


def treinar_rotate(df_triplas):
    triples_factory = TriplesFactory.from_labeled_triples(
        triples=df_triplas[["head", "relation", "tail"]].values
    )
    result = pipeline(
        training=triples_factory,
        testing=triples_factory,
        model=MODELO,
        model_kwargs=dict(embedding_dim=64),
        training_kwargs=dict(num_epochs=10, batch_size=256),
        random_seed=SEED,
        device="cpu",
    )
    return result


def extrair_espaco_normalizado(result):
    """Os ids das entidades e a matriz dos vetores (partes real e imaginária concatenadas, comprimento 1)."""
    model = result.model
    triples_factory = result.training

    raw_embeddings = model.entity_representations[0]().cpu().detach().numpy()
    if np.iscomplexobj(raw_embeddings):
        vector_matrix = np.concatenate([raw_embeddings.real, raw_embeddings.imag], axis=1)
    else:
        vector_matrix = raw_embeddings

    norms = np.linalg.norm(vector_matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vector_matrix = vector_matrix / norms

    id_to_index = triples_factory.entity_to_id
    ids_ordenados = [None] * len(id_to_index)
    for entity_label, idx in id_to_index.items():
        ids_ordenados[idx] = entity_label

    return np.array(ids_ordenados), vector_matrix


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df_triplas, df_metadados = extrair_triplas_e_metadados()
    print(f"Treinando o {MODELO} em {len(df_triplas)} triplas")
    result = treinar_rotate(df_triplas)
    ids_ordenados, matriz_embeddings = extrair_espaco_normalizado(result)

    np.savez_compressed(EMBEDDINGS_PATH, ids=ids_ordenados, embeddings=matriz_embeddings)
    print(f"{matriz_embeddings.shape[0]} vetores de {matriz_embeddings.shape[1]} valores em {EMBEDDINGS_PATH}")

    metadados_dict = {
        row["id"]: {
            "text": row["text"],
            "tag_type": row["tag_type"],
            "ocorrencias": int(row["ocorrencias"]) if pd.notna(row["ocorrencias"]) else None,
        }
        for _, row in df_metadados.iterrows()
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadados_dict, f, ensure_ascii=False, indent=2)
    print(f"{len(metadados_dict)} entidades em {METADATA_PATH}")


if __name__ == "__main__":
    main()
