"""
Experimento 0: predição de links da fase inicial, com 10 épocas e os valores padrão do PyKEEN.

Lê as triplas do Neo4j, divide em treino e teste (80/20, semente 42) e treina TransE, ComplEx e RotatE com as sementes 0 a 4.

Saída: results/link_prediction_resultados.json

Uso (ambiente conda, com o Neo4j rodando): python experimentos/00_predicao_preliminar.py
"""
import json
import os
import statistics
import sys

import pandas as pd
from neo4j import GraphDatabase
from pykeen.pipeline import pipeline
from pykeen.triples import TriplesFactory

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
from config import NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]


def extract_clean_triples():
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    query = """
    MATCH (h:Entidade)-[r:CONECTA_A]->(t:Entidade)
    WHERE r.tipo IS NOT NULL
    RETURN h.id AS head, r.tipo AS relation, t.id AS tail
    """

    with driver.session() as session:
        result = session.run(query)
        df = pd.DataFrame([dict(record) for record in result])

    driver.close()

    if df.empty:
        raise ValueError("Nenhuma tripla no Neo4j: rode main.py antes.")

    df['head'] = df['head'].astype(str)
    df['relation'] = df['relation'].astype(str)
    df['tail'] = df['tail'].astype(str)
    return df


def get_clean_metrics(metric_results):
    """MRR e Hits@1, 3 e 10 na variante 'both.realistic' do PyKEEN."""
    flat = metric_results.to_flat_dict()
    mrr, h1, h3, h10 = 0.0, 0.0, 0.0, 0.0

    for k, v in flat.items():
        parts = k.lower().split('.')
        if 'both' not in parts or 'realistic' not in parts:
            continue
        metric_name = parts[-1]  # nome exato: 'hits_at_1' também está contido em 'hits_at_10'
        if metric_name in ('inverse_harmonic_mean_rank', 'mrr'):
            mrr = v
        elif metric_name == 'hits_at_1':
            h1 = v
        elif metric_name == 'hits_at_3':
            h3 = v
        elif metric_name == 'hits_at_10':
            h10 = v

    return mrr, h1, h3, h10


def run_single(model_name, training_factory, testing_factory, seed):
    result = pipeline(
        training=training_factory,
        testing=testing_factory,
        model=model_name,
        model_kwargs=dict(embedding_dim=64),
        training_kwargs=dict(num_epochs=10, batch_size=256),
        evaluation_kwargs=dict(batch_size=256),
        random_seed=seed,
        device='cpu',
    )
    return get_clean_metrics(result.metric_results)


def summarize(values):
    mean = statistics.fmean(values)
    std = statistics.pstdev(values) if len(values) > 1 else 0.0
    return mean, std


def main():
    df = extract_clean_triples()
    triples_factory = TriplesFactory.from_labeled_triples(
        triples=df[['head', 'relation', 'tail']].values
    )
    training_factory, testing_factory = triples_factory.split([0.8, 0.2], random_state=42)
    print(f"{len(df)} triplas: {training_factory.num_triples} de treino e {testing_factory.num_triples} de teste")

    raw_runs = []
    summary_table = []

    for model_name in ('TransE', 'ComplEx', 'RotatE'):
        mrrs, h1s, h3s, h10s = [], [], [], []
        for seed in SEEDS:
            mrr, h1, h3, h10 = run_single(model_name, training_factory, testing_factory, seed)
            print(f"{model_name}, semente {seed}: MRR {mrr:.4f}, Hits@1 {h1:.4f}, Hits@3 {h3:.4f}, Hits@10 {h10:.4f}")
            mrrs.append(mrr)
            h1s.append(h1)
            h3s.append(h3)
            h10s.append(h10)
            raw_runs.append({
                'modelo': model_name, 'seed': seed,
                'mrr': mrr, 'hits_at_1': h1, 'hits_at_3': h3, 'hits_at_10': h10,
            })

        mrr_mean, mrr_std = summarize(mrrs)
        h1_mean, h1_std = summarize(h1s)
        h3_mean, h3_std = summarize(h3s)
        h10_mean, h10_std = summarize(h10s)
        summary_table.append({
            'Modelo': model_name,
            'MRR_media': mrr_mean, 'MRR_desvio': mrr_std,
            'Hits@1_media': h1_mean, 'Hits@1_desvio': h1_std,
            'Hits@3_media': h3_mean, 'Hits@3_desvio': h3_std,
            'Hits@10_media': h10_mean, 'Hits@10_desvio': h10_std,
        })

    print(f"\nMédia ± desvio de {len(SEEDS)} sementes")
    for row in summary_table:
        print(f"{row['Modelo']:8s} " + " | ".join(
            f"{m} {row[m + '_media']:.4f} ± {row[m + '_desvio']:.4f}" for m in ('MRR', 'Hits@1', 'Hits@3', 'Hits@10')))

    output_path = os.path.join(RAIZ, "results", "link_prediction_resultados.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"seeds": SEEDS, "execucoes_individuais": raw_runs, "resumo": summary_table},
                  f, ensure_ascii=False, indent=2)
    print(f"Salvo em {os.path.relpath(output_path, RAIZ)}")


if __name__ == "__main__":
    main()
