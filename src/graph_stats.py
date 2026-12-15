"""
Estatísticas estruturais do grafo no Neo4j: componentes conexos, nós isolados e distribuição de grau.

Uso: python -m src.graph_stats    (grava results/estatisticas_grafo.json)
"""
import json
import os

import numpy as np
from neo4j import GraphDatabase

from config import NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER

LABELS = {
    "total_nos": "Total de nós (conceitos únicos)",
    "total_arestas": "Total de arestas",
    "nos_isolados": "Nós isolados (sem nenhuma relação)",
    "num_componentes_conexos": "Número de componentes conexos",
    "tamanho_maior_componente": "Tamanho do maior componente conexo",
    "pct_nos_no_maior_componente": "% dos nós dentro do maior componente",
    "grau_medio": "Grau médio",
    "grau_mediano": "Grau mediano",
    "grau_min": "Grau mínimo",
    "grau_max": "Grau máximo",
    "grau_desvio_padrao": "Desvio padrão do grau",
}


class GraphStatsAnalyzer:
    """Calcula as estatísticas com o GDS, tratando o grafo como não direcionado."""

    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.graph_name = "clinical_projection"

    def close(self):
        self.driver.close()

    def get_isolated_nodes(self):
        """Os nós sem nenhuma relação (id, text, tag_type)."""
        query = """
        MATCH (n:Entidade)
        WHERE NOT (n)--()
        RETURN n.id AS id, n.text AS text, n.tag_type AS tag_type
        """
        with self.driver.session() as session:
            return [dict(record) for record in session.run(query)]

    def compute_stats(self):
        with self.driver.session() as session:
            self._ensure_projection(session)

            stats = {}
            stats["total_nos"] = self._count_nodes(session)
            stats["total_arestas"] = self._count_relationships(session)
            stats["nos_isolados"] = self._count_isolated_nodes(session)
            stats.update(self._weakly_connected_components(session))
            stats.update(self._degree_distribution(session))
            return stats

    def _ensure_projection(self, session):
        """Reaproveita a projeção criada por main.py ou cria outra igual."""
        existing = [
            record["graphName"]
            for record in session.run("CALL gds.graph.list() YIELD graphName RETURN graphName")
        ]

        if self.graph_name in existing:
            return

        query = """
        CALL gds.graph.project(
          $graph_name,
          'Entidade',
          {
            CONECTA_A: {
              type: 'CONECTA_A',
              orientation: 'UNDIRECTED'
            }
          }
        )
        """
        session.run(query, graph_name=self.graph_name)

    def _count_nodes(self, session):
        return session.run("MATCH (n:Entidade) RETURN count(n) AS total").single()["total"]

    def _count_relationships(self, session):
        return session.run("MATCH ()-[r:CONECTA_A]->() RETURN count(r) AS total").single()["total"]

    def _count_isolated_nodes(self, session):
        query = "MATCH (n:Entidade) WHERE NOT (n)--() RETURN count(n) AS total"
        return session.run(query).single()["total"]

    def _weakly_connected_components(self, session):
        query = """
        CALL gds.wcc.stream($graph_name)
        YIELD nodeId, componentId
        RETURN componentId, count(*) AS tamanho
        ORDER BY tamanho DESC
        """
        result = session.run(query, graph_name=self.graph_name)
        tamanhos = [record["tamanho"] for record in result]

        if not tamanhos:
            return {"num_componentes_conexos": 0, "tamanho_maior_componente": 0, "pct_nos_no_maior_componente": 0.0}

        total_nos = sum(tamanhos)
        return {
            "num_componentes_conexos": len(tamanhos),
            "tamanho_maior_componente": tamanhos[0],
            "pct_nos_no_maior_componente": round(100 * tamanhos[0] / total_nos, 2),
        }

    def _degree_distribution(self, session):
        query = """
        CALL gds.degree.stream($graph_name)
        YIELD nodeId, score
        RETURN score AS grau
        """
        result = session.run(query, graph_name=self.graph_name)
        graus = np.array([record["grau"] for record in result], dtype=float)

        if graus.size == 0:
            return {"grau_medio": 0.0, "grau_mediano": 0.0, "grau_min": 0.0, "grau_max": 0.0, "grau_desvio_padrao": 0.0}

        return {
            "grau_medio": round(float(np.mean(graus)), 3),
            "grau_mediano": float(np.median(graus)),
            "grau_min": float(np.min(graus)),
            "grau_max": float(np.max(graus)),
            "grau_desvio_padrao": round(float(np.std(graus)), 3),
        }


def main():
    analyzer = GraphStatsAnalyzer(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
    try:
        stats = analyzer.compute_stats()
    finally:
        analyzer.close()

    for chave, valor in stats.items():
        print(f"{LABELS.get(chave, chave)}: {valor}")

    os.makedirs("results", exist_ok=True)
    output_path = os.path.join("results", "estatisticas_grafo.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"Salvo em {output_path}")


if __name__ == "__main__":
    main()
