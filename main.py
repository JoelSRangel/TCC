"""
Monta o grafo das anotações no Neo4j, gera os vetores do Node2Vec e faz a análise exploratória.

Uso: python main.py
"""
import glob
import os
import sys

from neo4j.exceptions import DriverError, Neo4jError

from config import DATA_RAW_DIR, NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER
from src.analysis import EmbeddingAnalyzer
from src.database import Neo4jInjestor
from src.embeddings import GraphEmbeddingManager
from src.extractor import ClinicalTextExtractor
from src.graph_stats import GraphStatsAnalyzer
from src.visualizer import EmbeddingVisualizer


def save_graph(nodes, edges):
    db = Neo4jInjestor(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
    db.insert_clinical_data(nodes, edges)
    db.close()
    print("Grafo gravado no Neo4j")


def generate_vectors():
    """Os vetores das entidades com alguma aresta: sem aresta não há caminhadas, e o vetor é só a inicialização."""
    embed_manager = GraphEmbeddingManager(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
    vectors = embed_manager.run_pipeline(embedding_dim=64)
    embed_manager.close()
    print(f"{len(vectors)} vetores gerados")

    stats_analyzer = GraphStatsAnalyzer(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
    isolated_ids = {n["id"] for n in stats_analyzer.get_isolated_nodes()}
    stats_analyzer.close()
    connected = [v for v in vectors if v["id"] not in isolated_ids]
    print(f"{len(isolated_ids)} nós isolados excluídos; {len(connected)} vetores na análise")
    return connected


def explore(vectors):
    analyzer = EmbeddingAnalyzer(vectors)
    for term in ("OSTEOMIELITE", "POI"):
        _, neighbors = analyzer.find_most_similar_by_text(term, top_n=3)
        print(f"Vizinhos de {term}: " + ", ".join(f"{n['text']} ({n['similarity']:.4f})" for n in neighbors))
    EmbeddingVisualizer(vectors).generate_scatter_plot(
        target_terms=["OSTEOMIELITE", "NÃO ESPECIFICADA", "POI", "LAVAGEM", "CURETA"],
        output_filename="clusters_globais_semclinbr.png",
    )


def main():
    xml_files = glob.glob(os.path.join(DATA_RAW_DIR, "*.xml"))
    if not xml_files:
        sys.exit(f"Nenhum arquivo XML encontrado em {DATA_RAW_DIR}")
    extractor = ClinicalTextExtractor(xml_files)
    nodes, edges = extractor.extract_tags(), extractor.extract_relations()
    print(f"{len(xml_files)} arquivos: {len(nodes)} nós e {len(edges)} arestas")
    try:
        save_graph(nodes, edges)
        vectors = generate_vectors()
    except (DriverError, Neo4jError) as e:
        sys.exit(f"Erro no Neo4j: {e}")
    explore(vectors)


if __name__ == "__main__":
    main()
