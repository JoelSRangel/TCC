"""
Monta o grafo das anotações no Neo4j, gera os vetores do Node2Vec e faz a análise exploratória.

Uso: python main.py
"""
import glob
import os

from config import DATA_RAW_DIR, NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER
from src.analysis import EmbeddingAnalyzer
from src.database import Neo4jInjestor
from src.embeddings import GraphEmbeddingManager
from src.extractor import ClinicalTextExtractor
from src.graph_stats import GraphStatsAnalyzer
from src.visualizer import EmbeddingVisualizer


def main():
    xml_files = glob.glob(os.path.join(DATA_RAW_DIR, "*.xml"))
    if not xml_files:
        print(f"Nenhum arquivo XML encontrado em {DATA_RAW_DIR}")
        return

    extractor = ClinicalTextExtractor(xml_files)
    nodes = extractor.extract_tags()
    edges = extractor.extract_relations()
    print(f"{len(xml_files)} arquivos: {len(nodes)} nós e {len(edges)} arestas")

    try:
        db = Neo4jInjestor(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
        db.insert_clinical_data(nodes, edges)
        db.close()
        print("Grafo gravado no Neo4j")
    except Exception as e:
        print(f"Erro ao gravar no Neo4j: {e}")
        return

    try:
        embed_manager = GraphEmbeddingManager(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
        vectors = embed_manager.run_pipeline(embedding_dim=64)
        embed_manager.close()
        print(f"{len(vectors)} vetores gerados")
    except Exception as e:
        print(f"Erro ao gerar os vetores: {e}")
        return

    # nós sem aresta não têm caminhadas, e o vetor deles é só a inicialização
    try:
        stats_analyzer = GraphStatsAnalyzer(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
        isolated_ids = {n["id"] for n in stats_analyzer.get_isolated_nodes()}
        stats_analyzer.close()
    except Exception as e:
        print(f"Não foi possível consultar os nós isolados ({e}); nenhum será excluído")
        isolated_ids = set()
    connected_vectors = [v for v in vectors if v["id"] not in isolated_ids]
    print(f"{len(isolated_ids)} nós isolados excluídos; {len(connected_vectors)} vetores na análise")

    analyzer = EmbeddingAnalyzer(connected_vectors)
    for term in ("OSTEOMIELITE", "POI"):
        _, neighbors = analyzer.find_most_similar_by_text(term, top_n=3)
        print(f"Vizinhos de {term}: " + ", ".join(f"{n['text']} ({n['similarity']:.4f})" for n in neighbors))

    visualizer = EmbeddingVisualizer(connected_vectors)
    visualizer.generate_scatter_plot(
        target_terms=["OSTEOMIELITE", "NÃO ESPECIFICADA", "POI", "LAVAGEM", "CURETA"],
        output_filename="clusters_globais_semclinbr.png",
    )


if __name__ == "__main__":
    main()
