from neo4j import GraphDatabase


class GraphEmbeddingManager:
    """Projeta o grafo na memória do GDS e gera os vetores com o Node2Vec."""

    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.graph_name = "clinical_projection"

    def close(self):
        self.driver.close()

    def run_pipeline(self, embedding_dim=64):
        with self.driver.session() as session:
            self._drop_projection_if_exists(session)
            self._create_graph_projection(session)
            embeddings = self._execute_node2vec(session, embedding_dim)

            return embeddings

    def _drop_projection_if_exists(self, session):
        check_query = "CALL gds.graph.list() YIELD graphName RETURN graphName"
        result = session.run(check_query)
        existing_graphs = [record["graphName"] for record in result]

        if self.graph_name in existing_graphs:
            session.run("CALL gds.graph.drop($graph_name) YIELD graphName", graph_name=self.graph_name)

    def _create_graph_projection(self, session):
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
        YIELD graphName, nodeCount, relationshipCount
        """
        result = session.run(query, graph_name=self.graph_name).single()
        print(f"Projeção no GDS: {result['nodeCount']} nós e {result['relationshipCount']} arestas")

    def _execute_node2vec(self, session, embedding_dim):
        query = """
        CALL gds.node2vec.stream($graph_name, {
          embeddingDimension: $dim,
          walkLength: 10,
          walksPerNode: 10
        })
        YIELD nodeId, embedding
        MATCH (n:Entidade) WHERE id(n) = nodeId
        RETURN n.id AS entity_id, n.text AS text, n.tag_type AS tag, embedding
        """
        result = session.run(query, graph_name=self.graph_name, dim=embedding_dim)

        embeddings_list = []
        for record in result:
            embeddings_list.append({
                "id": record["entity_id"],
                "text": record["text"],
                "tag": record["tag"],
                "vector": record["embedding"]
            })
        return embeddings_list
