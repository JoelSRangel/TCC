from neo4j import GraphDatabase

GRAPH_NAME = "clinical_projection"


def projection_exists(session):
    names = session.run("CALL gds.graph.list() YIELD graphName RETURN graphName")
    return GRAPH_NAME in [record["graphName"] for record in names]


def create_projection(session):
    """Projeta o grafo na memória do GDS, sem direção, e devolve quantos nós e arestas ele tem."""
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
    return session.run(query, graph_name=GRAPH_NAME).single()


class GraphEmbeddingManager:
    """Gera os vetores das entidades com o Node2Vec do GDS."""

    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def run_pipeline(self, embedding_dim=64):
        with self.driver.session() as session:
            if projection_exists(session):
                session.run("CALL gds.graph.drop($graph_name) YIELD graphName", graph_name=GRAPH_NAME)
            projection = create_projection(session)
            print(f"Projeção no GDS: {projection['nodeCount']} nós e {projection['relationshipCount']} arestas")
            return self._execute_node2vec(session, embedding_dim)

    @staticmethod
    def _execute_node2vec(session, embedding_dim):
        query = """
        CALL gds.node2vec.stream($graph_name, {
          embeddingDimension: $dim,
          walkLength: 10,
          walksPerNode: 10
        })
        YIELD nodeId, embedding
        MATCH (n:Entidade) WHERE id(n) = nodeId
        RETURN n.id AS id, n.text AS text, n.tag_type AS tag, embedding AS vector
        """
        return [dict(record) for record in session.run(query, graph_name=GRAPH_NAME, dim=embedding_dim)]
