from neo4j import GraphDatabase


class Neo4jInjestor:
    """Grava os nós e as arestas no Neo4j. Rodar de novo atualiza as propriedades, sem duplicar nada."""

    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def insert_clinical_data(self, nodes, edges):
        with self.driver.session() as session:
            session.execute_write(self._create_nodes_tx, nodes)
            session.execute_write(self._create_edges_tx, edges)

    @staticmethod
    def _create_nodes_tx(tx, nodes):
        query = """
        UNWIND $nodes AS node
        MERGE (e:Entidade {id: node.id})
        SET e.text = node.text,
            e.tag_type = node.tag_type,
            e.abbr = node.abbr,
            e.ocorrencias = node.ocorrencias
        """
        tx.run(query, nodes=nodes)

    @staticmethod
    def _create_edges_tx(tx, edges):
        query = """
        UNWIND $edges AS edge
        MATCH (source:Entidade {id: edge.source})
        MATCH (target:Entidade {id: edge.target})
        MERGE (source)-[r:CONECTA_A {tipo: edge.rel_type}]->(target)
        SET r.ocorrencias = edge.ocorrencias
        """
        tx.run(query, edges=edges)
