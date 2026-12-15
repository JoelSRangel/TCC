import json
import os

import numpy as np
from neo4j import GraphDatabase

from config import NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER

EMBEDDINGS_PATH = os.path.join("results", "rag_embeddings.npz")
METADATA_PATH = os.path.join("results", "rag_entity_metadata.json")
SIMILARIDADE_MINIMA = 0.5


class GraphRAGRetriever:
    """Busca no grafo o contexto de uma pergunta: relações diretas e conceitos de vetor parecido."""

    def __init__(self):
        if not os.path.exists(EMBEDDINGS_PATH) or not os.path.exists(METADATA_PATH):
            raise FileNotFoundError(
                f"Vetores não encontrados em '{os.path.dirname(EMBEDDINGS_PATH)}'. "
                "Rode 'python -m src.rag_embeddings' antes."
            )

        dados = np.load(EMBEDDINGS_PATH, allow_pickle=True)
        self.ids = dados["ids"]
        self.embeddings = dados["embeddings"]
        self.id_to_index = {entity_id: i for i, entity_id in enumerate(self.ids)}

        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        self.driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    def close(self):
        self.driver.close()

    def encontrar_entidades_mencionadas(self, pergunta, max_entidades=3):
        """Entidades cujo texto aparece na pergunta, dos textos mais longos para os mais curtos."""
        pergunta_normalizada = pergunta.upper()
        candidatos = []
        for entity_id, meta in self.metadata.items():
            texto = (meta.get("text") or "").upper().strip()
            if texto and len(texto) >= 4 and texto in pergunta_normalizada:
                candidatos.append((entity_id, texto))

        candidatos.sort(key=lambda par: len(par[1]), reverse=True)

        selecionados = []
        cobertos = []
        for entity_id, texto in candidatos:
            if any(texto in outro for outro in cobertos):
                continue
            selecionados.append(entity_id)
            cobertos.append(texto)
            if len(selecionados) >= max_entidades:
                break
        return selecionados

    def vizinhos_diretos(self, entity_id, limite=5):
        """Relações da entidade no grafo, nos dois sentidos."""
        query = """
        MATCH (e:Entidade {id: $id})-[r:CONECTA_A]-(vizinho:Entidade)
        RETURN vizinho.id AS id, vizinho.text AS text, vizinho.tag_type AS tag_type,
               r.tipo AS relacao, startNode(r) = e AS saindo
        LIMIT $limite
        """
        with self.driver.session() as session:
            registros = list(session.run(query, id=entity_id, limite=limite))
        return [dict(r) for r in registros]

    def vizinhos_semanticos(self, entity_id, top_k=5, similaridade_minima=SIMILARIDADE_MINIMA):
        """Entidades de vetor mais parecido (cosseno), com similaridade de pelo menos similaridade_minima."""
        if entity_id not in self.id_to_index:
            return []
        idx = self.id_to_index[entity_id]
        vetor = self.embeddings[idx]
        similaridades = self.embeddings @ vetor
        ordem = np.argsort(-similaridades)

        resultados = []
        for i in ordem:
            candidato_id = self.ids[i]
            if candidato_id == entity_id:
                continue
            sim = float(similaridades[i])
            if sim < similaridade_minima:
                break
            meta = self.metadata.get(candidato_id, {})
            resultados.append({
                "id": candidato_id,
                "text": meta.get("text"),
                "tag_type": meta.get("tag_type"),
                "similaridade": sim,
            })
            if len(resultados) >= top_k:
                break
        return resultados

    def montar_contexto(self, pergunta, max_entidades=3, vizinhos_diretos_por_entidade=5,
                         vizinhos_semanticos_por_entidade=5, similaridade_minima=SIMILARIDADE_MINIMA):
        """O texto do contexto para o modelo de linguagem e os detalhes do que foi encontrado, para a interface."""
        entidades = self.encontrar_entidades_mencionadas(pergunta, max_entidades=max_entidades)

        linhas_contexto = []
        detalhes = {"entidades_reconhecidas": [], "vizinhos_diretos": {}, "vizinhos_semanticos": {}}

        for entity_id in entidades:
            meta = self.metadata.get(entity_id, {})
            texto_entidade = meta.get("text", entity_id)
            detalhes["entidades_reconhecidas"].append({"id": entity_id, **meta})

            diretos = self.vizinhos_diretos(entity_id, limite=vizinhos_diretos_por_entidade)
            detalhes["vizinhos_diretos"][entity_id] = diretos
            for v in diretos:
                if v["saindo"]:
                    linhas_contexto.append(f"{texto_entidade} --[{v['relacao']}]--> {v['text']} ({v['tag_type']})")
                else:
                    linhas_contexto.append(f"{v['text']} ({v['tag_type']}) --[{v['relacao']}]--> {texto_entidade}")

            semanticos = self.vizinhos_semanticos(
                entity_id, top_k=vizinhos_semanticos_por_entidade, similaridade_minima=similaridade_minima
            )
            detalhes["vizinhos_semanticos"][entity_id] = semanticos
            for v in semanticos:
                linhas_contexto.append(
                    f"{texto_entidade} e semanticamente proximo de {v['text']} ({v['tag_type']}) "
                    f"no espaco de embeddings [similaridade={v['similaridade']:.2f}]"
                )

        contexto_texto = "\n".join(linhas_contexto)
        return contexto_texto, detalhes
