import os
import xml.etree.ElementTree as ET


class ClinicalTextExtractor:
    """Lê os XMLs do SemClinBr e devolve os nós (conceitos) e as arestas do grafo."""

    def __init__(self, xml_files_list):
        self.xml_files = xml_files_list

    @staticmethod
    def _concept_key(text, tag_type):
        """Texto normalizado + categoria: o mesmo texto com categorias diferentes gera nós diferentes."""
        normalized_text = " ".join((text or "").strip().upper().split())
        return f"{normalized_text}|{tag_type}"

    def extract_tags(self):
        """Um nó por conceito, com o número de menções no corpus em 'ocorrencias'."""
        concepts = {}

        for file_path in self.xml_files:
            if not os.path.exists(file_path):
                continue

            try:
                tree = ET.parse(file_path)
                root = tree.getroot()

                for anno in root.findall('.//annotation'):
                    text = anno.get('text')
                    tag_type = anno.get('tag')
                    key = self._concept_key(text, tag_type)

                    if key not in concepts:
                        concepts[key] = {
                            "id": key,
                            "text": text,
                            "tag_type": tag_type,
                            "abbr": anno.get('abbr', ''),
                            "ocorrencias": 0
                        }
                    concepts[key]["ocorrencias"] += 1
            except ET.ParseError as e:
                print(f"Erro ao ler {file_path}: {e}")

        return list(concepts.values())

    def extract_relations(self):
        """Uma aresta por par de conceitos e tipo, com o número de vezes que a relação aparece em 'ocorrencias'."""
        edge_counts = {}

        for file_path in self.xml_files:
            if not os.path.exists(file_path):
                continue

            try:
                tree = ET.parse(file_path)
                root = tree.getroot()

                # as relações do XML usam os ids das anotações, que só valem dentro do arquivo
                local_id_to_key = {}
                for anno in root.findall('.//annotation'):
                    local_id_to_key[anno.get('id')] = self._concept_key(anno.get('text'), anno.get('tag'))

                for rel in root.findall('.//rel'):
                    source_key = local_id_to_key.get(rel.get('annotation1'))
                    target_key = local_id_to_key.get(rel.get('annotation2'))
                    rel_type = rel.get('reltype')

                    if not source_key or not target_key:
                        continue

                    edge_key = (source_key, target_key, rel_type)
                    edge_counts[edge_key] = edge_counts.get(edge_key, 0) + 1
            except ET.ParseError:
                continue

        return [
            {"source": source, "target": target, "rel_type": rel_type, "ocorrencias": count}
            for (source, target, rel_type), count in edge_counts.items()
        ]
