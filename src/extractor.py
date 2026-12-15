import xml.etree.ElementTree as ET


class ClinicalTextExtractor:
    """Lê os XMLs do SemClinBr e devolve os nós (conceitos) e as arestas do grafo."""

    def __init__(self, xml_files):
        self.roots = list(self._parse(xml_files))

    @staticmethod
    def _parse(xml_files):
        """A raiz de cada XML; um arquivo mal formado é avisado e pulado."""
        for file_path in xml_files:
            try:
                yield ET.parse(file_path).getroot()
            except ET.ParseError as e:
                print(f"Erro ao ler {file_path}: {e}")

    @staticmethod
    def _concept_key(annotation):
        """Texto normalizado + categoria: o mesmo texto com categorias diferentes gera nós diferentes."""
        normalized_text = " ".join((annotation.get("text") or "").strip().upper().split())
        return f"{normalized_text}|{annotation.get('tag')}"

    def extract_tags(self):
        """Um nó por conceito, com o número de menções no corpus em 'ocorrencias'."""
        concepts = {}
        for root in self.roots:
            for annotation in root.iter("annotation"):
                key = self._concept_key(annotation)
                concept = concepts.setdefault(key, {
                    "id": key,
                    "text": annotation.get("text"),
                    "tag_type": annotation.get("tag"),
                    "abbr": annotation.get("abbr", ""),
                    "ocorrencias": 0,
                })
                concept["ocorrencias"] += 1
        return list(concepts.values())

    def extract_relations(self):
        """Uma aresta por par de conceitos e tipo, com o número de vezes que a relação aparece em 'ocorrencias'."""
        edges = {}
        for root in self.roots:
            # as relações do XML usam os ids das anotações, que só valem dentro do arquivo
            key_by_id = {a.get("id"): self._concept_key(a) for a in root.iter("annotation")}
            for relation in root.iter("rel"):
                source, target = key_by_id.get(relation.get("annotation1")), key_by_id.get(relation.get("annotation2"))
                if not source or not target:
                    continue
                rel_type = relation.get("reltype")
                edge = edges.setdefault((source, target, rel_type), {
                    "source": source, "target": target, "rel_type": rel_type, "ocorrencias": 0,
                })
                edge["ocorrencias"] += 1
        return list(edges.values())
