import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class EmbeddingAnalyzer:
    """Busca as entidades de vetor mais parecido, pela similaridade de cosseno."""

    def __init__(self, embeddings_list):
        self.embeddings = embeddings_list
        self.ids = [item['id'] for item in embeddings_list]
        self.texts = [item['text'] for item in embeddings_list]
        self.tags = [item['tag'] for item in embeddings_list]
        self.vector_matrix = np.array([item['vector'] for item in embeddings_list])

    def find_most_similar_by_text(self, target_text, top_n=5):
        """Devolve o texto encontrado e os top_n vizinhos; None e lista vazia se o termo não existir."""
        try:
            target_idx = [t.lower() for t in self.texts].index(target_text.lower())
        except ValueError:
            print(f"Termo '{target_text}' não encontrado no grafo")
            return None, []

        target_vector = self.vector_matrix[target_idx].reshape(1, -1)
        similarities = cosine_similarity(target_vector, self.vector_matrix).flatten()
        most_similar_indices = np.argsort(similarities)[::-1]

        results = []
        for idx in most_similar_indices:
            if idx == target_idx:
                continue

            results.append({
                "id": self.ids[idx],
                "text": self.texts[idx],
                "tag": self.tags[idx],
                "similarity": float(similarities[idx])
            })

            if len(results) == top_n:
                break

        return self.texts[target_idx], results
