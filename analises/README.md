# Análises que geram os números citados no texto do TCC

Cada script recalcula, a partir dos arquivos do projeto, números que aparecem no texto do TCC. Na saída, ao lado de cada valor, aparece entre colchetes o número que está no texto, para facilitar a conferência.

Os scripts 01 a 06 usam só a biblioteca padrão do Python 3: não precisam do Neo4j, do PyKEEN nem do ambiente conda. O 07 precisa do PyKEEN (ambiente conda `tcc_graphs`), mas não do Neo4j. O `tabelas_do_texto.py` usa só a biblioteca padrão, e o `transe_primeiro_lugar.py`, como o 07, precisa do PyKEEN.

| Script | O que calcula | Onde aparece no texto |
|---|---|---|
| `01_relacoes.py` | Tipos de relação, direção da negação, cardinalidade, composição e exemplos de triplas | Cap. 2 (SemClinBr, TransE, ComplEx, RotatE), cap. 3 (Base de Dados, Modelagem) e cap. 4 (limitações dos modelos KGE) |
| `02_categorias.py` | 922 combinações de categorias reduzidas a 85; arestas que ligam a mesma categoria (6,5%) | Cap. 3 (métricas de agrupamento) e cap. 4 (separação das categorias, análise exploratória) |
| `03_estrutura_do_grafo.py` | Estrutura do grafo por menção e do grafo unificado; distribuição de grau | Cap. 4, seção 4.1 |
| `04_referencia_ao_acaso.py` | MRR e Hits@K esperados ao acaso, comparados com os modelos | Cap. 3 (métricas de predição de links) e cap. 4 (tabela de predição de links) |
| `05_vizinhos_rag.py` | Similaridade com o vizinho mais próximo nos vetores do RotatE e em vetores aleatórios | Cap. 4, protótipo de RAG |
| `06_tabelas_dos_benchmarks.py` | Valores das tabelas de predição de links, categorias e K-means | Cap. 4 |
| `07_configuracao_pykeen.py` | Configuração que o PyKEEN de fato usou em cada modelo: perda, otimizador, taxa de aprendizado, amostragem negativa, regularização, restrições e avaliação | Cap. 3 (configuração dos modelos e hiperparâmetros) |
| `tabelas_do_texto.py` | Tabelas e números dos resultados do TCC 2, lidos de `results/`: comparação das técnicas (`parte1`), agrupamento e vizinho mais próximo (`parte2`), grafo extraído do texto (`parte3`), usos e guia (`parte4`) | Cap. 4 |
| `transe_primeiro_lugar.py` | Por que o Hits@1 do TransE é zero: a própria entidade da pergunta fica em primeiro lugar | Cap. 4 (comparação das técnicas) |

## Como rodar

Da raiz do repositório:

```
python analises/01_relacoes.py
python analises/02_categorias.py
python analises/03_estrutura_do_grafo.py
python analises/04_referencia_ao_acaso.py
python analises/05_vizinhos_rag.py
python analises/06_tabelas_dos_benchmarks.py
python -X utf8 analises/tabelas_do_texto.py parte1    # e parte2, parte3 e parte4
```

O `05` leva cerca de 20 segundos; os outros, poucos segundos.

O `07` e o `transe_primeiro_lugar.py` precisam do PyKEEN, então rodam no ambiente conda do projeto (no WSL). O `07` leva cerca de 20 segundos; o outro treina o TransE e o RotatE de novo e demora mais:

```
conda activate tcc_graphs
python analises/07_configuracao_pykeen.py
python analises/transe_primeiro_lugar.py
```

## Arquivos de que dependem

- `data/raw/*.xml`: corpus SemClinBr (não versionado). Usado pelos scripts 01 a 04.
- `results/rag_embeddings.npz`: gerado por `treinar_embeddings_rag.py`. Usado pelo 05.
- `results/link_prediction_resultados.json`: gerado por `compare_models.py`. Usado pelo 04 e pelo 06.
- `results/clustering_resultados.json`: gerado por `cluster_benchmark.py`. Usado pelo 06.
- `results/experimento*.json`: gerados pelos scripts de `experimentos/`. Usados pelo `tabelas_do_texto.py`.
- `experimentos/01_retreino_kge.py` e `results/experimento1_ampliado_resultados.json`: o código e a configuração do experimento 1, usados pelo `transe_primeiro_lugar.py`.

Os grafos são montados com a mesma chave de `src/extractor.py`: texto normalizado (maiúsculas, sem espaços repetidos) mais a categoria bruta da anotação.

## Figuras

Os scripts de `figuras/` salvam cada figura em `.png` e `.pdf` na mesma pasta. Rodam no ambiente conda do projeto (no WSL); cada um explica no começo do arquivo como rodar.

| Script | Figura |
|---|---|
| `figuras/gerar_figuras.py` | Figuras refeitas na revisão do texto: visão geral, intuição, fluxo do trabalho e PCA do Node2Vec |
| `figuras/espaco_vetorial_transe.py`, `espaco_vetorial_complex.py`, `espaco_vetorial_rotate.py` | Espaço vetorial de cada modelo em duas dimensões (PCA), com as 5 categorias mais frequentes em cores. O código comum está em `espaco_vetorial.py` |
| `figuras/grafo_unificado.py` | Grafo das anotações unificado: o maior componente em azul e os outros em cinza |
| `figuras/grafo_extraido.py` | O mesmo desenho para o grafo extraído do texto pelo BioBERTpt e pelo qwen3.5:27b |
