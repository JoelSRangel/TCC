# Representação vetorial de grafos de conhecimento clínicos

Código do trabalho de conclusão de curso "Avaliação de Técnicas de Representação Vetorial de Grafos de Conhecimento Clínicos para Apoio a Sistemas Inteligentes de Saúde" (Engenharia de Software, Universidade de Brasília, 2026).

O trabalho compara TransE, ComplEx, RotatE e Node2Vec em dois grafos feitos com o corpus SemClinBr: o das anotações dos especialistas e o extraído do texto dos prontuários pelo BioBERTpt e por um modelo de linguagem local. Em cada uso, as técnicas são comparadas com regras simples, que não usam vetores.

## Resultados

| Uso | Melhor técnica | Melhor regra sem vetores | O vetor compensa? |
|---|---|---|---|
| Completar o grafo (MRR) | RotatE: 0,093 | Popularidade: 0,063 | Sim |
| Buscar ligações que faltam, para o RAG | RotatE: 10,4% | Dois saltos: 7,0% | Sim |
| Julgar ligações novas (AUC) | TransE: 0,585 | Popularidade: 0,515 | Em parte |
| Prever a categoria | RotatE: 51,2% | Lista dos vizinhos: 51,3% | Não |
| Identificar duplicatas | RotatE: 27,0% | Vizinhos em comum: 29,6% | Não |
| Identificar conceitos similares | TransE: 8,4% | Dois saltos: 7,0% | Não de forma clara |
| Apontar ligações suspeitas (AUC) | TransE: 0,588 | Apoio: 0,666 | Não |
| Sugerir diagnósticos | RotatE: 48,1% | Coocorrência: 58,9% | Não |
| Agrupar por categoria (Silhouette) | RotatE: −0,17 | | Não |

Ligações suspeitas e diagnósticos usam o grafo extraído do texto; os outros, o das anotações.

## Organização

| Caminho | Conteúdo |
|---|---|
| `main.py` | Monta o grafo das anotações no Neo4j e gera os vetores do Node2Vec |
| `app_rag.py` | Interface do protótipo de RAG |
| `src/` | Módulos usados por `main.py` e `app_rag.py` |
| `experimentos/` | Treino e avaliação; cada script grava a sua saída em `results/` |
| `analises/` | Recalcula os números citados na monografia |

As pastas `data/` e `results/` ficam fora do repositório porque contêm texto dos prontuários.

## Instalação

1. Peça o corpus anotado na [página do SemClinBr](https://github.com/HAILab-PUCPR/SemClinBr) e coloque os arquivos XML em `data/raw/`.
2. Crie o ambiente Python:

   ```bash
   conda env create -f environment.yml
   conda activate tcc_graphs
   ```

3. Copie `.env.example` para `.env`, defina a senha do Neo4j e suba o banco:

   ```bash
   docker compose up -d
   ```

4. Para os experimentos 4, 5 e 8b e para o protótipo, instale o [Ollama](https://ollama.com) e baixe os modelos, por exemplo `ollama pull qwen3.5:27b` e `ollama pull llama3.2`.

## Uso

```bash
python main.py                  # grafo no Neo4j e análise com o Node2Vec
python -m src.graph_stats       # estatísticas do grafo
python -m src.rag_embeddings    # vetores do protótipo de RAG
streamlit run app_rag.py        # protótipo de RAG
```

Os experimentos e as análises rodam a partir da raiz do repositório. O início de cada script traz o comando e as saídas.

## Experimentos

| Script | O que faz | Seções da monografia |
|---|---|---|
| `00_predicao_preliminar.py` | Predição de links da fase inicial, com 10 épocas | 3.5.3, 4.2.4 |
| `00b_agrupamento_preliminar.py` | Agrupamento da fase inicial, com 10 épocas | 4.2.5 |
| `01_retreino_kge.py` | Treino de TransE, ComplEx e RotatE com busca de configuração | 3.5.3, 4.2.4 |
| `01b_complex.py` | ComplEx sem a regularização padrão | 4.2.4 |
| `01c_referencia_popularidade.py` | Referência de popularidade | 3.6.3, 4.2.4 |
| `03_agrupamento.py` | Silhouette, Davies-Bouldin e K-means | 3.6.4, 4.2.5, 4.2.6 |
| `03b_vizinhos_estrutura.py` | Vizinho mais próximo de cada entidade | 3.6.5, 4.2.7 |
| `04_avaliacao_rag.py` | Busca de contexto e respostas do RAG | 3.8.1, 4.4.1 |
| `04b_busca_com_as_quatro_tecnicas.py` | A mesma busca com as quatro técnicas | 3.8.1, 4.4.1 |
| `05_piloto_grafo_do_texto.py` | Piloto da extração de relações em 20 notas | 4.3.1 |
| `05b_piloto_com_categorias.py` | Piloto com lista de conceitos e categorias | 3.4.1, 4.3.1 |
| `05c_piloto_com_ner.py` | Piloto com o BioBERTpt | 3.4.1 |
| `05d_grafo_do_texto.py` | Marcação das 998 notas e grafo com o qwen2.5:7b | 3.4.1, 4.3.2 |
| `05d_conferir_relacoes.py` | Planilha para conferir relações à mão | |
| `05e_modelo_de_ligacoes.py` | Classificador de relações treinado com as anotações | 4.3.1 |
| `05f_bancada_de_extracao.py` | Comparação dos modelos de linguagem em 50 notas | 4.3.1 |
| `05g_grafo_do_texto_27b.py` | Grafo das 998 notas com o qwen3.5:27b | 3.4.2 a 3.4.4, 4.3.2, 4.3.3 |
| `05g_carregar_no_neo4j.py` | Carrega esse grafo no Neo4j | 3.2 |
| `06_embeddings_grafo_5g.py` | Predição de links no grafo extraído do texto | 3.4.5, 4.3.4 |
| `07_sugestao_de_diagnosticos.py` | Sugestão de diagnósticos | 3.8.3, 4.4.3 |
| `08_atualizacao_do_grafo.py` | Julgamento de ligações novas | 3.8.2, 4.4.2 |
| `08b_prontuarios_novos.py` | Dois prontuários pelo fluxo inteiro | 3.8.2, 4.4.2 |
| `09_outros_usos_dos_vetores.py` | Categoria, duplicatas e ligações suspeitas | 3.8.4, 4.4.4 |

`comum.py` reúne as funções usadas por mais de um experimento.

## Análises

Mostram, ao lado de cada valor calculado, o número que está na monografia.

| Script | O que confere | Seções da monografia |
|---|---|---|
| `relacoes.py` | Tipos, direção e cardinalidade das relações do corpus | 2.1, 2.6, 3.1, 4.5 |
| `categorias.py` | Os 88 tipos semânticos, as 85 categorias e os 10 grupos | 3.4.1, 3.6.4, 4.2.2, 4.2.5 |
| `estrutura_do_grafo.py` | Estrutura do grafo por menção e unificado | 4.1 |
| `configuracao_pykeen.py` | Configuração padrão dos modelos no PyKEEN | 3.5.3 |
| `resultados_preliminares.py` | Resultados da fase inicial | 4.2.4, 4.2.5, 4.2.7 |
| `tabelas_do_texto.py` | Tabelas do capítulo de resultados, a partir de `results/` | 4.2 a 4.4 |
| `transe_primeiro_lugar.py` | Por que o Hits@1 do TransE é zero | 4.2.4 |
| `espaco_vetorial.py` | Figura dos vetores de cada modelo em duas dimensões | |

`corpus.py` reúne a leitura das anotações usada pelas outras análises.
