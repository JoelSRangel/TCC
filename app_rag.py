"""
Protótipo de RAG: pergunta, busca no grafo e resposta por um modelo de linguagem local.

Uso (com o Neo4j e o Ollama rodando, depois de python -m src.rag_embeddings): streamlit run app_rag.py
"""
import streamlit as st

from src.rag_llm import gerar_resposta
from src.rag_retriever import SIMILARIDADE_MINIMA, GraphRAGRetriever

st.set_page_config(page_title="RAG sobre o grafo clínico do SemClinBr", layout="wide")


@st.cache_resource
def carregar_retriever():
    return GraphRAGRetriever()


st.title("Protótipo de RAG sobre o grafo clínico do SemClinBr")
st.caption("Busca o contexto no grafo e gera a resposta com um modelo de linguagem local.")

with st.sidebar:
    st.header("Configuração")
    modelo_ollama = st.text_input("Modelo Ollama", value="llama3.2")
    host_ollama = st.text_input("Host do Ollama", value="http://localhost:11434")
    max_entidades = st.slider("Máximo de entidades reconhecidas na pergunta", 1, 5, 3)
    vizinhos_diretos_n = st.slider("Vizinhos diretos por entidade", 1, 10, 5)
    vizinhos_semanticos_n = st.slider("Conceitos parecidos por entidade", 1, 10, 5)
    similaridade_minima = st.slider(
        "Similaridade mínima dos conceitos parecidos",
        0.0, 1.0, SIMILARIDADE_MINIMA, step=0.05,
        help="Conceitos com similaridade de cosseno abaixo deste valor ficam fora do contexto.",
    )

try:
    retriever = carregar_retriever()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

pergunta = st.text_input(
    "Pergunta",
    placeholder="Ex.: Quais sintomas estão relacionados a osteomielite?",
)

if st.button("Perguntar", type="primary") and pergunta.strip():
    with st.spinner("Buscando no grafo..."):
        contexto, detalhes = retriever.montar_contexto(
            pergunta,
            max_entidades=max_entidades,
            vizinhos_diretos_por_entidade=vizinhos_diretos_n,
            vizinhos_semanticos_por_entidade=vizinhos_semanticos_n,
            similaridade_minima=similaridade_minima,
        )

    if not detalhes["entidades_reconhecidas"]:
        st.warning(
            "Nenhum conceito do grafo foi reconhecido na pergunta. "
            "Use o termo como ele aparece no corpus."
        )

    with st.expander("Entidades reconhecidas na pergunta", expanded=True):
        for ent in detalhes["entidades_reconhecidas"]:
            st.markdown(
                f"**{ent.get('text')}** _(categoria: {ent.get('tag_type')}, "
                f"menções no corpus: {ent.get('ocorrencias')})_"
            )

    with st.expander("Contexto recuperado do grafo"):
        st.text(contexto if contexto else "(vazio)")

    with st.spinner(f"Gerando a resposta com {modelo_ollama}..."):
        try:
            resposta = gerar_resposta(pergunta, contexto, modelo=modelo_ollama, host=host_ollama)
        except RuntimeError as e:
            st.error(str(e))
            st.stop()

    st.subheader("Resposta")
    st.write(resposta)
