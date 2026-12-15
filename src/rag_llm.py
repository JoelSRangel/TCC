import requests

PROMPT_TEMPLATE = """Voce e um assistente de apoio a pesquisa clinica. Responda \
a pergunta do usuario usando SOMENTE as informacoes do contexto abaixo, \
extraido de um Grafo de Conhecimento Clinico construido a partir do corpus \
SemClinBr. Se o contexto nao for suficiente para responder, diga isso \
explicitamente em vez de inventar informacao.

O contexto tem duas fontes, com confiabilidade diferente. Linhas no formato \
"A --[relacao]--> B" vem de anotacoes reais do corpus: trate-as como \
evidencia forte. Linhas no formato "A e semanticamente proximo de B \
[similaridade=X]" vem de um espaco vetorial aproximado: trate-as como \
evidencia mais fraca e apenas exploratoria, mesmo quando X parecer um \
numero razoavel -- nunca escolha uma dessas linhas como "a mais \
relacionada" apenas por ter um numero, se houver uma relacao direta \
disponivel que ja responda a pergunta.

Contexto (relacoes e conceitos do grafo):
{contexto}

Pergunta: {pergunta}

Resposta:"""


def gerar_resposta(pergunta, contexto, modelo="llama3.2", host="http://localhost:11434", timeout=120):
    """Resposta do modelo de linguagem, pela API do Ollama."""
    prompt = PROMPT_TEMPLATE.format(
        contexto=contexto if contexto else "(nenhum conceito do grafo foi reconhecido na pergunta)",
        pergunta=pergunta,
    )
    try:
        resposta = requests.post(
            f"{host}/api/generate",
            json={"model": modelo, "prompt": prompt, "stream": False},
            timeout=timeout,
        )
        resposta.raise_for_status()
    except requests.exceptions.ConnectionError as e:
        raise RuntimeError(
            f"Não foi possível conectar ao Ollama em {host}. Ele está rodando?"
        ) from e
    except requests.exceptions.HTTPError as e:
        raise RuntimeError(
            f"O Ollama não conseguiu usar o modelo '{modelo}'. Ele foi baixado? (ollama pull {modelo})"
        ) from e

    corpo = resposta.json()
    return corpo.get("response", "").strip()
