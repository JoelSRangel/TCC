"""
Experimento 4: o grafo e os vetores ajudam o modelo de linguagem a responder?

Cada pergunta é "quais conceitos aparecem associados a X?". O grafo consultado é o de treino do experimento 1, e as
ligações de associação do teste são as respostas escondidas.

Parte 1: em quantas perguntas cada fonte (popularidade, dois saltos, conceitos parecidos e ligações prováveis do
RotatE) traz uma resposta escondida entre 5 sugestões.
Parte 2: as respostas do llama3.2 com quatro contextos: nenhum, grafo, grafo + parecidos e grafo + prováveis.

Saída: results/experimento4_rag.json

Uso (ambiente conda, com o Ollama rodando e o llama3.2 baixado):
    python experimentos/04_avaliacao_rag.py
    python experimentos/04_avaliacao_rag.py --perguntas 2    # teste rápido
    python experimentos/04_avaliacao_rag.py --reavaliar      # confere de novo as respostas já salvas
"""
import argparse
import collections
import itertools
import math
import os
import re
import statistics
import sys
import time
import unicodedata

import numpy as np
import requests
import torch
from pykeen.triples import TriplesFactory

from comum import RAIZ, carregar, ler_json, preparar_terminal, relativo, salvar_json

SAIDA_JSON = os.path.join(RAIZ, "results", "experimento4_rag.json")
RESULTADOS_EXPERIMENTO1 = os.path.join(RAIZ, "results", "experimento1_ampliado_resultados.json")
VETORES_EXPERIMENTO1 = os.path.join(RAIZ, "results", "experimento1_ampliado_vetores", "RotatE_semente0.npz")
RELACAO = "associated_with"
SUGESTOES, LIGACOES_NO_CONTEXTO, CONCEITOS_NA_RESPOSTA = 5, 10, 5
SIMILARIDADE_MINIMA = 0.5  # o corte do protótipo (src/rag_retriever.py)
SEMENTE = 0
FONTES = ("popularidade", "dois saltos", "parecidos", "parecidos sem corte", "prováveis")
CONTEXTOS = ("nenhum", "grafo", "grafo + parecidos", "grafo + prováveis")

PROMPT_SEM_CONTEXTO = """Você é um assistente de apoio à pesquisa clínica. Responda à pergunta com base \
no seu conhecimento. Responda apenas com até 5 conceitos, um por linha, sem explicações.

Pergunta: {pergunta}

Resposta:"""

# As instruções do protótipo (src/rag_llm.py), com a terceira fonte e o formato da resposta
PROMPT_COM_CONTEXTO = """Você é um assistente de apoio à pesquisa clínica. Responda à pergunta usando \
SOMENTE as informações do contexto abaixo, extraído de um Grafo de Conhecimento Clínico construído a \
partir do corpus SemClinBr. Se o contexto não for suficiente, responda NENHUM.

O contexto pode ter três tipos de linha, com confiabilidade diferente:
- "A --[relação]--> B": anotação real do corpus; evidência forte.
- "A é semanticamente próximo de B [similaridade=X]": vem de um espaço vetorial aproximado; evidência fraca.
- "A --[relação]--> B [ligação provável]": não está anotada no corpus; é uma previsão do modelo; evidência fraca.

Responda apenas com até 5 conceitos, um por linha, escritos como aparecem no contexto, sem explicações.

Contexto:
{contexto}

Pergunta: {pergunta}

Resposta:"""

# Triplas, divisão, treino e preparação dos vetores: as mesmas dos experimentos 1 e 3
retreino = carregar("01_retreino_kge.py")
agrupamento = carregar("03_agrupamento.py")


def texto(rotulo):
    return rotulo.split("|", 1)[0]


def categoria(rotulo):
    return rotulo.split("|", 1)[1] if "|" in rotulo else ""


def normalizar(t):
    """Maiúsculas, sem acentos e com a pontuação trocada por espaço."""
    t = unicodedata.normalize("NFKD", t.upper())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^A-Z0-9]+", " ", t).split())


def grafo(triplas):
    """Ligações (relação, sai da entidade?, outra entidade) e vizinhos de cada entidade."""
    ligacoes, vizinhos = collections.defaultdict(list), collections.defaultdict(set)
    for h, r, t in triplas.tolist():
        ligacoes[h].append((r, True, t))
        ligacoes[t].append((r, False, h))
        vizinhos[h].add(t)
        vizinhos[t].add(h)
    return ligacoes, vizinhos


def melhores(escores, fora, k=SUGESTOES):
    """Os k índices de maior escore, fora os excluídos."""
    escores = escores.copy()
    escores[list(fora)] = -np.inf
    topo = np.argpartition(-escores, k)[:k]
    return [int(c) for c in topo[np.argsort(-escores[topo])]]


def chance_ao_acaso(escondidas, candidatos, k=SUGESTOES):
    """Probabilidade de k sugestões sorteadas incluírem pelo menos uma das escondidas."""
    return 1 - math.prod((candidatos - escondidas - i) / (candidatos - i) for i in range(k))


def perguntar(prompt, modelo, host):
    resposta = requests.post(
        f"{host}/api/generate",
        json={"model": modelo, "prompt": prompt, "stream": False, "keep_alive": "30m",
              "options": {"temperature": 0, "seed": SEMENTE, "num_predict": 150}},
        timeout=600,
    )
    resposta.raise_for_status()
    return resposta.json().get("response", "").strip()


def conceitos(resposta, termo):
    """Os conceitos listados na resposta, sem marcadores de lista nem categorias. Quando o modelo copia a linha do
    contexto ("A --[relação]--> B"), fica o lado que não é o termo da pergunta."""
    termo = normalizar(termo)
    itens = []
    for linha in resposta.splitlines():
        linha = re.sub(r"^\s*(?:[-*•]+|\d+\s*[.)-])\s*", "", linha).strip().strip("*").strip()
        # pula linhas vazias, títulos ("Conceitos:") e a resposta NENHUM
        if not normalizar(linha) or linha.endswith(":") or normalizar(linha).startswith("NENHUM"):
            continue
        linha = re.sub(r"--\[[^\]]*\]-->", " --> ", linha)
        linha = re.sub(r"\s+(?:é|e) semanticamente pr[oó]ximo de\s+", " --> ", linha)
        linha = re.sub(r"\s+no espa[cç]o de embeddings", " ", linha)
        linha = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", linha)
        for parte in re.split(r"(?<=[^\d\s]),\s+|;\s*", linha):  # não separa números como "4 , 01"
            lados = [lado.strip() for lado in parte.split("-->") if normalizar(lado)]
            if len(lados) > 1:
                lados = [lado for lado in lados if normalizar(lado) != termo][:1]
            itens.extend(lado for lado in lados if normalizar(lado) not in {normalizar(i) for i in itens})
    return itens[:CONCEITOS_NA_RESPOSTA]


def avaliar_resposta(resposta, linhas, termo, verdadeiros, alvos_escondidos):
    """Confere os conceitos listados com as ligações do corpus e com o contexto dado ao modelo."""
    itens = conceitos(resposta, termo)
    corretos = [normalizar(item) in verdadeiros for item in itens]
    no_contexto, escondido_no_contexto = None, None
    if linhas is not None:
        do_contexto = {normalizar(c) for linha in linhas for c in conceitos(linha, termo)}
        no_contexto = [normalizar(item) in do_contexto for item in itens]
        escondido_no_contexto = bool(do_contexto & alvos_escondidos)
    return {"conceitos": itens, "corretos": corretos, "no_contexto": no_contexto,
            "acerto": any(corretos), "escondido": any(normalizar(item) in alvos_escondidos for item in itens),
            "escondido_no_contexto": escondido_no_contexto}


def media(valores):
    valores = list(valores)
    return statistics.fmean(valores) if valores else None


def resumir_respostas(detalhes):
    respostas = {}
    for nome in CONTEXTOS:
        validas = [d["contextos"][nome] for d in detalhes if "erro" not in d["contextos"][nome]]
        # precisão e "fora do contexto" somam os conceitos de todas as respostas
        no_contexto = [ok for r in validas for ok in r["no_contexto"] or ()]
        respostas[nome] = {
            "perguntas": len(validas),
            "acerto": media(r["acerto"] for r in validas),
            "precisao": media(ok for r in validas for ok in r["corretos"]),
            "escondido": media(r["escondido"] for r in validas),
            "escondido_no_contexto": media(r["escondido_no_contexto"] for r in validas
                                           if r["escondido_no_contexto"] is not None),
            "fora_do_contexto": media(not ok for ok in no_contexto),
            "sem_resposta": media(not r["conceitos"] for r in validas),
        }
    return respostas


def imprimir_respostas(respostas, modelo, perguntas):
    def pct(v):
        return "    -" if v is None else f"{100 * v:5.1f}%"

    print(f"\n== Parte 2: respostas do {modelo} ({perguntas} perguntas)")
    print(f"   {'contexto':20s}{'acerto':>9s}{'precisão':>10s}{'escondido':>11s}{'(no contexto)':>15s}"
          f"{'fora do contexto':>18s}{'sem resposta':>14s}")
    for nome, r in respostas.items():
        print(f"   {nome:20s}{pct(r['acerto']):>9s}{pct(r['precisao']):>10s}{pct(r['escondido']):>11s}"
              f"{pct(r['escondido_no_contexto']):>15s}{pct(r['fora_do_contexto']):>18s}{pct(r['sem_resposta']):>14s}")


class Cenario:
    """O grafo consultado (o de treino), as perguntas e as respostas escondidas (as associações do teste)."""

    def __init__(self, treino, validacao, teste):
        self.entidades = treino.num_entities
        self.entity_to_id = treino.entity_to_id
        self.rotulos = {i: r for r, i in treino.entity_to_id.items()}
        self.nomes_relacao = {i: r for r, i in treino.relation_to_id.items()}
        self.relacao = treino.relation_to_id[RELACAO]
        self.triplas = treino.mapped_triples
        self.ligacoes, self.vizinhos = grafo(treino.mapped_triples)
        _, self.vizinhos_corpus = grafo(
            torch.cat([treino.mapped_triples, validacao.mapped_triples, teste.mapped_triples]))
        self.texto_normalizado = {i: normalizar(texto(r)) for i, r in self.rotulos.items()}
        self.ids_por_texto = collections.defaultdict(set)
        for i, t in self.texto_normalizado.items():
            self.ids_por_texto[t].add(i)
        self.no_teste = self.ja_no_grafo = self.texto_repetido = 0
        self.escondidas = self.esconder(teste)
        self.perguntas = sorted(self.escondidas)
        self.fora = {e: self.excluidos(e) for e in self.perguntas}

    def textos_conhecidos(self, e):
        """Textos do termo e das entidades já ligadas a ele no grafo de treino."""
        return {self.texto_normalizado[c] for c in self.vizinhos[e]} | {self.texto_normalizado[e]}

    def excluidos(self, e):
        """O que não pode ser sugerido: o termo, o que já está ligado a ele e as entidades com o mesmo texto."""
        com_o_mesmo_texto = (self.ids_por_texto[t] for t in self.textos_conhecidos(e))
        return set().union(*com_o_mesmo_texto) | self.vizinhos[e] | {e}

    def esconder(self, teste):
        """{entidade: respostas escondidas}, sem as ligações que já estão no grafo ou só repetem um texto já ligado."""
        escondidas = collections.defaultdict(set)
        for h, r, t in teste.mapped_triples.tolist():
            self.no_teste += r == self.relacao
            if r != self.relacao or h == t:
                continue
            if t in self.vizinhos[h]:
                self.ja_no_grafo += 1
                continue
            novas = [(a, b) for a, b in ((h, t), (t, h)) if self.texto_normalizado[b] not in self.textos_conhecidos(a)]
            for a, b in novas:
                escondidas[a].add(b)
            self.texto_repetido += not novas
        return escondidas

    def alvos(self, e):
        """Textos das entidades ligadas ao termo no corpus, e só os das ligações escondidas."""
        verdadeiros = {self.texto_normalizado[c] for c in self.vizinhos_corpus[e]} - {""}
        return verdadeiros, {self.texto_normalizado[c] for c in self.escondidas[e]} - {""}


def ler_cenario():
    """O cenário e as triplas de treino e de validação."""
    fabrica = TriplesFactory.from_labeled_triples(triples=retreino.ler_triplas(retreino.PASTA_XML))
    treino, validacao, teste = fabrica.split(list(retreino.DIVISAO), random_state=retreino.SEMENTE_DIVISAO)
    return Cenario(treino, validacao, teste), treino, validacao


def sugestoes_sem_vetores(cenario):
    """{fonte: {pergunta: sugestões}} das duas fontes que só usam as ligações do grafo."""
    grau = collections.Counter(e for h, r, t in cenario.triplas.tolist() if r == cenario.relacao for e in (h, t))
    ranking = sorted(range(cenario.entidades), key=lambda e: (-grau[e], e))
    vizinhos = cenario.vizinhos
    saida = {"popularidade": {}, "dois saltos": {}}
    for e in cenario.perguntas:
        fora = cenario.fora[e]
        saida["popularidade"][e] = list(itertools.islice((c for c in ranking if c not in fora), SUGESTOES))
        comuns = collections.Counter(w for v in vizinhos[e] for w in vizinhos[v] if w not in fora)
        saida["dois saltos"][e] = sorted(comuns, key=lambda c: (-comuns[c], -len(vizinhos[c]), c))[:SUGESTOES]
    return saida


def ligacoes_provaveis(modelo, cenario):
    """As sugestões do modelo para cada pergunta e, para cada uma, se a ligação sai do termo."""
    sugestoes, sai_do_termo = {}, {}
    modelo.eval()
    with torch.no_grad():
        for inicio in range(0, len(cenario.perguntas), 256):
            bloco = torch.as_tensor(cenario.perguntas[inicio:inicio + 256])
            rel = torch.full_like(bloco, cenario.relacao)
            como_origem = modelo.score_t(torch.stack([bloco, rel], dim=1))
            como_destino = modelo.score_h(torch.stack([rel, bloco], dim=1))
            escores = torch.maximum(como_origem, como_destino).numpy()
            sai = (como_origem >= como_destino).numpy()
            for i, e in enumerate(bloco.tolist()):
                sugestoes[e] = melhores(escores[i], cenario.fora[e])
                sai_do_termo[e] = {c: bool(sai[i, c]) for c in sugestoes[e]}
    return sugestoes, sai_do_termo


class Sugestoes:
    """As sugestões das cinco fontes e o que o contexto precisa dizer sobre elas."""

    def __init__(self, modelo, x, cenario):
        self.por_fonte = {**sugestoes_sem_vetores(cenario), "parecidos": {}, "parecidos sem corte": {}}
        self.similaridade = {}
        for e in cenario.perguntas:
            cossenos = x @ x[e]
            sem_corte = melhores(cossenos, cenario.fora[e])
            self.por_fonte["parecidos sem corte"][e] = sem_corte
            self.por_fonte["parecidos"][e] = [c for c in sem_corte if cossenos[c] >= SIMILARIDADE_MINIMA]
            self.similaridade[e] = {c: float(cossenos[c]) for c in sem_corte}
        self.por_fonte["prováveis"], self.sai_do_termo = ligacoes_provaveis(modelo, cenario)

    def medir(self, cenario):
        """Em quantas perguntas cada fonte traz uma resposta escondida, e o esperado ao acaso."""
        perguntas, escondidas = cenario.perguntas, cenario.escondidas
        ao_acaso = [(len(escondidas[e]), cenario.entidades - len(cenario.fora[e])) for e in perguntas]
        recuperacao = {"acaso": {
            "perguntas_com_acerto": statistics.fmean(chance_ao_acaso(certas, entre) for certas, entre in ao_acaso),
            "sugestoes_corretas": statistics.fmean(certas / entre for certas, entre in ao_acaso),
            "sugestoes_por_pergunta": SUGESTOES,
        }}
        for fonte in FONTES:
            acertos = [len(set(self.por_fonte[fonte][e]) & escondidas[e]) for e in perguntas]
            total = sum(len(self.por_fonte[fonte][e]) for e in perguntas)
            recuperacao[fonte] = {
                "perguntas_com_acerto": statistics.fmean(a > 0 for a in acertos),
                "sugestoes_corretas": sum(acertos) / total if total else None,
                "sugestoes_por_pergunta": total / len(perguntas),
            }
        return recuperacao


def imprimir_recuperacao(recuperacao, perguntas):
    print(f"\n== Parte 1: a ligação escondida aparece entre as {SUGESTOES} sugestões? ({perguntas} perguntas)")
    print(f"   {'fonte':30s}{'perguntas com acerto':>22s}{'sugestões corretas':>20s}{'sugestões por pergunta':>24s}")
    for fonte, r in recuperacao.items():
        nome = f"{fonte} (vetores)" if fonte.startswith(("parecidos", "prováveis")) else fonte
        corretas = "-" if r["sugestoes_corretas"] is None else f"{100 * r['sugestoes_corretas']:.1f}%"
        print(f"   {nome:30s}{100 * r['perguntas_com_acerto']:21.1f}%{corretas:>20s}"
              f"{r['sugestoes_por_pergunta']:24.1f}")


def treinar_rotate(treino, validacao):
    """O RotatE com a configuração do experimento 1, e o que vai para o protocolo."""
    resumo = ler_json(RESULTADOS_EXPERIMENTO1)["resumo"]["RotatE"]
    config = resumo["configuracao"]
    print(f"\nTreinando o RotatE (perda {config['perda']}, {config['negativos']} negativos, taxa {config['taxa']},"
          f" semente {SEMENTE})...")
    modelo, info = retreino.treinar("RotatE", resumo["dimensao"], config, SEMENTE, treino, validacao,
                                    retreino.MAX_EPOCAS)
    vetores = modelo.entity_representations[0](indices=None).detach().cpu().numpy()
    iguais = None
    if os.path.isfile(VETORES_EXPERIMENTO1):
        salvos = np.load(VETORES_EXPERIMENTO1)["vetores"]
        iguais = bool(salvos.shape == vetores.shape and np.allclose(salvos, vetores, atol=1e-5))
    print(f"   melhor época {info['melhor_epoca']}, {info['segundos']} s;"
          f" vetores iguais aos salvos no experimento 1: {'sim' if iguais else 'não' if iguais is False else '?'}")
    protocolo = {"dimensao": resumo["dimensao"], **config, **info, "vetores_iguais_ao_experimento1": iguais}
    return modelo, agrupamento.preparar(vetores), protocolo


class Contextos:
    """Monta as linhas de contexto de cada pergunta."""

    def __init__(self, cenario, sugestoes):
        self.cenario, self.sugestoes = cenario, sugestoes

    def termo(self, e):
        return texto(self.cenario.rotulos[e])

    def com_categoria(self, e):
        return f"{self.termo(e)} ({categoria(self.cenario.rotulos[e])})"

    def do_grafo(self, e):
        vizinhos, rotulos, nomes = self.cenario.vizinhos, self.cenario.rotulos, self.cenario.nomes_relacao
        ordem = sorted(self.cenario.ligacoes[e], key=lambda l: (-len(vizinhos[l[2]]), rotulos[l[2]]))
        return [f"{self.termo(e)} --[{nomes[r]}]--> {self.com_categoria(c)}" if sai
                else f"{self.com_categoria(c)} --[{nomes[r]}]--> {self.termo(e)}"
                for r, sai, c in ordem[:LIGACOES_NO_CONTEXTO]]

    def dos_parecidos(self, e):
        return [f"{self.termo(e)} é semanticamente próximo de {self.com_categoria(c)}"
                f" no espaço de embeddings [similaridade={self.sugestoes.similaridade[e][c]:.2f}]"
                for c in self.sugestoes.por_fonte["parecidos"][e]]

    def dos_provaveis(self, e):
        return [f"{self.termo(e)} --[{RELACAO}]--> {self.com_categoria(c)} [ligação provável]"
                if self.sugestoes.sai_do_termo[e][c]
                else f"{self.com_categoria(c)} --[{RELACAO}]--> {self.termo(e)} [ligação provável]"
                for c in self.sugestoes.por_fonte["prováveis"][e]]

    def todos(self, e):
        do_grafo = self.do_grafo(e)
        return {"nenhum": None, "grafo": do_grafo, "grafo + parecidos": do_grafo + self.dos_parecidos(e),
                "grafo + prováveis": do_grafo + self.dos_provaveis(e)}


def sortear_perguntas(cenario, quantas):
    """Amostra das perguntas com termo legível: pelo menos 4 caracteres e 3 letras."""
    termos = {e: texto(cenario.rotulos[e]) for e in cenario.perguntas}
    elegiveis = [e for e, termo in termos.items() if len(normalizar(termo).replace(" ", "")) >= 4
                 and sum(ch.isalpha() for ch in termo) >= 3]
    rng = np.random.default_rng(SEMENTE)
    return sorted(int(e) for e in rng.choice(elegiveis, size=min(quantas, len(elegiveis)), replace=False))


def responder(e, contextos, modelo, host):
    """As respostas do modelo de linguagem para uma pergunta, com cada contexto, já avaliadas."""
    cenario, termo = contextos.cenario, contextos.termo(e)
    pergunta = f'No corpus SemClinBr, quais conceitos aparecem associados a "{termo}"?'
    registro = {"entidade": cenario.rotulos[e], "pergunta": pergunta,
                "escondidas": sorted(cenario.rotulos[c] for c in cenario.escondidas[e]), "contextos": {}}
    for nome, linhas in contextos.todos(e).items():
        prompt = (PROMPT_SEM_CONTEXTO.format(pergunta=pergunta) if linhas is None else
                  PROMPT_COM_CONTEXTO.format(contexto="\n".join(linhas), pergunta=pergunta))
        comeco = time.time()
        try:
            resposta = perguntar(prompt, modelo, host)
        except requests.exceptions.RequestException as erro:
            registro["contextos"][nome] = {"linhas": linhas, "erro": repr(erro)}
            continue
        registro["contextos"][nome] = {"linhas": linhas, "resposta": resposta,
                                       "segundos": round(time.time() - comeco, 1),
                                       **avaliar_resposta(resposta, linhas, termo, *cenario.alvos(e))}
    return registro


def marca(nome, r):
    if "erro" in r:
        return f"{nome}: FALHOU"
    return f"{nome}: {sum(r['corretos'])}/{len(r['conceitos'])}{' +escondido' if r['escondido'] else ''}"


def perguntar_amostra(amostra, contextos, modelo, host, dados):
    """Parte 2: acrescenta em dados as respostas de cada pergunta, gravando a cada uma."""
    print(f"\n== Parte 2: {len(amostra)} perguntas ao {modelo}, com {len(CONTEXTOS)} contextos cada")
    inicio = time.time()
    for numero, e in enumerate(amostra, 1):
        registro = responder(e, contextos, modelo, host)
        dados["detalhes"].append(registro)
        salvar_json(dados, SAIDA_JSON)
        print(f"   [{numero}/{len(amostra)}] {contextos.termo(e)[:40]:40s} | "
              + " | ".join(marca(nome, r) for nome, r in registro["contextos"].items())
              + f" ({(time.time() - inicio) / numero:.0f} s por pergunta)")


def encontrar_modelo(nome, host):
    """As informações do modelo no Ollama; encerra o programa se ele não estiver lá."""
    try:
        instalados = requests.get(f"{host}/api/tags", timeout=10).json().get("models", [])
    except requests.exceptions.RequestException as erro:
        sys.exit(f"Não foi possível falar com o Ollama em {host} ({erro}). Ele está rodando?")
    info = next((m for m in instalados if nome in (m["name"], m["name"].split(":")[0])), None)
    if info is None:
        sys.exit(f"O modelo '{nome}' não está no Ollama. Rode: ollama pull {nome}")
    return {"nome": info["name"], "digest": info.get("digest"),
            **{k: info.get("details", {}).get(k) for k in ("parameter_size", "quantization_level")}}


def reavaliar(cenario):
    """Confere de novo as respostas já salvas, sem treinar nem chamar o modelo de linguagem."""
    dados = ler_json(SAIDA_JSON)
    for registro in dados["detalhes"]:
        alvos = cenario.alvos(cenario.entity_to_id[registro["entidade"]])
        for c in registro["contextos"].values():
            if "erro" not in c:
                c.update(avaliar_resposta(c["resposta"], c["linhas"], texto(registro["entidade"]), *alvos))
    concluir(dados, dados["protocolo"]["modelo_de_linguagem"]["nome"])


def concluir(dados, modelo):
    dados["respostas"] = resumir_respostas(dados["detalhes"])
    salvar_json(dados, SAIDA_JSON)
    imprimir_respostas(dados["respostas"], modelo, len(dados["detalhes"]))


def ler_argumentos():
    argumentos = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    argumentos.add_argument("--perguntas", type=int, default=100,
                            help="perguntas feitas ao modelo de linguagem (0: só a parte 1)")
    argumentos.add_argument("--modelo", default="llama3.2", help="modelo do Ollama (padrão: o do protótipo)")
    argumentos.add_argument("--host", default="http://localhost:11434", help="endereço do Ollama")
    argumentos.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                            help="núcleos de CPU usados pelo PyTorch (padrão: metade, como no experimento 1)")
    argumentos.add_argument("--reavaliar", action="store_true",
                            help="só confere de novo as respostas já salvas, sem treinar nem chamar o modelo")
    return argumentos.parse_args()


def avaliar(args, cenario, treino, validacao, modelo_de_linguagem):
    """Parte 1 e, se houver perguntas, parte 2."""
    modelo, x, rotate = treinar_rotate(treino, validacao)
    sugestoes = Sugestoes(modelo, x, cenario)
    recuperacao = sugestoes.medir(cenario)
    imprimir_recuperacao(recuperacao, len(cenario.perguntas))
    dados = {
        "versoes": {"pykeen": retreino.pykeen.get_version(), "torch": torch.__version__},
        "protocolo": {"relacao": RELACAO, "sugestoes": SUGESTOES, "ligacoes_no_contexto": LIGACOES_NO_CONTEXTO,
                      "conceitos_na_resposta": CONCEITOS_NA_RESPOSTA, "semente": SEMENTE, "rotate": rotate,
                      "modelo_de_linguagem": modelo_de_linguagem,
                      "prompt_sem_contexto": PROMPT_SEM_CONTEXTO, "prompt_com_contexto": PROMPT_COM_CONTEXTO},
        "ligacoes_ja_no_grafo": cenario.ja_no_grafo, "ligacoes_com_texto_repetido": cenario.texto_repetido,
        "perguntas_parte1": len(cenario.perguntas),
        "recuperacao": recuperacao, "respostas": None, "detalhes": [],
    }
    salvar_json(dados, SAIDA_JSON)
    if modelo_de_linguagem is not None:
        amostra = sortear_perguntas(cenario, args.perguntas)
        perguntar_amostra(amostra, Contextos(cenario, sugestoes), modelo_de_linguagem["nome"], args.host, dados)
        concluir(dados, modelo_de_linguagem["nome"])


def main():
    args = ler_argumentos()
    preparar_terminal()
    torch.set_num_threads(args.threads)
    com_perguntas = args.perguntas > 0 and not args.reavaliar
    modelo_de_linguagem = encontrar_modelo(args.modelo, args.host) if com_perguntas else None

    cenario, treino, validacao = ler_cenario()
    print(f"Ligações de associação no teste: {cenario.no_teste};"
          f" ficaram de fora {cenario.ja_no_grafo} que já estavam no grafo de treino e {cenario.texto_repetido} que só"
          f" repetiam o texto de um conceito já ligado.")
    print(f"Perguntas: {len(cenario.perguntas)} entidades com pelo menos uma ligação escondida.")
    if args.reavaliar:
        reavaliar(cenario)
    else:
        avaliar(args, cenario, treino, validacao, modelo_de_linguagem)
    print(f"\nResultados em {relativo(SAIDA_JSON)}")


if __name__ == "__main__":
    main()
