"""
Experimento 5d: o grafo do texto das 998 notas, com o BioBERTpt e o qwen2.5:7b.

As notas são divididas em 5 partes, e cada uma é marcada por um BioBERTpt treinado nas outras quatro. O modelo de
linguagem liga os conceitos marcados. Saem dois grafos: completo (todas as relações) e filtrado (só as que respeitam as
regras de categoria do experimento 5b; as de direção trocada são invertidas).

Saídas:
    results/experimento5d/            conceitos e relações por nota, grafos (.tsv: origem, tipo, destino) e entidades
    results/experimento5d_resultados.json
    ~/tcc_modelos/experimento5d_parte<k>

Uso (treinar e ligar continuam de onde pararam):
    python experimentos/05d_grafo_do_texto.py treinar    # ambiente conda
    python experimentos/05d_grafo_do_texto.py ligar      # com o Ollama rodando e o qwen2.5:7b baixado
    python experimentos/05d_grafo_do_texto.py montar
"""
import argparse
import collections
import glob
import html
import json
import os
import random
import re
import statistics
import sys
import time
import xml.etree.ElementTree as ET

from comum import RAIZ, carregar, ler_json, ler_jsonl, relativo

PASTA = os.path.join(RAIZ, "results", "experimento5d")
SAIDA_RELACOES = os.path.join(PASTA, "relacoes.jsonl")
SAIDA_JSON = os.path.join(RAIZ, "results", "experimento5d_resultados.json")
PASTA_MODELOS = os.path.join(os.path.expanduser("~"), "tcc_modelos")
PARTES = 5
SEM_CATEGORIA = "sem_categoria"
# Com listas longas o modelo acha menos relações: acima deste limite, a nota vai em pedaços de frases inteiras
CONCEITOS_POR_PEDIDO = 40
PRINCIPAIS = ("sem o piloto", "piloto")  # os grupos de notas das tabelas impressas

# Treino, etapa 2 e medidas: os mesmos do experimento 5c (e, por ele, do 5b e do 5)
ner = carregar("05c_piloto_com_ner.py")
categorias = ner.categorias
piloto = ner.piloto


def arquivo_conceitos(k):
    return os.path.join(PASTA, f"conceitos_parte{k}.json")


def partes():
    """As notas sorteadas em 5 partes de 199 ou 200 notas."""
    arquivos = sorted(glob.glob(os.path.join(piloto.PASTA_XML, "*.xml")))
    random.Random(ner.SEMENTE).shuffle(arquivos)
    return [sorted(arquivos[k::PARTES]) for k in range(PARTES)]


def salvar(dados, caminho):
    """Grava num arquivo temporário e só então troca, para a parte ligar nunca ler um arquivo pela metade."""
    with open(caminho + ".tmp", "w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False, indent=1)
    os.replace(caminho + ".tmp", caminho)


def ajustar_as_palavras(texto, spans):
    """Estende os trechos marcados até as bordas das palavras. Trechos que se sobrepõem viram um só, com a categoria do
    mais longo."""
    ajustados = []
    for inicio, fim, categoria in sorted(spans):
        while inicio > 0 and texto[inicio - 1].isalnum() and texto[inicio].isalnum():
            inicio -= 1
        while fim < len(texto) and texto[fim].isalnum() and texto[fim - 1].isalnum():
            fim += 1
        if ajustados and inicio < ajustados[-1][1]:
            inicio_antes, fim_antes, categoria_antes = ajustados[-1]
            if fim - inicio > fim_antes - inicio_antes:
                categoria_antes = categoria
            ajustados[-1] = (inicio_antes, max(fim, fim_antes), categoria_antes)
        else:
            ajustados.append((inicio, fim, categoria))
    return ajustados


def conceitos_da_nota(item):
    """Texto cru, trechos ajustados às palavras e lista de conceitos de uma nota marcada."""
    texto = ner.texto_cru(os.path.join(piloto.PASTA_XML, item["arquivo"]))
    spans = ajustar_as_palavras(texto, [tuple(s) for s in item["spans"]])
    return texto, spans, ner.lista_de_conceitos(texto, spans)


def treinar_parte(k, divisao, notas, tokenizador):
    """Treina o modelo com as outras partes e marca os conceitos da parte k."""
    import torch
    import transformers

    resto = sorted(a for j, parte in enumerate(divisao, 1) if j != k for a in parte)
    arquivos_validacao = random.Random(ner.SEMENTE).sample(resto, round(ner.FRACAO_VALIDACAO * len(resto)))
    validacao = [notas[a] for a in sorted(arquivos_validacao)]
    treino = [notas[a] for a in resto if a not in arquivos_validacao]
    marcadas = [notas[a] for a in divisao[k - 1]]
    print(f"\n== Parte {k}: {len(treino)} notas de treino, {len(validacao)} de validação, {len(marcadas)} marcadas")
    comeco, pasta = time.time(), os.path.join(PASTA_MODELOS, f"experimento5d_parte{k}")
    historico = ner.treinar_modelo(tokenizador, treino, validacao, pasta)
    modelo = transformers.AutoModelForTokenClassification.from_pretrained(pasta)
    _, medidas_validacao = ner.avaliar_notas(modelo, tokenizador, validacao)
    previstos, medidas_marcadas = ner.avaliar_notas(modelo, tokenizador, marcadas)
    return {"parte": k,
            "protocolo": {"modelo_base": ner.MODELO_BASE, "semente": ner.SEMENTE, "epocas_maximas": ner.EPOCAS,
                          "paciencia": ner.PACIENCIA, "lote": ner.LOTE, "taxa": ner.TAXA,
                          "tokens_por_janela": ner.TOKENS_POR_JANELA, "sobreposicao": ner.SOBREPOSICAO,
                          "torch": torch.__version__, "transformers": transformers.__version__},
            "notas_treino": [n["arquivo"] for n in treino], "notas_validacao": [n["arquivo"] for n in validacao],
            "historico": historico, "minutos": round((time.time() - comeco) / 60, 1),
            "validacao": medidas_validacao, "marcadas": medidas_marcadas,
            "notas": [{"arquivo": n["arquivo"], "spans": previstos[n["arquivo"]],
                       "conceitos": ner.lista_de_conceitos(n["texto"], previstos[n["arquivo"]])}
                      for n in marcadas]}


def treinar():
    import transformers

    transformers.logging.set_verbosity_error()
    tokenizador = transformers.AutoTokenizer.from_pretrained(ner.MODELO_BASE)
    os.makedirs(PASTA, exist_ok=True)
    divisao = partes()
    notas = {a: ner.preparar(tokenizador, a) for parte in divisao for a in parte}
    print(f"{len(notas)} notas em {PARTES} partes de {', '.join(str(len(p)) for p in divisao)}")
    ner.contar_anotacoes(notas.values())
    for k in range(1, len(divisao) + 1):
        if os.path.exists(arquivo_conceitos(k)):
            print(f"\n== Parte {k}: já treinada")
            continue
        dados = treinar_parte(k, divisao, notas, tokenizador)
        salvar(dados, arquivo_conceitos(k))
        for nome, m in (("validação", dados["validacao"]), (f"parte {k} (marcada)", dados["marcadas"])):
            print(f"   {nome:20s} {ner.descrever_marcacao(m)}")
        print(f"   {dados['minutos']} min; conceitos em {relativo(arquivo_conceitos(k))}")


def registros_de_relacoes():
    """O último registro de cada nota já ligada."""
    return {r["nota"]: r for r in ler_jsonl(SAIDA_RELACOES)}


def em_dia(registro, item):
    """Se a nota já foi ligada, sem erro e com o limite atual de conceitos por pedido."""
    if registro.get("erro"):
        return False
    if registro["pedidos"] > 1 or len(registro["conceitos"]) <= CONCEITOS_POR_PEDIDO:
        return True
    texto, spans, conceitos = conceitos_da_nota(item)
    return len(pedacos(texto, mencoes_da_lista(texto, spans, conceitos))) == 1


def esperar_parte(k):
    """As notas marcadas da parte k; espera o treino dela terminar, se for preciso."""
    if not os.path.exists(arquivo_conceitos(k)):
        print(f"\n   esperando o treino da parte {k}...")
        while not os.path.exists(arquivo_conceitos(k)):
            time.sleep(60)
    return ler_json(arquivo_conceitos(k))["notas"]


def juntar_respostas(respostas):
    """Os campos do registro de uma nota pedida em pedaços, sem repetir as relações que mais de um pedaço deu.
    respostas: o que extrair devolveu em cada pedido."""
    relacoes = {}
    for novas, _, _, _ in respostas:
        for r in novas:
            relacoes.setdefault(piloto.chave_da_relacao(r), r)
    return {"relacoes": list(relacoes.values()), "respostas": [crua for _, crua, _, _ in respostas],
            "cortada": any(cortada for _, _, cortada, _ in respostas),
            "tokens": sum(tokens or 0 for _, _, _, tokens in respostas)}


def ligar_nota(item, k, host):
    """O registro das relações de uma nota marcada da parte k. Uma falha fica no campo "erro"."""
    nota = piloto.ler_nota(os.path.join(piloto.PASTA_XML, item["arquivo"]))
    prompts, conceitos = pedidos(item, nota)
    registro = {"nota": item["arquivo"], "parte": k, "conceitos": conceitos, "pedidos": len(prompts)}
    comeco, respostas = time.time(), []
    try:
        for prompt in prompts:
            respostas.append(piloto.extrair(prompt, categorias.MODELO, host))
        registro.update(juntar_respostas(respostas))
    except (OSError, ValueError) as erro:  # sem conexão, erro do servidor ou resposta que não é JSON
        registro.update(juntar_respostas(respostas))
        registro.update(relacoes=[], cortada=None, tokens=None, erro=repr(erro))
    avaliacao = piloto.avaliar(nota, registro["relacoes"], "livre")
    grupos = {piloto.normalizar(c["texto"]): ner.grupos_do_conceito(c) for c in conceitos}
    registro.update(segundos=round(time.time() - comeco, 1), avaliacao=avaliacao,
                    regras=categorias.avaliar_regras(registro["relacoes"], avaliacao["novas"], grupos))
    return registro


def descrever_registro(r):
    a = r["avaliacao"]
    return (f"{r['nota']}: {len(r['conceitos'])} conceitos"
            + (f" em {r['pedidos']} pedaços" if r["pedidos"] > 1 else "")
            + f", {a['relacoes_extraidas']} relações, {a['relacoes_anotadas_achadas_parcial']}/"
              f"{a['relacoes_anotadas']} anotadas achadas ({r['segundos']} s)"
            + (f" ERRO: {r['erro']}" if r.get("erro") else ""))


def ligar(host):
    versao, registros = piloto.versao_do_ollama(host), registros_de_relacoes()
    feitas = sum(not r.get("erro") for r in registros.values())
    print(f"Ollama {versao}; etapa 2 com o {categorias.MODELO}; {feitas} notas já ligadas antes")
    for k in range(1, PARTES + 1):
        itens = esperar_parte(k)
        pendentes = [item for item in itens
                     if item["arquivo"] not in registros or not em_dia(registros[item["arquivo"]], item)]
        print(f"\n== Parte {k}: {len(pendentes)} de {len(itens)} notas para ligar")
        if pendentes:
            piloto.carregar_modelo(categorias.MODELO, host)
        for numero, item in enumerate(pendentes, 1):
            registro = ligar_nota(item, k, host)
            with open(SAIDA_RELACOES, "a", encoding="utf-8") as f:
                f.write(json.dumps(registro, ensure_ascii=False) + "\n")
            print(f"   [{numero}/{len(pendentes)}] {descrever_registro(registro)}")
    print(f"\nRelações em {relativo(SAIDA_RELACOES)}")


def pedacos(texto, mencoes):
    """Pedaços (início, fim) de frases inteiras da nota, com até CONCEITOS_POR_PEDIDO conceitos distintos cada;
    uma frase com mais conceitos que isso é cortada nas vírgulas. mencoes: (início, conceito) de cada menção."""
    def conta(a, b):
        return len({c for p, c in mencoes if a <= p < b})

    def unidades(a, b, separador):
        cortes = [a] + [a + x.end() for x in re.finditer(separador, texto[a:b])] + [b]
        return [(x, y) for x, y in zip(cortes, cortes[1:]) if texto[x:y].strip()]

    frases = []
    for a, b in unidades(0, len(texto), r"[.;!?\n]\s+"):
        frases += unidades(a, b, r",\s+") if conta(a, b) > CONCEITOS_POR_PEDIDO else [(a, b)]
    saida = []
    for a, b in frases:
        if saida and conta(saida[-1][0], b) <= CONCEITOS_POR_PEDIDO:
            saida[-1] = (saida[-1][0], b)
        else:
            saida.append((a, b))
    return saida


def mencoes_da_lista(texto, spans, conceitos):
    """(início, conceito) de cada trecho marcado na nota, com o índice do conceito na lista."""
    indice = {piloto.normalizar(c["texto"]): i for i, c in enumerate(conceitos)}
    mencoes = []
    for a, b, _ in spans:
        t = piloto.normalizar(" ".join(texto[a:b].split()))
        if t in indice:
            mencoes.append((a, indice[t]))
    return mencoes


def pedidos(item, nota):
    """Os pedidos para uma nota e a lista de conceitos dela: a nota inteira, se a lista couber em um pedido, ou um
    pedido por pedaço de frases inteiras."""
    texto, spans, conceitos = conceitos_da_nota(item)
    lista = [(c["texto"], ner.grupos_do_conceito(c)) for c in conceitos]
    if len(conceitos) <= CONCEITOS_POR_PEDIDO:
        return [categorias.prompt_relacoes(nota, lista)], conceitos
    mencoes, prompts = mencoes_da_lista(texto, spans, conceitos), []
    for a, b in pedacos(texto, mencoes):
        no_pedaco = sorted({c for p, c in mencoes if a <= p < b})
        pedaco = {"texto": texto[a:b].replace("\r\n", "\n").strip()}
        prompts.append(categorias.prompt_relacoes(pedaco, [lista[i] for i in no_pedaco]))
    return prompts, conceitos


def categoria_da(chave):
    """A categoria na chave de uma entidade (texto|categoria)."""
    return chave.rsplit("|", 1)[1]


def ponta(texto, conceitos):
    """Chave da entidade de uma ponta da relação: o conceito da lista com o mesmo texto, o primeiro que case ou, sem
    nenhum, o próprio texto."""
    t = piloto.normalizar(texto)
    if t not in conceitos:
        t = next((c for c in conceitos if piloto.casa(c, t, True)), t)
    return f"{t}|{conceitos.get(t, SEM_CATEGORIA)}"


def triplas_da_nota(relacoes, conceitos):
    """Triplas de uma nota no grafo completo e no filtrado, e o texto das pontas sem conceito da lista."""
    grupos = {t: set() if c == "abreviatura" else {c} for t, c in conceitos.items()}
    completo, filtrado, soltas = set(), set(), {}
    for r in relacoes:
        origem, destino = ponta(r["origem"], conceitos), ponta(r["destino"], conceitos)
        for chave, texto in ((origem, r["origem"]), (destino, r["destino"])):
            if categoria_da(chave) == SEM_CATEGORIA:
                soltas[chave] = texto
        if origem == destino:
            continue
        completo.add((origem, r["relacao"], destino))
        situacao = categorias.situacao(r, grupos)
        if situacao == "respeita":
            filtrado.add((origem, r["relacao"], destino))
        elif situacao == "direção trocada":
            filtrado.add((destino, r["relacao"], origem))
    return completo, filtrado, soltas


def chave_experimento1(texto, tag):
    """A chave de entidade do grafo das anotações nos experimentos 1 a 4."""
    return " ".join((texto or "").strip().upper().split()) + "|" + str(tag)


def chave_do_texto(texto, tag):
    """A chave de entidade do grafo do texto, aplicada a uma anotação (nenhuma se o texto normalizado é vazio)."""
    t = piloto.normalizar(html.unescape(texto or ""))
    return f"{t}|{ner.rotulo(tag)}" if t else None


def grafo_das_anotacoes(arquivos, chave):
    """Triplas das anotações, com a chave de entidade dada, e as notas em que cada uma aparece."""
    triplas = collections.defaultdict(set)
    for arquivo in arquivos:
        raiz = ET.parse(arquivo).getroot()
        local = {a.get("id"): chave(a.get("text"), a.get("tag")) for a in raiz.findall(".//annotation")}
        for rel in raiz.findall(".//rel"):
            origem, destino = local.get(rel.get("annotation1")), local.get(rel.get("annotation2"))
            if origem and destino:
                triplas[(origem, rel.get("reltype"), destino)].add(os.path.basename(arquivo))
    return triplas


def vizinhos_de(triplas):
    """Entidades distintas ligadas a cada entidade, em qualquer direção e por qualquer relação."""
    vizinhos = collections.defaultdict(set)
    for origem, _, destino in triplas:
        vizinhos[origem].add(destino)
        vizinhos[destino].add(origem)
    return {e: v - {e} for e, v in vizinhos.items()}  # uma tripla de uma entidade com ela mesma não é vizinho


def estatisticas(triplas):
    """Tamanho e ligações de um grafo dado como {tripla: notas em que ela aparece}."""
    vizinhos = vizinhos_de(triplas)
    pai = {e: e for e in vizinhos}

    def raiz(e):
        while pai[e] != e:
            pai[e] = pai[pai[e]]
            e = pai[e]
        return e

    for origem, _, destino in triplas:
        pai[raiz(origem)] = raiz(destino)
    componentes = collections.Counter(raiz(e) for e in vizinhos)
    graus = [len(v) for v in vizinhos.values()]
    return {"entidades": len(vizinhos), "triplas": len(triplas),
            "tipos": dict(collections.Counter(r for _, r, _ in triplas).most_common()),
            "vizinhos_media": statistics.fmean(graus), "vizinhos_mediana": statistics.median(graus),
            "com_um_vizinho": piloto.fracao(sum(g == 1 for g in graus), len(graus)),
            "maior_componente": piloto.fracao(max(componentes.values()), len(vizinhos)),
            "triplas_em_duas_notas_ou_mais": piloto.fracao(sum(len(n) >= 2 for n in triplas.values()), len(triplas))}


def respostas_no_limite(respostas):
    """Quantas respostas do modelo de linguagem chegaram ao limite de relações por pedido."""
    contagem = 0
    for crua in respostas:
        try:
            contagem += len(json.loads(crua).get("relacoes", [])) >= piloto.MAX_RELACOES
        except (TypeError, ValueError, AttributeError):  # sem resposta, cortada ou que não é um objeto JSON
            pass
    return contagem


def resumir_etapa_2(execucoes):
    """As medidas da etapa 2 num grupo de notas ligadas."""
    respostas = [crua for e in execucoes for crua in e["respostas"]]
    return {**piloto.resumir(execucoes, "livre"), "regras": categorias.resumir_regras(execucoes),
            "pedidos_por_nota": piloto.fracao(len(respostas), len(execucoes)),
            "pedidos_no_limite": piloto.fracao(respostas_no_limite(respostas), len(respostas))}


class NotasMarcadas:
    """As notas das partes prontas: os trechos marcados, o gabarito e a lista de conceitos de cada uma."""

    def __init__(self, partes_lidas):
        self.itens = {n["arquivo"]: n for p in partes_lidas for n in p["notas"]}
        self.brutos, self.ajustados, self.gabarito, self.listas, self.avaliacoes = {}, {}, {}, {}, {}
        for arquivo, n in self.itens.items():
            caminho = os.path.join(piloto.PASTA_XML, arquivo)
            texto, self.ajustados[arquivo], self.listas[arquivo] = conceitos_da_nota(n)
            self.brutos[arquivo] = [tuple(s) for s in n["spans"]]
            self.gabarito[arquivo] = ner.anotacoes_no_texto(caminho, texto)[0]
            self.avaliacoes[arquivo] = {"avaliacao_conceitos": categorias.avaliar_conceitos(
                piloto.ler_nota(caminho), self.listas[arquivo])}

    def medir_marcacao(self, notas):
        """A marcação contra as anotações, com os trechos do modelo e com os ajustados às palavras."""
        gabarito = {a: self.gabarito[a] for a in notas}
        return {forma: ner.medidas({a: previstos[a] for a in notas}, gabarito)
                for forma, previstos in (("trechos do modelo", self.brutos), ("ajustados às palavras", self.ajustados))}


def agrupar_notas(marcadas, do_piloto, partes_lidas):
    """Os grupos de notas em que as medidas são dadas."""
    sem_o_piloto = sorted(set(marcadas.itens) - do_piloto)
    tamanho = {a: len(marcadas.listas[a]) for a in sem_o_piloto}
    return {"sem o piloto": sem_o_piloto, "piloto": sorted(set(marcadas.itens) & do_piloto),
            "sem o piloto, inteiras": [a for a in sem_o_piloto if tamanho[a] <= CONCEITOS_POR_PEDIDO],
            "sem o piloto, em pedaços": [a for a in sem_o_piloto if tamanho[a] > CONCEITOS_POR_PEDIDO],
            **{f"parte {p['parte']}": sorted(n["arquivo"] for n in p["notas"]) for p in partes_lidas}}


def comparar_religadas(marcadas, ligadas, sem_o_piloto):
    """As notas ligadas inteiras, quando o limite de conceitos por pedido era maior, e de novo em pedaços: as notas e as
    medidas das duas formas."""
    antes = {r["nota"]: r for r in ler_jsonl(SAIDA_RELACOES)
             if r["nota"] in marcadas.itens and not r.get("erro") and not em_dia(r, marcadas.itens[r["nota"]])}
    religadas = [a for a in sem_o_piloto if a in antes and a in ligadas]
    if not religadas:
        return [], {}
    return religadas, {"mesmas notas, inteiras": resumir_etapa_2([antes[a] for a in religadas]),
                       "mesmas notas, em pedaços": resumir_etapa_2([ligadas[a] for a in religadas])}


class GrafoDoTexto:
    """As triplas das notas ligadas e as entidades, com o texto mais comum e as notas em que aparecem.
    listas: {nota: conceitos}; ligadas: {nota: registro das relações}; fora: categorias que não entram no grafo."""

    def __init__(self, listas, ligadas, fora=frozenset()):
        self.completo, self.filtrado = collections.defaultdict(set), collections.defaultdict(set)
        self.formas = collections.defaultdict(collections.Counter)
        self.notas_da_entidade = collections.defaultdict(set)
        self.fora = fora
        for arquivo, lista in sorted(listas.items()):
            for c in lista:
                if c["categoria"] not in fora:
                    self.contar_entidade(f"{piloto.normalizar(c['texto'])}|{c['categoria']}", c["texto"], arquivo)
            if arquivo in ligadas:
                self.juntar_triplas(arquivo, ligadas[arquivo]["relacoes"], lista)
        self.vizinhos = {"completo": vizinhos_de(self.completo), "filtrado": vizinhos_de(self.filtrado)}

    def contar_entidade(self, chave, texto, arquivo):
        self.formas[chave][texto] += 1
        self.notas_da_entidade[chave].add(arquivo)

    def juntar_triplas(self, arquivo, relacoes, lista):
        conceitos = {piloto.normalizar(c["texto"]): c["categoria"] for c in lista}
        completo, filtrado, soltas = triplas_da_nota(relacoes, conceitos)
        for triplas, da_nota in ((self.completo, completo), (self.filtrado, filtrado)):
            for t in da_nota:
                if not {categoria_da(t[0]), categoria_da(t[2])} & self.fora:
                    triplas[t].add(arquivo)
        for chave, texto in soltas.items():
            self.contar_entidade(chave, texto, arquivo)

    def entidades(self):
        return {chave: {"texto": self.formas[chave].most_common(1)[0][0], "categoria": categoria_da(chave),
                        "ocorrencias": len(notas), "notas": sorted(notas),
                        "vizinhos_completo": len(self.vizinhos["completo"].get(chave, ())),
                        "vizinhos_filtrado": len(self.vizinhos["filtrado"].get(chave, ()))}
                for chave, notas in sorted(self.notas_da_entidade.items())}

    def contar_categorias(self):
        """Quantas entidades de cada categoria há em todas as notas e em cada grafo."""
        def contar(chaves):
            return dict(collections.Counter(map(categoria_da, chaves)).most_common())
        return {"todas as entidades": contar(sorted(self.notas_da_entidade)),
                **{f"no grafo {nome}": contar(vizinhos) for nome, vizinhos in self.vizinhos.items()}}

    def gravar(self, pasta):
        os.makedirs(pasta, exist_ok=True)
        for nome, triplas in (("completo", self.completo), ("filtrado", self.filtrado)):
            with open(os.path.join(pasta, f"grafo_{nome}.tsv"), "w", encoding="utf-8", newline="\n") as f:
                f.writelines(f"{origem}\t{tipo}\t{destino}\n" for origem, tipo, destino in sorted(triplas))
        salvar(self.entidades(), os.path.join(pasta, "entidades.json"))


def ler_referencia_5c():
    """As medidas do experimento 5c, para comparar, e os dados dele (nada se ele não foi rodado)."""
    if not os.path.exists(ner.SAIDA_JSON):
        return None, None
    dados = ler_json(ner.SAIDA_JSON)
    referencia = {"marcacao": dados["teste"]["medidas"], "etapa_1": dados["teste"]["etapa_1"],
                  "etapa_2": dados.get("ligar", {}).get("resumo")}
    if referencia["etapa_2"]:
        respostas = [e["resposta"] for e in dados["ligar"]["execucoes"]]
        referencia["etapa_2"] = {**referencia["etapa_2"], "pedidos_por_nota": 1.0,
                                 "pedidos_no_limite": piloto.fracao(respostas_no_limite(respostas), len(respostas))}
    return referencia, dados


def epoca_escolhida(historico):
    return max(historico, key=lambda h: h["validacao"]["posicao_e_categoria"]["f1"])["epoca"]


def resumir_parte(p):
    return {"parte": p["parte"], "notas_treino": len(p["notas_treino"]), "notas_validacao": len(p["notas_validacao"]),
            "notas_marcadas": len(p["notas"]), "epocas": len(p["historico"]),
            "epoca_escolhida": epoca_escolhida(p["historico"]), "minutos": p["minutos"],
            "validacao": p["validacao"], "marcadas": p["marcadas"]}


def linha_do_5c(dados_5c):
    """A linha do experimento 5c na tabela da marcação."""
    validacao, teste = len(dados_5c["protocolo"]["notas_validacao"]), len(dados_5c["teste"]["notas"])
    return (f"piloto no 5c ({teste} notas)", sum(len(p) for p in partes()) - validacao - teste, validacao, teste,
            epoca_escolhida(dados_5c["historico"]), round(dados_5c["minutos_de_treino"]),
            {"trechos do modelo": dados_5c["teste"]["medidas"]})


def imprimir_marcacao(dados, grupos, dados_5c):
    pct, marcacao = piloto.pct, dados["marcacao"]
    print("\n== Marcação de conceitos: trechos com a mesma posição e categoria das anotações")
    print(f"   {'':26s}{'treino':>7s}{'validação':>10s}{'marcadas':>9s}{'época':>6s}{'min':>5s}{'F1':>7s}"
          f"{'| ajustados às palavras:':>25s}{'precisão':>9s}{'revocação':>10s}{'F1':>7s}{'(só posição)':>13s}")
    linhas = [(f"parte {p['parte']}", p["notas_treino"], p["notas_validacao"], p["notas_marcadas"],
               p["epoca_escolhida"], round(p["minutos"]), marcacao[f"parte {p['parte']}"]) for p in dados["partes"]]
    linhas += [(f"{nome} ({len(grupos[nome])} notas)", "", "", "", "", "", marcacao[nome]) for nome in PRINCIPAIS]
    if dados_5c:
        linhas.append(linha_do_5c(dados_5c))
    for rotulo_linha, treino, validacao, n_marcadas, epoca, minutos, m in linhas:
        ajustado, colunas = m.get("ajustados às palavras"), ""
        if ajustado:
            completa = ajustado["posicao_e_categoria"]
            colunas = (f"{pct(completa['precisao']):>9s}{pct(completa['revocacao']):>10s}{pct(completa['f1']):>7s}"
                       f"{pct(ajustado['so_posicao']['f1']):>13s}")
        print(f"   {rotulo_linha:26s}{treino:>7}{validacao:>10}{n_marcadas:>9}{epoca:>6}{minutos:>5}"
              f"{pct(m['trechos do modelo']['posicao_e_categoria']['f1']):>7s}{'':25s}{colunas}")


def imprimir_etapa_1(etapa_1, referencia_5c):
    pct = piloto.pct
    print("\n== Etapa 1: a lista de conceitos (trechos ajustados às palavras)")
    print(f"   {'notas':26s}{'conceitos/nota':>15s}{'anotados na lista':>19s}{'(exata)':>9s}{'categoria certa':>17s}")
    linhas = [(f"{nome} ({etapa_1[nome]['notas']})", etapa_1[nome]) for nome in PRINCIPAIS]
    if referencia_5c:
        linhas.append(("piloto no 5c (20)", referencia_5c["etapa_1"]))
    for rotulo_linha, r in linhas:
        print(f"   {rotulo_linha:26s}{r['conceitos_listados_por_nota'] or 0:15.1f}"
              f"{pct(r['anotados_na_lista_parcial']):>19s}{pct(r['anotados_na_lista_exata']):>9s}"
              f"{pct(r['categoria_certa']):>17s}")


def imprimir_linha_da_etapa_2(rotulo_linha, r):
    pct = piloto.pct
    if not r["notas"]:
        print(f"   {rotulo_linha:34s}    (nenhuma nota ligada ainda)")
        return
    print(f"   {rotulo_linha:34s}{r['pedidos_por_nota']:13.1f}{pct(r['pedidos_no_limite']):>10s}"
          f"{r['relacoes_por_nota']:14.1f}{pct(r['relacoes_anotadas_achadas_parcial']):>18s}"
          f"{pct(r['relacoes_anotadas_achadas_exata']):>9s}{pct(r['negacoes_achadas_parcial']):>10s}"
          f"{pct(r['relacoes_novas']):>8s}{r['segundos_por_nota']:8.0f}{r['respostas_cortadas']:>10}")


def imprimir_etapa_2(etapa_2, referencia_5c, tamanhos_das_religadas):
    print(f"\n== Etapa 2: as relações do {categorias.MODELO} (no limite: pedidos com {piloto.MAX_RELACOES} relações"
          f" na resposta, o limite)")
    print(f"   {'notas':34s}{'pedidos/nota':>13s}{'no limite':>10s}{'relações/nota':>14s}{'anotadas achadas':>18s}"
          f"{'(exata)':>9s}{'negações':>10s}{'novas':>8s}{'s/nota':>8s}{'cortadas':>10s}")
    for nome in ("sem o piloto", "sem o piloto, inteiras", "sem o piloto, em pedaços", "piloto"):
        imprimir_linha_da_etapa_2(f"{nome} ({etapa_2[nome]['notas']})", etapa_2[nome])
    if referencia_5c and referencia_5c["etapa_2"]:
        imprimir_linha_da_etapa_2("piloto no 5c (20)", referencia_5c["etapa_2"])
    if tamanhos_das_religadas:
        print(f"   as {len(tamanhos_das_religadas)} notas sem o piloto com {min(tamanhos_das_religadas)} a"
              f" {max(tamanhos_das_religadas)} conceitos, ligadas inteiras e de novo em pedaços:")
        for forma in ("inteiras", "em pedaços"):
            imprimir_linha_da_etapa_2(f"   {forma}", etapa_2[f"mesmas notas, {forma}"])
    print(f"\n   regras de categoria (fração das relações){''.join(f'{s:>17s}' for s in categorias.SITUACOES)}")
    for nome in PRINCIPAIS:
        for grupo, r in etapa_2[nome]["regras"].items():
            rotulo_linha = f"{nome}, {grupo} ({r['relacoes']})"
            print(f"   {rotulo_linha:43s}{''.join(f'{piloto.pct(r[s]):>17s}' for s in categorias.SITUACOES)}")


def imprimir_grafos(grafos, por_categoria, n_notas):
    pct = piloto.pct
    print(f"\n== Grafos das {n_notas} notas ligadas")
    print(f"   {'grafo':34s}{'entidades':>10s}{'triplas':>9s}{'tipos':>6s}{'vizinhos':>9s}{'(mediana)':>10s}"
          f"{'um vizinho':>11s}{'maior parte ligada':>19s}{'triplas em 2+ notas':>20s}")
    for nome, g in grafos.items():
        print(f"   {nome:34s}{g['entidades']:10d}{g['triplas']:9d}{len(g['tipos']):6d}{g['vizinhos_media']:9.1f}"
              f"{g['vizinhos_mediana']:10.0f}{pct(g['com_um_vizinho']):>11s}{pct(g['maior_componente']):>19s}"
              f"{pct(g['triplas_em_duas_notas_ou_mais']):>20s}")
    for nome in ("do texto, completo", "do texto, filtrado"):
        print(f"   tipos no grafo {nome}: {grafos[nome]['tipos']}")
    for nome, contagem in por_categoria.items():
        print(f"   entidades por categoria, {nome}: {contagem}")


def medir(marcadas, ligadas, grupos):
    """As medidas da marcação, da etapa 1 e da etapa 2 em cada grupo de notas."""
    return {"marcacao": {nome: marcadas.medir_marcacao(notas) for nome, notas in grupos.items()},
            "etapa_1": {nome: {"notas": len(notas),
                               **categorias.resumir_conceitos([marcadas.avaliacoes[a] for a in notas])}
                        for nome, notas in grupos.items()},
            "etapa_2": {nome: resumir_etapa_2([ligadas[a] for a in notas if a in ligadas])
                        for nome, notas in grupos.items()}}


def medir_grafos(grafo, ligadas):
    """O tamanho e as ligações dos grafos do texto e, nas mesmas notas, do grafo das anotações."""
    arquivos = [os.path.join(piloto.PASTA_XML, a) for a in sorted(ligadas)]
    return {"do texto, completo": estatisticas(grafo.completo), "do texto, filtrado": estatisticas(grafo.filtrado),
            "das anotações (chave do exp. 1)": estatisticas(grafo_das_anotacoes(arquivos, chave_experimento1)),
            "das anotações (mesma chave)": estatisticas(grafo_das_anotacoes(arquivos, chave_do_texto))}


def ler_partes_prontas():
    prontas = [arquivo_conceitos(k) for k in range(1, PARTES + 1) if os.path.exists(arquivo_conceitos(k))]
    if not prontas:
        sys.exit("Nenhuma parte treinada ainda: rode antes a parte treinar.")
    return [ler_json(arquivo) for arquivo in prontas]


def montar():
    partes_lidas = ler_partes_prontas()
    marcadas, registros = NotasMarcadas(partes_lidas), registros_de_relacoes()
    ligadas = {a: r for a, r in registros.items() if a in marcadas.itens and em_dia(r, marcadas.itens[a])}
    do_piloto = {os.path.basename(a) for a in ner.divisao()[2]}
    if len(marcadas.itens) < sum(len(p) for p in partes()) or len(ligadas) < len(marcadas.itens):
        print(f"Atenção: resultado parcial. {len(marcadas.itens)} notas marcadas, {len(ligadas)} ligadas sem erro")

    grafo = GrafoDoTexto(marcadas.listas, ligadas)
    grafo.gravar(PASTA)
    grupos = agrupar_notas(marcadas, do_piloto, partes_lidas)
    religadas, medidas_das_religadas = comparar_religadas(marcadas, ligadas, grupos["sem o piloto"])
    referencia_5c, dados_5c = ler_referencia_5c()
    dados = {"notas": {"marcadas": len(marcadas.itens), "ligadas_sem_erro": len(ligadas),
                       "com_erro": sorted(a for a, r in registros.items() if r.get("erro")),
                       "do_piloto": sorted(do_piloto)},
             "partes": [resumir_parte(p) for p in partes_lidas], **medir(marcadas, ligadas, grupos),
             "grafos": medir_grafos(grafo, ligadas), "categorias_das_entidades": grafo.contar_categorias(),
             "referencia_5c": referencia_5c}
    dados["etapa_2"].update(medidas_das_religadas)
    salvar(dados, SAIDA_JSON)

    imprimir_marcacao(dados, grupos, dados_5c)
    imprimir_etapa_1(dados["etapa_1"], referencia_5c)
    imprimir_etapa_2(dados["etapa_2"], referencia_5c, [len(marcadas.listas[a]) for a in religadas])
    imprimir_grafos(dados["grafos"], dados["categorias_das_entidades"], len(ligadas))
    print(f"\nGrafos e entidades em {relativo(PASTA)}; medidas em {relativo(SAIDA_JSON)}")


def main():
    argumentos = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    argumentos.add_argument("parte", choices=("treinar", "ligar", "montar"))
    argumentos.add_argument("--host", default="http://127.0.0.1:11434", help="endereço do Ollama (parte ligar)")
    args = argumentos.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    if args.parte == "treinar":
        treinar()
    elif args.parte == "ligar":
        ligar(args.host)
    else:
        montar()


if __name__ == "__main__":
    main()
