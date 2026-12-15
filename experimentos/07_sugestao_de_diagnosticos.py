"""
Experimento 7: sugestão de diagnósticos para uma nota nova.

Validação cruzada nas 5 partes do experimento 5d. Os conceitos vêm do BioBERTpt que não viu a nota, as doenças escritas
nela ficam escondidas, e o gabarito são as doenças anotadas e não negadas. Compara popularidade, coocorrência nas notas,
consulta ao grafo, TransE, ComplEx, RotatE e Node2Vec, no grafo das anotações e no do texto.

Saídas: results/experimento7/ e results/experimento7_resultados.json

Uso (ambiente conda):
    python experimentos/07_sugestao_de_diagnosticos.py avaliar              # continua de onde parou
    python experimentos/07_sugestao_de_diagnosticos.py avaliar --rapido     # testa o código
    python experimentos/07_sugestao_de_diagnosticos.py comparar             # a tabela final
    python experimentos/07_sugestao_de_diagnosticos.py treinar              # modelo final, com todas as notas
    python experimentos/07_sugestao_de_diagnosticos.py sugerir nota.txt     # sugestões para uma nota (.txt ou .xml)
"""
import argparse
import collections
import functools
import glob
import os
import re
import statistics
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
import pykeen
import torch
from pykeen.triples import TriplesFactory

from comum import RAIZ, carregar, ler_json, preparar_terminal, relativo, salvar_json

PASTA = os.path.join(RAIZ, "results", "experimento7")
SAIDA_JSON = os.path.join(RAIZ, "results", "experimento7_resultados.json")
PASTA_GRAFOS = os.path.join(RAIZ, "results", "experimento5g", "prontas")
MODELO_DE_CONCEITOS = os.path.expanduser("~/tcc_modelos/experimento5d_parte1")
SUGESTOES = 10
POSICOES = (1, 3, 5, 10)
REAMOSTRAS = 2000

ENTRADAS = {"todos os conceitos": ("sinal_sintoma", "exame", "medicamento", "procedimento"),
            "só sinais, sintomas e exames": ("sinal_sintoma", "exame")}
# A negação vale até o fim da frase, no máximo a esta distância; estas palavras negam o que vem antes delas
ESCOPO_DA_NEGACAO = 60
NEGAM_PARA_TRAS = {"AUSENTE", "AUSENTES", "NEGATIVO", "NEGATIVA", "NEGATIVOS", "NEGATIVAS"}
FIM_DA_FRASE = re.compile(r"[.;:!?\n]")

# As perguntas feitas ao modelo para cada conceito da nota: (tipo de ligação, ponta em que a doença fica)
CONSULTAS_5G = (("associado_a", "destino"), ("associado_a", "origem"), ("trata", "destino"),
                ("tem_resultado", "destino"))
GRAFOS = {
    "anotacoes": {"nome": "anotações", "resultados": "experimento1_ampliado_resultados.json",
                  "consultas": (("associated_with", "destino"), ("associated_with", "origem"))},
    "5g_completo": {"nome": "5g completo", "resultados": "experimento6_completo_resultados.json",
                    "consultas": CONSULTAS_5G, "arquivo": "grafo_completo.tsv", "indice": 0},
    "5g_filtrado": {"nome": "5g filtrado", "resultados": "experimento6_filtrado_resultados.json",
                    "consultas": CONSULTAS_5G, "arquivo": "grafo_filtrado.tsv", "indice": 1},
}
MODELOS = {"TransE": ("TransE", 64), "ComplEx": ("ComplEx", 64), "RotatE": ("RotatE", 64)}
MODELO_FINAL = ("5g_completo", "RotatE")

# Node2Vec, com os valores de src/embeddings.py e os padrões do GDS (janela 10, 5 negativos, p = q = 1)
N2V_DIMENSAO, N2V_PASSOS, N2V_CAMINHADAS, N2V_JANELA, N2V_NEGATIVOS = 64, 10, 10, 10, 5
N2V_EPOCAS, N2V_LOTE, N2V_TAXA = 3, 4096, 0.01

# Treino e avaliação dos modelos: os do experimento 1; conceitos e ligações das notas: os dos experimentos 5
retreino = carregar("01_retreino_kge.py")
g5 = carregar("05g_grafo_do_texto_27b.py")
bancada, piloto, grafo = g5.bancada, g5.piloto, g5.grafo
categorias, ner = grafo.categorias, grafo.ner


@functools.cache
def casa(a, b):
    return piloto.casa(a, b, True)


# As notas
def trechos_negados(texto, spans):
    """Os trechos que a nota nega: os que vêm logo depois de uma palavra de negação, na mesma frase, ou logo antes
    de "ausente" e parecidas."""
    negados, outros = set(), [s for s in spans if s[2] != "negacao"]
    for inicio, fim, _ in (s for s in spans if s[2] == "negacao"):
        para_tras = piloto.normalizar(texto[inicio:fim]) in NEGAM_PARA_TRAS
        for s in outros:
            do_lado_negado = s[1] <= inicio if para_tras else fim <= s[0]
            entre = texto[s[1]:inicio] if para_tras else texto[fim:s[0]]
            if do_lado_negado and len(entre) <= ESCOPO_DA_NEGACAO and not FIM_DA_FRASE.search(entre):
                negados.add(s)
    return negados


def conceitos_da_nota(texto, spans):
    """Os textos normalizados dos conceitos que a nota não nega, por categoria."""
    negados, saida = trechos_negados(texto, spans), collections.defaultdict(set)
    for s in spans:
        conceito = piloto.normalizar(texto[s[0]:s[1]])
        if conceito and s not in negados:
            saida[s[2]].add(conceito)
    return saida


def diagnosticos_anotados(caminho):
    """As doenças que os anotadores marcaram na nota sem negar, cada uma com as suas formas (o texto e a sigla por
    extenso)."""
    raiz = ET.parse(caminho).getroot()
    negadas = {r.get("annotation2") for r in raiz.findall(".//rel") if r.get("reltype") == "negation_of"}
    saida = set()
    for a in raiz.findall(".//annotation"):
        if a.get("id") not in negadas and "doenca" in categorias.grupos(a.get("tag")):
            formas = {piloto.normalizar(a.get("text") or ""), piloto.normalizar(a.get("abbr") or "")} - {""}
            if formas:
                saida.add(frozenset(formas))
    return saida


def ler_notas():
    notas = {}
    for k in range(1, grafo.PARTES + 1):
        for item in g5.notas_da_parte(k):
            n = bancada.nota_marcada(item)
            notas[item["arquivo"]] = {"arquivo": item["arquivo"], "parte": k, "caminho": n["caminho"],
                                      "lista": n["lista"], "conceitos": conceitos_da_nota(n["texto"], n["spans"]),
                                      "diagnosticos": diagnosticos_anotados(n["caminho"])}
    return notas


def entradas(conceitos, variante):
    return sorted(set().union(*(conceitos.get(c, set()) for c in ENTRADAS[variante])))


def triplas_das_anotacoes(notas):
    por_nota = {}
    for arquivo, n in notas.items():
        raiz = ET.parse(n["caminho"]).getroot()
        local = {a.get("id"): retreino.chave(a.get("text"), a.get("tag")) for a in raiz.findall(".//annotation")}
        pares = ((local.get(r.get("annotation1")), r.get("reltype"), local.get(r.get("annotation2")))
                 for r in raiz.findall(".//rel"))
        por_nota[arquivo] = {t for t in pares if t[0] and t[2]}
    return por_nota


def triplas_do_texto(notas, g):
    """As ligações de cada nota que estão no grafo g do experimento 5g."""
    with open(os.path.join(PASTA_GRAFOS, GRAFOS[g]["arquivo"]), encoding="utf-8") as f:
        no_grafo = {tuple(linha.rstrip("\r\n").split("\t")) for linha in f if linha.strip()}
    registros, por_nota = g5.registros_de_relacoes(), {}
    for arquivo, n in notas.items():
        lista = {piloto.normalizar(c["texto"]): c["categoria"] for c in n["lista"]}
        da_nota = grafo.triplas_da_nota(registros[arquivo]["relacoes"], lista)[GRAFOS[g]["indice"]]
        por_nota[arquivo] = set(da_nota) & no_grafo
    return por_nota


def triplas_por_nota(notas, g):
    return triplas_das_anotacoes(notas) if g == "anotacoes" else triplas_do_texto(notas, g)


def texto_da(entidade):
    return piloto.normalizar(entidade.split("|", 1)[0])


def e_doenca(entidade):
    categoria = entidade.split("|", 1)[1]
    return "doenca" in categorias.grupos(categoria) or categoria == "doenca"


# As pontuações
def indice_das_doencas(entidade_para_id):
    """Os textos das doenças do grafo e, em ordem, os ids das entidades de cada texto (e onde cada texto começa)."""
    por_texto = collections.defaultdict(list)
    for e, i in entidade_para_id.items():
        if e_doenca(e):
            por_texto[texto_da(e)].append(i)
    candidatos = sorted(por_texto)
    ids = np.array([i for t in candidatos for i in por_texto[t]])
    inicios = np.cumsum([0] + [len(por_texto[t]) for t in candidatos[:-1]])
    return candidatos, ids, inicios


def indice_das_entradas(entidade_para_id, textos):
    """Os ids das entidades que não são doenças, para cada texto de conceito pedido."""
    por_texto = collections.defaultdict(list)
    for e, i in entidade_para_id.items():
        if texto_da(e) in textos and not e_doenca(e):
            por_texto[texto_da(e)].append(i)
    return por_texto


def vetores_kge(modelo, relacao_para_id, consultas, ids_de, ids_doencas, inicios):
    """Para cada conceito, a pontuação de cada doença: a melhor entre as perguntas feitas ao modelo, em desvios padrão
    em relação às doenças daquela pergunta."""
    destino = [relacao_para_id[r] for r, lado in consultas if lado == "destino" and r in relacao_para_id]
    origem = [relacao_para_id[r] for r, lado in consultas if lado == "origem" and r in relacao_para_id]
    modelo.eval()
    saida = {}
    with torch.no_grad():
        for texto, ids in ids_de.items():
            linhas = []
            if destino:
                linhas.append(modelo.score_t(torch.tensor([[e, r] for e in ids for r in destino])))
            if origem:
                linhas.append(modelo.score_h(torch.tensor([[r, e] for e in ids for r in origem])))
            pontos = torch.cat(linhas)[:, torch.as_tensor(ids_doencas)].numpy()
            z = (pontos - pontos.mean(1, keepdims=True)) / (pontos.std(1, keepdims=True) + 1e-9)
            saida[texto] = np.maximum.reduceat(z.max(0), inicios)
    return saida


def treinar_kge(triplas, g, rotulo, semente, max_epocas, tentativas=3):
    """Treina com a configuração já escolhida. Se a validação ficar perto do acaso, troca a semente."""
    config = ler_json(os.path.join(RAIZ, "results", GRAFOS[g]["resultados"]))["resumo"][rotulo]["configuracao"]
    fabrica = TriplesFactory.from_labeled_triples(triples=np.array(sorted(triplas), dtype=str))
    treino, validacao = fabrica.split([0.9, 0.1], random_state=retreino.SEMENTE_DIVISAO)
    acaso = retreino.referencia_ao_acaso(treino.num_entities)["MRR"]
    nome, dimensao = MODELOS[rotulo]
    for tentativa in range(tentativas):
        modelo, info = retreino.treinar(nome, dimensao, config, semente + tentativa, treino, validacao, max_epocas)
        if (info["mrr_validacao"] or 0) >= 5 * acaso:
            break
    return modelo, treino, {**info, "configuracao": config, "tentativas": tentativa + 1}


def vizinhanca(triplas):
    """As entidades em ordem, {entidade: índice} e os índices dos vizinhos de cada uma, sem direção."""
    entidades = sorted({x for o, _, d in triplas for x in (o, d)})
    indice = {e: i for i, e in enumerate(entidades)}
    vizinhos = [set() for _ in entidades]
    for o, _, d in triplas:
        vizinhos[indice[o]].add(indice[d])
        vizinhos[indice[d]].add(indice[o])
    return entidades, indice, vizinhos


def caminhar(vizinhos, grau, gerador):
    """Caminhadas ao acaso pelo grafo, uma por linha, com N2V_CAMINHADAS a partir de cada entidade."""
    inicio = np.concatenate([[0], np.cumsum(grau)[:-1]])
    adjacentes = np.array([x for v in vizinhos for x in sorted(v)])
    atual = np.tile(np.arange(len(vizinhos)), N2V_CAMINHADAS)
    caminhadas = [atual]
    for _ in range(N2V_PASSOS - 1):
        atual = adjacentes[inicio[atual] + gerador.integers(0, grau[atual])]
        caminhadas.append(atual)
    return np.stack(caminhadas, axis=1)


def pares_de_contexto(caminhadas):
    """Os pares (centro, contexto) das entidades a menos de N2V_JANELA passos uma da outra, nos dois sentidos."""
    antes = np.concatenate([caminhadas[:, :-d].ravel() for d in range(1, N2V_JANELA)])
    depois = np.concatenate([caminhadas[:, d:].ravel() for d in range(1, N2V_JANELA)])
    return np.concatenate([antes, depois]), np.concatenate([depois, antes])


def perda_skip_gram(centros, contextos, negativos):
    """centros e contextos: um vetor por par; negativos: N2V_NEGATIVOS vetores por par."""
    positivo = torch.nn.functional.logsigmoid((centros * contextos).sum(1))
    negativo = torch.nn.functional.logsigmoid(-(centros.unsqueeze(1) * negativos).sum(2)).sum(1)
    return -(positivo + negativo).mean()


def treinar_node2vec(triplas, semente, epocas=N2V_EPOCAS):
    """{entidade: índice} e os vetores: caminhadas ao acaso e skip-gram com amostragem negativa."""
    entidades, indice, vizinhos = vizinhanca(triplas)
    grau = np.array([len(v) for v in vizinhos])
    gerador = np.random.default_rng(semente)
    torch.manual_seed(semente)
    centros, contextos = pares_de_contexto(caminhar(vizinhos, grau, gerador))

    entrada = torch.nn.Embedding(len(entidades), N2V_DIMENSAO, sparse=True)
    saida = torch.nn.Embedding(len(entidades), N2V_DIMENSAO, sparse=True)
    torch.nn.init.normal_(entrada.weight, std=0.1)
    torch.nn.init.normal_(saida.weight, std=0.1)
    otimizador = torch.optim.SparseAdam([*entrada.parameters(), *saida.parameters()], lr=N2V_TAXA)
    pesos = torch.as_tensor(grau.astype(float) ** 0.75)
    for _ in range(epocas):
        ordem = gerador.permutation(len(centros))
        for i in range(0, len(ordem), N2V_LOTE):
            lote = ordem[i:i + N2V_LOTE]
            negativos = torch.multinomial(pesos, len(lote) * N2V_NEGATIVOS, replacement=True)
            perda = perda_skip_gram(entrada(torch.as_tensor(centros[lote])), saida(torch.as_tensor(contextos[lote])),
                                    saida(negativos.view(len(lote), N2V_NEGATIVOS)))
            otimizador.zero_grad()
            perda.backward()
            otimizador.step()
    vetores = entrada.weight.detach().numpy()
    return indice, vetores / np.linalg.norm(vetores, axis=1, keepdims=True)


def vetores_node2vec(vetores, ids_de, ids_doencas, inicios):
    """Para cada conceito, o cosseno com cada doença (os vetores já têm comprimento 1)."""
    saida = {}
    for texto, ids in ids_de.items():
        saida[texto] = np.maximum.reduceat((vetores[ids] @ vetores[ids_doencas].T).max(0), inicios)
    return saida


def vetores_do_grafo(triplas, candidatos, textos):
    """Para cada conceito, em quantas ligações do grafo ele aparece com cada doença."""
    posicao = {c: i for i, c in enumerate(candidatos)}
    saida = {}
    for o, _, d in triplas:
        for a, b in ((texto_da(o), texto_da(d)), (texto_da(d), texto_da(o))):
            if a in textos and b in posicao:
                saida.setdefault(a, np.zeros(len(candidatos)))[posicao[b]] += 1
    return saida


def contagens(notas):
    """Em quantas notas cada doença aparece, em quantas cada conceito aparece, e cada par junto."""
    popularidade, ocorrencias = collections.Counter(), collections.Counter()
    juntos = collections.defaultdict(collections.Counter)
    for n in notas:
        doencas = n["conceitos"].get("doenca", set())
        conceitos = entradas(n["conceitos"], "todos os conceitos")
        popularidade.update(doencas)
        ocorrencias.update(conceitos)
        for c in conceitos:
            juntos[c].update(doencas)
    return popularidade, ocorrencias, juntos


def vetores_de_coocorrencia(candidatos, ocorrencias, juntos, textos):
    """Para cada conceito, a chance de cada doença aparecer numa nota que tem o conceito."""
    posicao = {c: i for i, c in enumerate(candidatos)}
    saida = {}
    for t in textos & set(juntos):
        v = np.zeros(len(candidatos))
        for d, n in juntos[t].items():
            if d in posicao:
                v[posicao[d]] = n / ocorrencias[t]
        saida[t] = v
    return saida


# As sugestões
def escolher(pontos, candidatos, na_nota):
    """As doenças com a maior pontuação, sem o que já está na entrada e sem duas grafias da mesma doença."""
    sugeridas = []
    for i in np.argsort(-pontos, kind="stable"):
        c = candidatos[i]
        if any(casa(c, e) for e in na_nota) or any(casa(c, s) for s in sugeridas):
            continue
        sugeridas.append(c)
        if len(sugeridas) == SUGESTOES:
            break
    return sugeridas


def medir(sugeridas, ocultos, comuns):
    """Posição do primeiro acerto, fração das doenças do gabarito achadas e se houve acerto fora das mais comuns."""
    acertos = [any(casa(s, f) for g in ocultos for f in g) for s in sugeridas]
    return {"posicao": acertos.index(True) + 1 if any(acertos) else None,
            "cobertura": sum(any(casa(s, f) for s in sugeridas for f in g) for g in ocultos) / len(ocultos),
            "fora_dos_comuns": any(a and not any(casa(s, c) for c in comuns) for s, a in zip(sugeridas, acertos))}


def doencas_ocultas(diagnosticos, na_nota):
    """As doenças anotadas que não aparecem entre os conceitos de entrada."""
    return [g for g in diagnosticos if not any(casa(f, e) for f in g for e in na_nota)]


def sugerir_para(na_nota, candidatos, desempate, por_entrada):
    """As sugestões para uma nota e quantos conceitos dela o método conhece. por_entrada: {conceito: pontuação de cada
    doença}; sem ele, a sugestão é a popularidade."""
    if por_entrada is None:
        return escolher(desempate, candidatos, na_nota), len(na_nota)
    vetores = [por_entrada[e] for e in na_nota if e in por_entrada]
    if not vetores:
        return [], 0
    return escolher(np.mean(vetores, axis=0) + 1e-6 * desempate, candidatos, na_nota), len(vetores)


class NotasNovas:
    """As notas da parte k como notas novas, e o que as outras notas dizem das doenças."""

    def __init__(self, k, notas, fora):
        self.k = k
        self.teste = [n for n in notas.values() if n["parte"] == k and n["diagnosticos"] and n["arquivo"] not in fora]
        self.textos = set().union(*(entradas(n["conceitos"], "todos os conceitos") for n in self.teste))
        outras = [n for n in notas.values() if n["parte"] != k]
        self.popularidade, self.ocorrencias, self.juntos = contagens(outras)
        self.doencas = sorted(self.popularidade)
        self.comuns = escolher(np.array([self.popularidade[c] for c in self.doencas], dtype=float), self.doencas, [])

    def avaliar(self, candidatos, por_entrada):
        """{entrada: {nota: medidas}} de um método. candidatos e por_entrada: como em sugerir_para."""
        desempate = np.array([self.popularidade[c] for c in candidatos], dtype=float)
        desempate = desempate / max(desempate.max(), 1)
        resultado = {variante: {} for variante in ENTRADAS}
        for variante, por_nota in resultado.items():
            for n in self.teste:
                na_nota = entradas(n["conceitos"], variante)
                ocultas = doencas_ocultas(n["diagnosticos"], na_nota)
                if ocultas:
                    sugeridas, conhecidos = sugerir_para(na_nota, candidatos, desempate, por_entrada)
                    por_nota[n["arquivo"]] = {**medir(sugeridas, ocultas, self.comuns), "sugestoes": sugeridas,
                                              "conceitos": len(na_nota), "conhecidos": conhecidos}
        return resultado

    def avaliar_consulta(self, triplas):
        candidatos, _, _ = indice_das_doencas({x: 0 for o, _, d in triplas for x in (o, d)})
        return self.avaliar(candidatos, vetores_do_grafo(triplas, candidatos, self.textos))

    def avaliar_node2vec(self, triplas, rapido):
        inicio = time.time()
        indice, vetores = treinar_node2vec(triplas, self.k, 1 if rapido else N2V_EPOCAS)
        candidatos, ids_doencas, inicios = indice_das_doencas(indice)
        por_entrada = vetores_node2vec(vetores, indice_das_entradas(indice, self.textos), ids_doencas, inicios)
        return self.avaliar(candidatos, por_entrada), {"segundos": round(time.time() - inicio, 1)}

    def avaliar_kge(self, triplas, g, rotulo, rapido):
        epocas, tentativas = (20, 1) if rapido else (retreino.MAX_EPOCAS, 3)
        modelo, fabrica, info = treinar_kge(triplas, g, rotulo, self.k, epocas, tentativas)
        candidatos, ids_doencas, inicios = indice_das_doencas(fabrica.entity_to_id)
        ids_de = indice_das_entradas(fabrica.entity_to_id, self.textos)
        por_entrada = vetores_kge(modelo, fabrica.relation_to_id, GRAFOS[g]["consultas"], ids_de, ids_doencas, inicios)
        return self.avaliar(candidatos, por_entrada), info


def gravar(arquivo, metodo, g, k, resultado, info=None):
    salvar_json({"metodo": metodo, "grafo": g, "parte": k, "info": info or {}, "resultado": resultado}, arquivo)
    acertos = [v["posicao"] is not None and v["posicao"] <= SUGESTOES for v in resultado["todos os conceitos"].values()]
    print(f"   {metodo:24s} {GRAFOS[g]['nome'] if g else '':12s} parte {k}:"
          f" acerto entre as 10 {statistics.fmean(acertos):.1%} em {len(acertos)} notas"
          + (f" ({info['segundos']} s)" if info and "segundos" in info else ""), flush=True)


def avaliar_sem_grafo(novas, pasta):
    coocorrencia = vetores_de_coocorrencia(novas.doencas, novas.ocorrencias, novas.juntos, novas.textos)
    for metodo, por_entrada in (("popularidade", None), ("coocorrência nas notas", coocorrencia)):
        arquivo = os.path.join(pasta, f"{metodo.split()[0]}_parte{novas.k}.json")
        if not os.path.exists(arquivo):
            gravar(arquivo, metodo, None, novas.k, novas.avaliar(novas.doencas, por_entrada))


def avaliar_com_grafo(novas, triplas, g, modelos, pasta, rapido):
    """A consulta ao grafo g e os modelos pedidos; o que já está salvo não é refeito."""
    for metodo in ("consulta", *(m for m in ("Node2Vec", *MODELOS) if m in modelos)):
        arquivo = os.path.join(pasta, f"{g}_{metodo}_parte{novas.k}.json")
        if os.path.exists(arquivo):
            continue
        if metodo == "consulta":
            gravar(arquivo, "consulta ao grafo", g, novas.k, novas.avaliar_consulta(triplas))
        elif metodo == "Node2Vec":
            gravar(arquivo, metodo, g, novas.k, *novas.avaliar_node2vec(triplas, rapido))
        else:
            gravar(arquivo, metodo, g, novas.k, *novas.avaliar_kge(triplas, g, metodo, rapido))


def avaliar(args):
    pasta = os.path.join(PASTA, "rapido") if args.rapido else PASTA
    notas = ler_notas()
    fora = set(ler_json(os.path.join(RAIZ, "results", "experimento5g_resultados.json"))["fora_das_medidas"])
    por_grafo = {g: triplas_por_nota(notas, g) for g in args.grafos}
    n_medidas = sum(bool(n["diagnosticos"]) and n["arquivo"] not in fora for n in notas.values())
    print(f"{len(notas)} notas; {n_medidas} contam na medida; ligações: "
          + ", ".join(f"{g} {len(set().union(*t.values()))}" for g, t in por_grafo.items()))

    for k in ([1] if args.rapido else range(1, grafo.PARTES + 1)):
        print(f"\n== Parte {k} como notas novas", flush=True)
        novas = NotasNovas(k, notas, fora)
        avaliar_sem_grafo(novas, pasta)
        for g in args.grafos:
            triplas = set().union(*(t for a, t in por_grafo[g].items() if notas[a]["parte"] != k))
            avaliar_com_grafo(novas, triplas, g, args.modelos, pasta, args.rapido)
    if not args.rapido:
        comparar()


# A tabela
def intervalo(valores, sorteios):
    """Intervalo de 95% da média, pelo bootstrap das notas."""
    baixo, alto = np.percentile(np.asarray(valores)[sorteios].mean(1), [2.5, 97.5])
    return float(baixo), float(alto)


def ler_resultados():
    """{entrada: {método: {nota: medidas}}}, com o que já foi salvo."""
    linhas = collections.defaultdict(dict)
    for arquivo in sorted(glob.glob(os.path.join(PASTA, "*_parte*.json"))):
        d = ler_json(arquivo)
        rotulo = d["metodo"] + (f" ({GRAFOS[d['grafo']]['nome']})" if d["grafo"] else "")
        for variante, por_nota in d["resultado"].items():
            linhas[variante].setdefault(rotulo, {}).update(por_nota)
    return linhas


def resumir_metodo(r, referencia, sorteios):
    """As medidas de um método. r e referencia: o que ele e a coocorrência conseguiram nas mesmas notas."""
    acerto = {k: [float(x["posicao"] is not None and x["posicao"] <= k) for x in r] for k in POSICOES}
    resumo = {"acerto": {str(k): statistics.fmean(v) for k, v in acerto.items()},
              "intervalo_10": list(intervalo(acerto[SUGESTOES], sorteios)),
              "doencas_achadas": statistics.fmean(x["cobertura"] for x in r),
              "acerto_fora_das_comuns": statistics.fmean(float(x["fora_dos_comuns"]) for x in r),
              "conceitos_conhecidos": statistics.fmean(x["conhecidos"] / max(x["conceitos"], 1) for x in r)}
    if referencia:
        diferenca = [a - float(x["posicao"] is not None) for a, x in zip(acerto[SUGESTOES], referencia)]
        resumo["diferenca_para_coocorrencia"] = [statistics.fmean(diferenca), *intervalo(diferenca, sorteios)]
    return resumo


def comparar():
    gerador, saida = np.random.default_rng(0), {}
    for variante, metodos in ler_resultados().items():
        notas = sorted(set.intersection(*(set(m) for m in metodos.values())))
        sorteios = gerador.integers(0, len(notas), (REAMOSTRAS, len(notas)))
        print(f"\n== {variante}: {len(notas)} notas novas (acerto: alguma doença anotada entre as sugestões)")
        print(f"   {'':34s} {'1ª':>6s} {'3':>6s} {'5':>6s} {'10':>6s} {'intervalo de 95%':>16s} {'achadas':>8s}"
              f" {'fora das comuns':>16s}")
        nas_notas = {m: [por_nota[a] for a in notas] for m, por_nota in metodos.items()}
        saida[variante] = {"notas": len(notas), "metodos": {}}
        for m in sorted(nas_notas, key=lambda m: -statistics.fmean(x["posicao"] is not None for x in nas_notas[m])):
            r = resumir_metodo(nas_notas[m], nas_notas.get("coocorrência nas notas"), sorteios)
            saida[variante]["metodos"][m] = r
            baixo, alto = r["intervalo_10"]
            print(f"   {m:34s} " + " ".join(f"{v:6.1%}" for v in r["acerto"].values())
                  + f" {f'{baixo:.1%} a {alto:.1%}':>16s} {r['doencas_achadas']:8.1%}"
                  f" {r['acerto_fora_das_comuns']:16.1%}")
    salvar_json(saida, SAIDA_JSON)
    print(f"\nResultados em {relativo(SAIDA_JSON)}")


# O uso numa nota nova
def caminho_final(g, rotulo, nome):
    return os.path.join(PASTA, "modelo_final", f"{g}_{rotulo}_{nome}")


def treinar_final(args):
    """Treina o modelo com todas as notas e guarda o que a parte sugerir precisa."""
    notas = ler_notas()
    triplas = set().union(*triplas_por_nota(notas, args.grafo).values())
    modelo, fabrica, info = treinar_kge(triplas, args.grafo, args.modelo, 0, retreino.MAX_EPOCAS)
    popularidade, _, _ = contagens(notas.values())
    salvar_json({"entidades": fabrica.entity_to_id, "relacoes": fabrica.relation_to_id,
                 "popularidade": popularidade, "info": info}, caminho_final(args.grafo, args.modelo, "mapas.json"))
    torch.save(modelo, caminho_final(args.grafo, args.modelo, "modelo.pt"))
    print(f"Modelo final: {len(triplas)} ligações, MRR de validação {info['mrr_validacao']:.4f}")


def marcar_conceitos(texto):
    """Os trechos que o BioBERTpt marca numa nota nova, como no experimento 5d."""
    import transformers

    transformers.logging.set_verbosity_error()
    tokenizador = transformers.AutoTokenizer.from_pretrained(ner.MODELO_BASE)
    modelo = transformers.AutoModelForTokenClassification.from_pretrained(MODELO_DE_CONCEITOS)
    modelo.eval()
    codigo = tokenizador(texto, add_special_tokens=False, return_offsets_mapping=True)
    spans = ner.prever(modelo, tokenizador, {"ids": codigo["input_ids"], "offsets": codigo["offset_mapping"]})
    return grafo.ajustar_as_palavras(texto, spans)


def ler_texto(arquivo):
    if arquivo.endswith(".xml"):
        return ner.texto_cru(arquivo)
    with open(arquivo, encoding="utf-8") as f:
        return f.read()


def conferir_sugestoes(arquivo, sugeridas, na_nota):
    """Nas anotações da nota: quantas doenças não estavam entre os conceitos usados, quantas delas foram sugeridas e a
    posição da primeira."""
    ocultas = doencas_ocultas(diagnosticos_anotados(arquivo), na_nota)
    sugeridas_da_doenca = [[i for i, s in enumerate(sugeridas, 1) if any(casa(s, f) for f in g)] for g in ocultas]
    achadas = [posicoes[0] for posicoes in sugeridas_da_doenca if posicoes]
    return len(ocultas), len(achadas), min(achadas, default="—")


def sugerir(args):
    """As sugestões para uma nota nova. Grava num arquivo, porque a saída tem conceitos da nota."""
    mapas = ler_json(caminho_final(args.grafo, args.modelo, "mapas.json"))
    modelo = torch.load(caminho_final(args.grafo, args.modelo, "modelo.pt"), weights_only=False)
    texto, inicio = ler_texto(args.arquivo), time.time()
    na_nota = entradas(conceitos_da_nota(texto, marcar_conceitos(texto)), "todos os conceitos")
    candidatos, ids_doencas, inicios = indice_das_doencas(mapas["entidades"])
    ids_de = indice_das_entradas(mapas["entidades"], set(na_nota))
    por_entrada = vetores_kge(modelo, mapas["relacoes"], GRAFOS[args.grafo]["consultas"], ids_de, ids_doencas, inicios)
    conhecidos = [e for e in na_nota if e in por_entrada]
    if not conhecidos:
        sys.exit("O modelo não conhece nenhum conceito desta nota.")
    sugeridas = escolher(np.mean([por_entrada[e] for e in conhecidos], axis=0), candidatos, na_nota)

    nome, segundos = os.path.basename(args.arquivo), time.time() - inicio
    linhas = [f"Nota: {nome}", f"Conceitos usados: {len(conhecidos)} de {len(na_nota)} marcados ({segundos:.1f} s)", "",
              f"Diagnósticos a considerar ({GRAFOS[args.grafo]['nome']}, {args.modelo}):"]
    for i, s in enumerate(sugeridas, 1):
        j = candidatos.index(s)
        pesos = sorted(conhecidos, key=lambda e: -por_entrada[e][j])[:3]
        linhas.append(f"  {i:2d}. {s}  (por causa de: {', '.join(pesos)})")
    resumo = None
    if args.arquivo.endswith(".xml"):
        anotadas, achadas, primeira = conferir_sugestoes(args.arquivo, sugeridas, na_nota)
        linhas += ["", f"Doenças anotadas na nota: {anotadas}; entre as sugestões: {achadas}"]
        resumo = f"Doenças anotadas: {anotadas}; entre as sugestões: {achadas}; primeira na posição {primeira}"

    saida = args.saida or os.path.join(PASTA, f"sugestoes_{os.path.splitext(nome)[0]}.txt")
    os.makedirs(os.path.dirname(saida), exist_ok=True)
    with open(saida, "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    print(f"Sugestões em {relativo(saida)} ({len(conhecidos)} conceitos usados, {segundos:.1f} s)")
    if resumo:
        print(resumo)


def main():
    argumentos = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    argumentos.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                            help="núcleos de CPU usados pelo PyTorch (padrão: metade)")
    partes = argumentos.add_subparsers(dest="parte", required=True)
    a = partes.add_parser("avaliar", help="as notas de cada parte como notas novas")
    a.add_argument("--rapido", action="store_true", help="uma parte só, com 20 épocas: testa o código")
    a.add_argument("--grafos", nargs="+", choices=list(GRAFOS), default=list(GRAFOS))
    a.add_argument("--modelos", nargs="+", choices=[*MODELOS, "Node2Vec"], default=[*MODELOS, "Node2Vec"])
    partes.add_parser("comparar", help="a tabela final, com o que já foi salvo")
    t = partes.add_parser("treinar", help="treina o modelo final com todas as notas")
    s = partes.add_parser("sugerir", help="sugestões para uma nota nova")
    s.add_argument("arquivo", help="a nota, em .txt ou no .xml do SemClinBr")
    s.add_argument("--saida", help="arquivo com as sugestões (padrão: results/experimento7/)")
    for p in (t, s):
        p.add_argument("--grafo", choices=list(GRAFOS), default=MODELO_FINAL[0])
        p.add_argument("--modelo", choices=list(MODELOS), default=MODELO_FINAL[1])
    args = argumentos.parse_args()

    preparar_terminal()
    torch.set_num_threads(args.threads)
    print(f"PyKEEN {pykeen.get_version()} | PyTorch {torch.__version__} | {args.threads} núcleos")
    if args.parte == "comparar":
        comparar()
    else:
        {"avaliar": avaliar, "treinar": treinar_final, "sugerir": sugerir}[args.parte](args)


if __name__ == "__main__":
    main()
