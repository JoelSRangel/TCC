"""
Experimento 9: três usos dos vetores, com os modelos do experimento 8.

    categoria    prever o grupo do conceito pelo vetor (regressão logística ou voto dos 10 mais parecidos)
    duplicatas   achar a outra entidade que tem o mesmo texto e uma categoria diferente
    erros        apontar as ligações do grafo do texto que não batem com as anotações, entre as 10% que o treino separou
                 para a validação
Cada uso é comparado com regras sem vetores, e os números são a média das 5 rodadas.

Saída: results/experimento9_resultados.json

Uso (ambiente conda, depois do experimento 8 com as duas bases):
    python experimentos/09_outros_usos_dos_vetores.py tudo                # ou categoria, duplicatas, erros
    python experimentos/09_outros_usos_dos_vetores.py tudo --rodadas 1    # testa o código
"""
import argparse
import collections
import math
import os
import statistics
import time

import numpy as np
import torch
from pykeen.triples import TriplesFactory
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from comum import RAIZ, carregar, ler_json, preparar_terminal, relativo, salvar_json

SAIDA_JSON = os.path.join(RAIZ, "results", "experimento9_resultados.json")
DOBRAS = 5
CLASSIFICADORES = ("regressão", "10 mais parecidos")
PISO = "grupo mais comum"
SEM_GRUPO = ("sem_categoria", "abreviatura")
FAIXAS_DE_GRAU = (("1 vizinho", 1, 1), ("2 ou 3 vizinhos", 2, 3), ("4 ou mais vizinhos", 4, math.inf))
POSICOES = (1, 10)
KGE = ("TransE", "ComplEx", "RotatE")
LOTE = 256

# Grafos, modelos salvos e gabarito: os do experimento 8; preparação dos vetores: a do experimento 3
atualizacao = carregar("08_atualizacao_do_grafo.py")
agrupamento = carregar("03_agrupamento.py")
sugestao, retreino, texto_da = atualizacao.sugestao, atualizacao.retreino, atualizacao.texto_da
BASES, TECNICAS, REAMOSTRAS = atualizacao.BASES, atualizacao.TECNICAS, atualizacao.REAMOSTRAS


# Os grafos e os modelos de cada rodada
def grafo_da_rodada(k, notas, por_nota):
    """As ligações do grafo da rodada k (as das notas das outras 4 partes), as entidades em ordem, o índice de cada uma
    e os vizinhos."""
    triplas = set().union(*(t for a, t in por_nota.items() if notas[a]["parte"] != k))
    return triplas, *sugestao.vizinhanca(triplas)


def modelo_salvo(base, tecnica, k, entidades):
    """Os vetores de uma técnica na rodada k, preparados como no experimento 3 e na ordem de `entidades`; e, para
    TransE, ComplEx e RotatE, o modelo inteiro com os seus mapas."""
    pasta = os.path.join(BASES[base]["pasta"], "modelos")
    if tecnica == "Node2Vec":
        dados = np.load(os.path.join(pasta, f"Node2Vec_parte{k}.npz"))
        ids, vetores, modelo, mapas = [str(e) for e in dados["ids"]], dados["vetores"], None, None
    else:
        mapas = ler_json(os.path.join(pasta, f"{tecnica}_parte{k}_mapas.json"))
        modelo = torch.load(os.path.join(pasta, f"{tecnica}_parte{k}.pt"), weights_only=False)
        modelo.eval()
        ids = sorted(mapas["entidades"], key=mapas["entidades"].get)
        vetores = modelo.entity_representations[0](indices=None).detach().cpu().numpy()
    posicao = {e: i for i, e in enumerate(ids)}
    assert set(posicao) == set(entidades), "o modelo salvo não é o deste grafo: rode de novo o experimento 8"
    return agrupamento.preparar(vetores)[[posicao[e] for e in entidades]].astype(np.float32), modelo, mapas


def resumir(valores):
    return {"media": statistics.fmean(valores), "desvio": statistics.pstdev(valores) if len(valores) > 1 else 0.0}


def resumir_rodadas(rodadas):
    """A média e o desvio, entre as rodadas, de cada medida (dicionários com as mesmas chaves, até 2 níveis)."""
    saida = {}
    for chave, valor in rodadas[0].items():
        if isinstance(valor, dict):
            saida[chave] = resumir_rodadas([r[chave] for r in rodadas])
        else:
            saida[chave] = resumir([r[chave] for r in rodadas])
    return saida


# Categoria
def grupo_da(entidade, base):
    """O grupo do conceito, ou None quando não há um só (várias categorias, ou nenhuma)."""
    categoria = entidade.split("|", 1)[1]
    if base == "anotacoes":
        grupos = sugestao.categorias.grupos(categoria)
        return next(iter(grupos)) if len(grupos) == 1 else None
    return None if categoria in SEM_GRUPO else categoria


def ligacoes_de_cada_entidade(triplas, indice, relacoes):
    """Uma linha por ponta de ligação: a entidade, o tipo com a direção (2 por tipo de ligação) e o vizinho."""
    linhas, tipos, outros = [], [], []
    for o, r, d in triplas:
        linhas += [indice[o], indice[d]]
        tipos += [2 * relacoes[r], 2 * relacoes[r] + 1]
        outros += [indice[d], indice[o]]
    return np.array(linhas), np.array(tipos), np.array(outros)


def medidas_de_categoria(previsto, y, grau):
    saida = {"acertos": float(np.mean(previsto == y)), "f1": float(f1_score(y, previsto, average="macro"))}
    for nome, minimo, maximo in FAIXAS_DE_GRAU:
        faixa = (grau >= minimo) & (grau <= maximo)
        saida[nome] = float(np.mean(previsto[faixa] == y[faixa]))
    return saida


def classificador(nome, padronizar):
    if nome == "regressão":
        regressao = LogisticRegression(max_iter=3000)
        return make_pipeline(StandardScaler(), regressao) if padronizar else regressao
    return KNeighborsClassifier(10, metric="cosine", algorithm="brute", weights="distance")


def categoria_na_rodada(base, k, triplas, entidades, indice, vizinhos):
    grupos = [grupo_da(e, base) for e in entidades]
    nomes = sorted({g for g in grupos if g})
    y_todas = np.array([nomes.index(g) if g else -1 for g in grupos])
    com_grupo = np.flatnonzero(y_todas >= 0)
    y, grau = y_todas[com_grupo], np.array([len(v) for v in vizinhos])[com_grupo]
    dobras = list(StratifiedKFold(DOBRAS, shuffle=True, random_state=k).split(com_grupo, y))

    relacoes = {r: i for i, r in enumerate(sorted({r for _, r, _ in triplas}))}
    linhas, tipos, outros = ligacoes_de_cada_entidade(triplas, indice, relacoes)
    n, uns = len(entidades), np.ones(len(linhas))
    lista = sparse.csr_matrix((uns, (linhas, tipos * n + outros)), shape=(n, 2 * len(relacoes) * n))
    # vizinho de um conceito só não ensina nada
    lista = lista[:, np.flatnonzero(np.asarray(lista.sum(axis=0)).ravel() >= 2)]

    def grupos_dos_vizinhos(escondidos):
        visiveis = y_todas.copy()
        visiveis[escondidos] = -1
        coluna = tipos * (len(nomes) + 1) + np.where(visiveis[outros] >= 0, visiveis[outros], len(nomes))
        return sparse.csr_matrix((uns, (linhas, coluna)), shape=(n, 2 * len(relacoes) * (len(nomes) + 1)))

    def prever(entrada, padronizar):
        """As medidas de cada classificador com esta entrada (uma função que devolve a tabela, dados os escondidos)."""
        saida = {}
        for nome in CLASSIFICADORES:
            previsto = np.empty(len(y), dtype=int)
            for treino, teste in dobras:
                x = entrada(com_grupo[teste])
                modelo = classificador(nome, padronizar)
                modelo.fit(x[com_grupo[treino]], y[treino])
                previsto[teste] = modelo.predict(x[com_grupo[teste]])
            saida[nome] = medidas_de_categoria(previsto, y, grau)
        return saida

    mais_comum = np.empty(len(y), dtype=int)
    for treino, teste in dobras:
        mais_comum[teste] = np.bincount(y[treino]).argmax()
    saida = {PISO: {PISO: medidas_de_categoria(mais_comum, y, grau)},
             "lista dos vizinhos": prever(lambda _: lista, False),
             "grupos dos vizinhos": prever(grupos_dos_vizinhos, False)}
    for tecnica in TECNICAS:
        x = modelo_salvo(base, tecnica, k, entidades)[0]
        saida[tecnica] = prever(lambda _: x, True)
    return saida, {"conceitos": len(y), "grupos": len(nomes)}


# Duplicatas
def achar_gemeas(entidades):
    """{entidade: as outras com o mesmo texto}, pelos índices."""
    por_texto = collections.defaultdict(list)
    for i, e in enumerate(entidades):
        if texto_da(e):
            por_texto[texto_da(e)].append(i)
    return {i: [j for j in grupo if j != i] for grupo in por_texto.values() if len(grupo) > 1 for i in grupo}


def chance_ao_acaso(p, gemeas, outras):
    """A chance de alguma das gêmeas cair entre as p primeiras de uma ordem ao acaso das outras entidades."""
    return 1 - math.prod((outras - gemeas - j) / (outras - j) for j in range(p))


def medidas_de_duplicatas(acertos, com_2):
    """acertos: {p: para cada consulta, se a gêmea está entre as p primeiras, ou a chance disso}."""
    return {**{f"entre as {p}": float(np.mean(a)) for p, a in acertos.items()},
            **{f"entre as {p}, com 2 vizinhos ou mais": float(np.mean(a[com_2])) for p, a in acertos.items()}}


def duplicatas_na_rodada(base, k, entidades, vizinhos):
    gemeas, n = achar_gemeas(entidades), len(entidades)
    consultas = np.array(sorted(gemeas))
    com_2 = np.array([len(vizinhos[i]) >= 2 for i in consultas])
    e_gemea = np.zeros((len(consultas), n), dtype=bool)
    for linha, i in enumerate(consultas):
        e_gemea[linha, gemeas[i]] = True

    def medir(pontos):
        """Com a posição da gêmea mais bem colocada de cada consulta, e a própria entidade fora da lista."""
        pontos[np.arange(len(consultas)), consultas] = -np.inf
        melhor = np.where(e_gemea, pontos, -np.inf).max(axis=1)
        posicao = (pontos > melhor[:, None]).sum(axis=1) + 1
        return medidas_de_duplicatas({p: posicao <= p for p in POSICOES}, com_2)

    saida = {"ao acaso": medidas_de_duplicatas(
        {p: np.array([chance_ao_acaso(p, len(gemeas[i]), n - 1) for i in consultas]) for p in POSICOES}, com_2)}
    linhas = np.array([i for i, v in enumerate(vizinhos) for _ in v])
    colunas = np.array([j for v in vizinhos for j in v])
    adjacencia = sparse.csr_matrix((np.ones(len(linhas), dtype=np.float32), (linhas, colunas)), shape=(n, n))
    em_comum = (adjacencia[consultas] @ adjacencia.T).toarray()
    desempate = np.random.default_rng(k).random(em_comum.shape, dtype=np.float32)
    saida["vizinhos em comum"] = medir(em_comum + 0.5 * desempate)
    for tecnica in TECNICAS:
        x = modelo_salvo(base, tecnica, k, entidades)[0]
        saida[tecnica] = medir(x[consultas] @ x.T)
    return saida, {"consultas": len(consultas), "consultas com 2 vizinhos ou mais": int(com_2.sum()), "entidades": n}


# Erros
def notas_de_uma_ponta(pontuar, ids, ponta, conhecidos, n):
    """Para cada ligação, a posição da ponta entre os n conceitos que o modelo ordena para o resto dela, fora os de
    outras ligações conhecidas; 1 é o primeiro lugar."""
    resto = np.delete(ids, ponta, axis=1)
    pares, de_par = np.unique(resto, axis=0, return_inverse=True)
    de_par = de_par.ravel()
    ligacoes_do_par = np.split(np.argsort(de_par, kind="stable"), np.cumsum(np.bincount(de_par))[:-1])
    saida = np.zeros(len(ids))
    for inicio in range(0, len(pares), LOTE):
        lote = pares[inicio:inicio + LOTE]
        for par, pontos, daqui in zip(lote.tolist(), pontuar(torch.as_tensor(lote)).numpy(), ligacoes_do_par[inicio:]):
            alvos = ids[daqui, ponta]
            sabidos = np.fromiter(conhecidos[tuple(par)], dtype=int)
            na_frente = ((pontos[None, :] > pontos[alvos][:, None]).sum(axis=1)
                         - (pontos[sabidos][None, :] > pontos[alvos][:, None]).sum(axis=1))
            saida[daqui] = 1 - na_frente / (n - len(sabidos) + np.isin(alvos, sabidos))
    return saida


def notas_filtradas(modelo, mapas, triplas, grafo):
    """A nota de cada ligação: a média entre a posição do destino (para a origem e o tipo) e a da origem (para o tipo e
    o destino)."""
    e, r = mapas["entidades"], mapas["relacoes"]
    destinos, origens = collections.defaultdict(set), collections.defaultdict(set)
    for o, t, d in grafo:
        destinos[(e[o], r[t])].add(e[d])
        origens[(r[t], e[d])].add(e[o])
    ids = np.array([(e[o], r[t], e[d]) for o, t, d in triplas])
    with torch.no_grad():
        return (notas_de_uma_ponta(modelo.score_t, ids, 2, destinos, len(e))
                + notas_de_uma_ponta(modelo.score_h, ids, 0, origens, len(e))) / 2


def juntar_itens(lista, por_metodo, propostas, certas, avaliadas):
    """Uma linha para cada ligação da lista em cada nota avaliada: a nota, se bate com as anotações e o que cada método
    diz dela."""
    posicao = {t: i for i, t in enumerate(lista)}
    itens = [(i, certas[a][t], posicao[t]) for i, a in avaliadas for t in sorted(propostas[a]) if t in posicao]
    de_nota, certa, da_tripla = (np.array(coluna) for coluna in zip(*itens))
    return {"de_nota": de_nota, "certa": certa, "ligacoes": len(lista),
            "notas": {m: v[da_tripla] for m, v in por_metodo.items()},
            "nota_maxima": {t: float(np.mean(por_metodo[t] >= 0.9999)) for t in KGE}}


def erros_na_rodada(k, notas, propostas, certas, avaliadas):
    """As notas de cada técnica e de cada regra para as ligações do grafo da LLM na rodada k, em dois conjuntos: as que
    o treino separou e as que ele usou. Cada item é uma ligação numa nota."""
    triplas, entidades, indice, vizinhos = grafo_da_rodada(k, notas, propostas)
    fabrica = TriplesFactory.from_labeled_triples(triples=np.array(sorted(triplas), dtype=str))
    treino, separadas = fabrica.split([0.9, 0.1], random_state=retreino.SEMENTE_DIVISAO)  # a mesma divisão do treino
    modelos = {tecnica: modelo_salvo("llm", tecnica, k, entidades)[1:] for tecnica in KGE}
    for _, mapas in modelos.values():
        assert (mapas["entidades"], mapas["relacoes"]) == (treino.entity_to_id, treino.relation_to_id)

    outras = [(i, a) for i, a in enumerate(avaliadas) if notas[a]["parte"] != k]
    apoio = collections.Counter(t for a, ts in propostas.items() if notas[a]["parte"] != k for t in ts)
    saida = {"ligacoes_no_grafo": len(triplas)}
    for nome, parte in (("separadas", separadas), ("do treino", treino)):
        lista = sorted({tuple(t) for t in parte.triples})
        pontas = [(vizinhos[indice[o]], vizinhos[indice[d]]) for o, _, d in lista]
        por_metodo = {"apoio": np.array([apoio[t] for t in lista], dtype=float),
                      "popularidade": np.array([len(a) * len(b) for a, b in pontas], dtype=float),
                      "vizinhos em comum": np.array([len(a & b) for a, b in pontas], dtype=float),
                      **{t: notas_filtradas(modelo, mapas, lista, triplas) for t, (modelo, mapas) in modelos.items()}}
        saida[nome] = juntar_itens(lista, por_metodo, propostas, certas, outras)
    return saida


def auc_medio(conjuntos, selecoes=None):
    """{método: média, entre as rodadas, do AUC dele} nos itens escolhidos de cada rodada (sem escolha, todos)."""
    selecoes = selecoes or [slice(None)] * len(conjuntos)
    return {m: statistics.fmean(atualizacao.auc(r["certa"][s], r["notas"][m][s]) for r, s in zip(conjuntos, selecoes))
            for m in conjuntos[0]["notas"]}


def reamostrar_auc(conjuntos, n_notas, gerador):
    """{método: o AUC médio em cada sorteio das notas, com reposição}."""
    itens_da_nota = [[np.flatnonzero(r["de_nota"] == i) for i in range(n_notas)] for r in conjuntos]
    amostras = collections.defaultdict(list)
    for sorteio in gerador.integers(0, n_notas, (REAMOSTRAS, n_notas)):
        selecoes = [np.concatenate([itens[i] for i in sorteio]) for itens in itens_da_nota]
        for m, v in auc_medio(conjuntos, selecoes).items():
            amostras[m].append(v)
    return {m: np.array(v) for m, v in amostras.items()}


def batem_nos_quartos(conjuntos, metodo, gerador):
    """Quantas ligações batem com as anotações no quarto de menor e no de maior nota, com os empates sorteados."""
    menor, maior = [], []
    for r in conjuntos:
        ordem = np.lexsort((gerador.random(len(r["certa"])), r["notas"][metodo]))
        quarto = round(len(ordem) / 4)
        menor.append(float(r["certa"][ordem[:quarto]].mean()))
        maior.append(float(r["certa"][ordem[-quarto:]].mean()))
    return statistics.fmean(menor), statistics.fmean(maior)


def intervalo(valores):
    return [float(v) for v in np.percentile(valores, [2.5, 97.5])]


def medir_erros(por_rodada, n_notas):
    separadas, do_treino = [r["separadas"] for r in por_rodada], [r["do treino"] for r in por_rodada]
    gerador, valores = np.random.default_rng(0), auc_medio(separadas)
    amostras = reamostrar_auc(separadas, n_notas, gerador)
    melhor_regra = max((m for m in valores if m not in KGE), key=valores.get)
    saida = {"itens_por_rodada": statistics.fmean(len(r["certa"]) for r in separadas),
             "batem": statistics.fmean(float(r["certa"].mean()) for r in separadas), "melhor_regra": melhor_regra,
             "metodos": {}}
    for m in valores:
        menor, maior = batem_nos_quartos(separadas, m, gerador)
        saida["metodos"][m] = {
            "auc": valores[m], "intervalo_auc": intervalo(amostras[m]),
            "diferenca_para_a_melhor_regra": valores[m] - valores[melhor_regra],
            "intervalo_da_diferenca": intervalo(amostras[m] - amostras[melhor_regra]),
            "batem_no_quarto_de_menor_nota": menor, "batem_no_quarto_de_maior_nota": maior}
    no_treino = auc_medio(do_treino)
    saida["ligacoes_do_treino"] = {
        t: {"auc": no_treino[t], "com_nota_maxima": statistics.fmean(r["nota_maxima"][t] for r in do_treino)}
        for t in KGE}
    return saida


def mostrar_erros(saida):
    print(f"\n== Apontar ligações suspeitas no grafo da LLM, nas ligações que o treino separou:"
          f" {saida['itens_por_rodada']:.0f} por rodada, {saida['batem']:.1%} batem com as anotações")
    print(f"   {'':20s}{'AUC':>7s}{'intervalo de 95%':>18s}{'diferença para a melhor regra':>32s}"
          f"{'batem: 25% de menor nota':>27s}{'25% de maior nota':>19s}")
    for m, x in sorted(saida["metodos"].items(), key=lambda item: -item[1]["auc"]):
        diferenca = "(é ela)" if m == saida["melhor_regra"] else "{:+.3f} ({:+.3f} a {:+.3f})".format(
            x["diferenca_para_a_melhor_regra"], *x["intervalo_da_diferenca"])
        print(f"   {m:20s}{x['auc']:7.3f}{'{:.3f} a {:.3f}'.format(*x['intervalo_auc']):>18s}{diferenca:>32s}"
              f"{x['batem_no_quarto_de_menor_nota']:27.1%}{x['batem_no_quarto_de_maior_nota']:19.1%}")
    print("   Nas ligações com que o modelo treinou, a nota não separa nada, porque ele as decorou:")
    for t, x in saida["ligacoes_do_treino"].items():
        print(f"   {t:20s}{x['auc']:7.3f}   nota máxima em {x['com_nota_maxima']:.0%} das ligações")


def parte_erros(rodadas):
    notas = sugestao.ler_notas()
    fora = set(ler_json(os.path.join(RAIZ, "results", "experimento5g_resultados.json"))["fora_das_medidas"])
    propostas = sugestao.triplas_do_texto(notas, atualizacao.GRAFO_DA_LLM)
    avaliadas, certas = sorted(a for a in notas if a not in fora), {}
    for a in avaliadas:
        gabarito = atualizacao.pares_anotados(notas[a]["caminho"])
        certas[a] = {t: bool(atualizacao.combina(texto_da(t[0]), texto_da(t[2]), gabarito)) for t in propostas[a]}

    por_rodada = []
    for k in rodadas:
        inicio, r = time.time(), erros_na_rodada(k, notas, propostas, certas, avaliadas)
        por_rodada.append(r)
        print(f"   rodada {k}: {r['ligacoes_no_grafo']} ligações no grafo; separadas: {r['separadas']['ligacoes']}"
              f" ({len(r['separadas']['certa'])} itens); do treino: {r['do treino']['ligacoes']}"
              f" ({time.time() - inicio:.0f} s)", flush=True)
    return medir_erros(por_rodada, len(avaliadas))


# As partes que usam os dois grafos
def nos_dois_grafos(parte, rodadas):
    notas = sugestao.ler_notas()
    saida = {}
    for base in BASES:
        por_nota = (sugestao.triplas_do_texto(notas, atualizacao.GRAFO_DA_LLM) if base == "llm"
                    else sugestao.triplas_das_anotacoes(notas))
        medidas, tamanhos = [], []
        for k in rodadas:
            inicio = time.time()
            triplas, entidades, indice, vizinhos = grafo_da_rodada(k, notas, por_nota)
            if parte == "categoria":
                m, t = categoria_na_rodada(base, k, triplas, entidades, indice, vizinhos)
            else:
                m, t = duplicatas_na_rodada(base, k, entidades, vizinhos)
            medidas.append(m)
            tamanhos.append(t)
            print(f"   {BASES[base]['nome']}, rodada {k}: {t} ({time.time() - inicio:.0f} s)", flush=True)
        saida[base] = {"tamanhos": resumir_rodadas(tamanhos), "metodos": resumir_rodadas(medidas)}
    return saida


def mostrar_categoria(dados):
    faixas = [f[0] for f in FAIXAS_DE_GRAU]
    for base, d in dados.items():
        t = d["tamanhos"]
        print(f"\n== Prever o grupo do conceito, {BASES[base]['nome']}: {t['conceitos']['media']:.0f} conceitos com"
              f" grupo, {t['grupos']['media']:.0f} grupos (média das rodadas)")
        print(f"   {'':22s}" + "".join(f"{f'acertos, {c}':>28s}" for c in CLASSIFICADORES)
              + f"{'no melhor dos dois: desvio':>28s}{'F1 médio':>10s}" + "".join(f"{f:>20s}" for f in faixas))
        melhor = {m: max(por_classificador.values(), key=lambda x: x["acertos"]["media"])
                  for m, por_classificador in d["metodos"].items()}
        for m, x in sorted(melhor.items(), key=lambda item: -item[1]["acertos"]["media"]):
            acertos = [d["metodos"][m].get(c, x)["acertos"]["media"] for c in CLASSIFICADORES]
            print(f"   {m:22s}" + "".join(f"{a:28.1%}" for a in acertos) + f"{x['acertos']['desvio']:28.1%}"
                  f"{x['f1']['media']:10.3f}" + "".join(f"{x[f]['media']:20.1%}" for f in faixas))


def mostrar_duplicatas(dados):
    for base, d in dados.items():
        com_gemea, com_2, total = (d["tamanhos"][k]["media"] for k in (
            "consultas", "consultas com 2 vizinhos ou mais", "entidades"))
        print(f"\n== Achar a gêmea, {BASES[base]['nome']}: {com_gemea:.0f} entidades com gêmea entre {total:.0f};"
              f" {com_2:.0f} delas com 2 vizinhos ou mais")
        colunas = [f"entre as {p}" for p in POSICOES] + [f"entre as {p}, com 2 vizinhos ou mais" for p in POSICOES]
        print(f"   {'':20s}" + "".join(f"{c:>38s}" for c in colunas))
        for m in sorted(d["metodos"], key=lambda m: -d["metodos"][m][colunas[1]]["media"]):
            print(f"   {m:20s}" + "".join(f"{d['metodos'][m][c]['media']:38.1%}" for c in colunas))


def main():
    argumentos = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    argumentos.add_argument("parte", choices=("categoria", "duplicatas", "erros", "tudo"))
    argumentos.add_argument("--rodadas", type=int, default=5, help="quantas das 5 rodadas usar (padrão: todas)")
    argumentos.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                            help="núcleos de CPU usados pelo PyTorch (padrão: metade)")
    args = argumentos.parse_args()
    preparar_terminal()
    torch.set_num_threads(args.threads)

    mostrar = {"categoria": mostrar_categoria, "duplicatas": mostrar_duplicatas, "erros": mostrar_erros}
    saida = SAIDA_JSON if args.rodadas == 5 else SAIDA_JSON.replace(".json", "_teste.json")
    dados, rodadas = ler_json(saida) if os.path.isfile(saida) else {}, range(1, args.rodadas + 1)
    for parte in (mostrar if args.parte == "tudo" else (args.parte,)):
        print(f"\n######## {parte}")
        dados[parte] = parte_erros(rodadas) if parte == "erros" else nos_dois_grafos(parte, rodadas)
        mostrar[parte](dados[parte])
        salvar_json(dados, saida)
    print(f"\nResultados em {relativo(saida)}")


if __name__ == "__main__":
    main()
