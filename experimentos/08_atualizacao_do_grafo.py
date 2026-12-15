"""
Experimento 8: os modelos de vetores julgam as ligações propostas para um prontuário novo.

Validação cruzada nas 5 partes do experimento 5d: o grafo inicial são as anotações de quatro partes, e as ligações
propostas são as do grafo completo do 5g para as notas da quinta. Cada ligação já está no grafo, é avaliável (dois
conceitos conhecidos, ainda não ligados) ou tem um conceito novo. A nota de uma ligação avaliável é o percentil do
destino entre os conceitos que o modelo ordena para a origem, no melhor dos dois sentidos.

Saídas:
    results/experimento8/
    results/experimento8_resultados.json e results/experimento8_base_llm_resultados.json
    results/experimento8_comparacao_das_bases.json

Uso (ambiente conda):
    python experimentos/08_atualizacao_do_grafo.py avaliar               # continua de onde parou
    python experimentos/08_atualizacao_do_grafo.py avaliar --base llm    # com o grafo do texto como grafo inicial
    python experimentos/08_atualizacao_do_grafo.py avaliar --rapido      # testa o código
    python experimentos/08_atualizacao_do_grafo.py comparar              # as tabelas finais
"""
import argparse
import collections
import functools
import glob
import itertools
import os
import statistics
import time

import numpy as np
import pykeen
import torch
from scipy.stats import rankdata

from comum import RAIZ, carregar, ler_json, preparar_terminal, relativo, salvar_json

PASTA = os.path.join(RAIZ, "results", "experimento8")
SAIDA_JSON = os.path.join(RAIZ, "results", "experimento8_resultados.json")
SAIDA_COMPARACAO = os.path.join(RAIZ, "results", "experimento8_comparacao_das_bases.json")
GRAFO_DA_LLM = "5g_completo"
# O grafo inicial: de onde vêm as triplas e a configuração dos modelos, e os tipos de ligação que ele tem
BASES = {
    "anotacoes": {"nome": "grafo das anotações", "grafo": "anotacoes", "associacao": "associated_with",
                  "negacao": "negation_of", "pasta": PASTA, "saida": SAIDA_JSON},
    "llm": {"nome": "grafo da LLM", "grafo": GRAFO_DA_LLM, "associacao": "associado_a", "negacao": "nega",
            "pasta": os.path.join(PASTA, "base_llm"),
            "saida": os.path.join(RAIZ, "results", "experimento8_base_llm_resultados.json")},
}
TECNICAS = ("TransE", "ComplEx", "RotatE", "Node2Vec")
REGRAS = ("vizinhos em comum", "popularidade")
CORTES = (0.25, 0.5, 0.75)
SUGESTOES_POR_NOTA = 5
REAMOSTRAS = 2000

# Notas, triplas e treino: os do experimento 7; comparação de textos e gabarito: os dos experimentos 5
sugestao = carregar("07_sugestao_de_diagnosticos.py")
retreino, g5, casa, texto_da = sugestao.retreino, sugestao.g5, sugestao.casa, sugestao.texto_da
piloto, grafo, ligacoes = g5.piloto, g5.grafo, g5.ligacoes


# A chegada dos prontuários
def pares_anotados(caminho):
    """Os pares de conceitos ligados nas anotações da nota, sem direção e sem repetir."""
    pares, vistos = [], set()
    for a, _, b in ligacoes.relacoes_entre_conceitos(caminho):
        x, y = piloto.normalizar(a), piloto.normalizar(b)
        if x and y and x != y and frozenset((x, y)) not in vistos:
            vistos.add(frozenset((x, y)))
            pares.append((x, y))
    return pares


def combina(a, b, gabarito):
    """Os índices dos pares do gabarito que a ligação entre a e b encontra."""
    return [i for i, (x, y) in enumerate(gabarito) if (casa(a, x) and casa(b, y)) or (casa(a, y) and casa(b, x))]


def tipo_no_grafo(relacao, base):
    """O tipo com que a ligação proposta é avaliada: o dela, no grafo da LLM; nas anotações, associação ou negação."""
    if base == "llm":
        return relacao
    return BASES[base]["negacao"] if relacao == "nega" else BASES[base]["associacao"]


class GrafoInicial:
    """O grafo em que os prontuários novos entram, visto pelos textos dos conceitos."""

    def __init__(self, triplas):
        self.triplas = triplas
        self.vizinhos = collections.defaultdict(set)
        for o, _, d in triplas:
            a, b = texto_da(o), texto_da(d)
            self.vizinhos[a].add(b)
            self.vizinhos[b].add(a)

    def grupo(self, a, b):
        """Se a ligação entre a e b já está no grafo, é avaliável ou tem um conceito novo."""
        if a not in self.vizinhos or b not in self.vizinhos:
            return "conceito novo"
        return "ja no grafo" if b in self.vizinhos[a] else "avaliavel"


def classificar_propostas(propostas, gabarito, inicial, base):
    """O grupo de cada ligação proposta e o que ela acerta no gabarito; e, à parte, os textos dela."""
    links, textos = [], []
    for o_chave, relacao, d_chave in sorted(propostas):
        o, d = texto_da(o_chave), texto_da(d_chave)
        achados = combina(o, d, gabarito)
        links.append({"grupo": inicial.grupo(o, d), "certa": bool(achados), "achados": achados})
        textos.append((o, d, tipo_no_grafo(relacao, base)))
    return links, textos


def candidatos_a_complemento(lista, textos, gabarito, inicial, base):
    """Os pares de conceitos da nota que o grafo conhece, mas não liga, e que a LLM não propôs: o que cada um acerta no
    gabarito e, à parte, os textos dele."""
    conceitos = {piloto.normalizar(c["texto"]): c["categoria"] for c in lista
                 if c["categoria"] not in ligacoes.LITERAIS and piloto.normalizar(c["texto"])}
    propostos = [(o, d) for o, d, _ in textos]
    candidatos, pares = [], []
    for a, b in itertools.combinations(sorted(conceitos), 2):
        if inicial.grupo(a, b) == "avaliavel" and not combina(a, b, propostos):
            tipo = "negacao" if "negacao" in (conceitos[a], conceitos[b]) else "associacao"
            candidatos.append({"achados": combina(a, b, gabarito)})
            pares.append((a, b, BASES[base][tipo]))
    return candidatos, pares


def preparar_parte(k, notas, por_nota, propostas, fora, base):
    """O grafo inicial da parte k e, para cada nota nova, as ligações propostas e os pares candidatos a complemento.
    Em "conteudo" ficam os textos, que só servem para calcular as notas e não são gravados."""
    inicial = GrafoInicial(set().union(*(t for a, t in por_nota.items() if notas[a]["parte"] != k)))
    numeros, conteudo = {}, {}
    for arquivo, n in notas.items():
        if n["parte"] != k or arquivo in fora:
            continue
        gabarito = pares_anotados(n["caminho"])
        links, textos = classificar_propostas(propostas[arquivo], gabarito, inicial, base)
        candidatos, pares = candidatos_a_complemento(n["lista"], textos, gabarito, inicial, base)
        numeros[arquivo] = {"gabarito": len(gabarito), "links": links, "candidatos": candidatos}
        conteudo[arquivo] = {"links": textos, "candidatos": pares}
    return inicial, numeros, conteudo


# As notas de cada técnica
def percentil(pontos):
    """A posição de cada conceito na ordem do modelo, de 0 (o último) a 1 (o primeiro)."""
    return rankdata(pontos, method="average").astype(np.float32) / len(pontos)


def por_texto(entidade_para_id):
    ids = collections.defaultdict(list)
    for e, i in entidade_para_id.items():
        ids[texto_da(e)].append(i)
    return ids


def nota_de_par(ids_de, percentis):
    """A nota de um par de conceitos: o melhor percentil, nos dois sentidos, entre as entidades de cada texto."""
    def nota(a, b, relacao):
        return float(max(max(percentis(x, relacao)[y], percentis(y, relacao)[x]) for x in ids_de[a] for y in ids_de[b]))
    return nota


def nota_kge(modelo, entidades, relacoes):
    """entidades e relacoes: {nome: índice no modelo}."""
    modelo.eval()

    @functools.lru_cache(maxsize=None)
    def percentis(e, relacao):
        with torch.no_grad():
            return percentil(modelo.score_t(torch.tensor([[e, relacoes[relacao]]]))[0].numpy())
    return nota_de_par(por_texto(entidades), percentis)


def nota_node2vec(indice, vetores):
    @functools.lru_cache(maxsize=None)
    def percentis(e, _):
        return percentil(vetores @ vetores[e])
    return nota_de_par(por_texto(indice), percentis)


def notas_das_regras(vizinhos):
    return {"vizinhos em comum": lambda a, b, _: float(len(vizinhos[a] & vizinhos[b])),
            "popularidade": lambda a, b, _: float(len(vizinhos[a]) * len(vizinhos[b]))}


def dar_notas(nota, conteudo, numeros):
    """As notas das ligações avaliáveis e dos candidatos a complemento de cada nota."""
    saida = {}
    for arquivo, textos in conteudo.items():
        links = [nota(*t) if numeros[arquivo]["links"][i]["grupo"] == "avaliavel" else None
                 for i, t in enumerate(textos["links"])]
        saida[arquivo] = {"links": links, "candidatos": [nota(*t) for t in textos["candidatos"]]}
    return saida


def caminho(pasta, nome, k):
    return os.path.join(pasta, f"{nome.replace(' ', '_')}_parte{k}.json")


def treinar_tecnica(tecnica, triplas, k, origem, modelos, rapido):
    """Treina no grafo inicial da parte k e guarda o modelo na pasta `modelos`. Devolve a função que dá a nota de um par
    de conceitos e as informações do treino. origem: o grafo cuja configuração é usada."""
    destino = os.path.join(modelos, f"{tecnica}_parte{k}")
    if tecnica == "Node2Vec":
        indice, vetores = sugestao.treinar_node2vec(triplas, k, 1 if rapido else sugestao.N2V_EPOCAS)
        np.savez_compressed(f"{destino}.npz", ids=np.array(list(indice)), vetores=vetores)
        return nota_node2vec(indice, vetores), {}
    epocas, tentativas = (20, 1) if rapido else (retreino.MAX_EPOCAS, 3)
    modelo, fabrica, info = sugestao.treinar_kge(triplas, origem, tecnica, k, epocas, tentativas)
    torch.save(modelo, f"{destino}.pt")
    salvar_json({"entidades": fabrica.entity_to_id, "relacoes": fabrica.relation_to_id}, f"{destino}_mapas.json")
    return nota_kge(modelo, fabrica.entity_to_id, fabrica.relation_to_id), info


def avaliar(args):
    base = BASES[args.base]
    pasta = os.path.join(base["pasta"], "rapido") if args.rapido else base["pasta"]
    modelos = os.path.join(pasta, "modelos")
    os.makedirs(modelos, exist_ok=True)
    notas = sugestao.ler_notas()
    fora = set(ler_json(os.path.join(RAIZ, "results", "experimento5g_resultados.json"))["fora_das_medidas"])
    propostas = sugestao.triplas_do_texto(notas, GRAFO_DA_LLM)
    por_nota = propostas if args.base == "llm" else sugestao.triplas_das_anotacoes(notas)
    print(f"Grafo inicial: {base['nome']}")

    for k in ([1] if args.rapido else range(1, grafo.PARTES + 1)):
        print(f"\n== Parte {k} como prontuários novos", flush=True)
        inicial, numeros, conteudo = preparar_parte(k, notas, por_nota, propostas, fora, args.base)
        grupos = collections.Counter(l["grupo"] for n in numeros.values() for l in n["links"])
        print(f"   {len(inicial.triplas)} ligações no grafo inicial; {len(numeros)} notas novas;"
              f" propostas: {dict(grupos)};"
              f" candidatos a complemento: {sum(len(n['candidatos']) for n in numeros.values())}")
        salvar_json({"parte": k, "notas": numeros}, caminho(pasta, "base", k))
        for regra, nota in notas_das_regras(inicial.vizinhos).items():
            salvar_json({"tecnica": regra, "parte": k, "notas": dar_notas(nota, conteudo, numeros)},
                        caminho(pasta, regra, k))
        for tecnica in TECNICAS:
            arquivo, inicio = caminho(pasta, tecnica, k), time.time()
            if os.path.exists(arquivo):
                continue
            nota, info = treinar_tecnica(tecnica, inicial.triplas, k, base["grafo"], modelos, args.rapido)
            salvar_json({"tecnica": tecnica, "parte": k, "info": info, "notas": dar_notas(nota, conteudo, numeros)},
                        arquivo)
            print(f"   {tecnica:10s} {time.time() - inicio:7.1f} s", flush=True)
    comparar(pasta, os.path.join(pasta, "resultados.json") if args.rapido else base["saida"])


# A tabela
def auc(certas, notas):
    postos = rankdata(notas)
    n1 = certas.sum()
    return (postos[certas].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(certas) - n1))


def manter(notas, fracao, gerador):
    """Os índices das ligações mantidas: a fração de maior nota, com os empates sorteados."""
    ordem = np.lexsort((gerador.random(len(notas)), -notas))
    return ordem[:round(fracao * len(notas))]


def carregar_resultados(pasta):
    """{nota: ligações e candidatos} e {técnica: {nota: notas deles}}, com o que já foi salvo."""
    base, por_tecnica = {}, collections.defaultdict(dict)
    for arquivo in sorted(glob.glob(os.path.join(pasta, "*_parte*.json"))):
        d = ler_json(arquivo)
        (por_tecnica[d["tecnica"]] if "tecnica" in d else base).update(d["notas"])
    return base, por_tecnica


def reamostrar(posicao, notas, gerador):
    """Os índices das ligações em cada sorteio das notas, com reposição. posicao: (nota, índice na nota) de cada uma."""
    da_nota = {a: [] for a in notas}
    for i, (a, _) in enumerate(posicao):
        da_nota[a].append(i)
    indices = [np.array(da_nota[a], dtype=int) for a in notas]
    return [np.concatenate([indices[i] for i in sorteio])
            for sorteio in gerador.integers(0, len(notas), (REAMOSTRAS, len(notas)))]


class Propostas:
    """As ligações propostas para os prontuários novos. posicao: (nota, índice na nota) de cada ligação avaliável."""

    def __init__(self, base):
        self.base, self.notas = base, sorted(base)
        self.posicao = [(a, j) for a in self.notas for j, l in enumerate(base[a]["links"]) if l["grupo"] == "avaliavel"]
        self.certas = np.array([base[a]["links"][j]["certa"] for a, j in self.posicao])

    def grupos(self):
        """{grupo: fração das ligações e quantas delas batem com as anotações}."""
        certas = collections.defaultdict(list)
        for a in self.notas:
            for l in self.base[a]["links"]:
                certas[l["grupo"]].append(l["certa"])
        total = sum(map(len, certas.values()))
        return {g: {"fracao": len(c) / total, "batem": sum(c) / len(c)} for g, c in certas.items()}

    def fluxo(self, mantidas):
        """Confirmadas e encontradas no fluxo inteiro, com as ligações avaliáveis mantidas: um conjunto de posições."""
        confirmadas = aceitas = encontradas = gabarito = 0
        for a in self.notas:
            achados = set()
            for j, l in enumerate(self.base[a]["links"]):
                if l["grupo"] != "avaliavel" or (a, j) in mantidas:
                    aceitas += 1
                    confirmadas += l["certa"]
                    achados.update(l["achados"])
            encontradas += len(achados)
            gabarito += self.base[a]["gabarito"]
        return confirmadas / aceitas, encontradas / gabarito

    def complemento_ao_acaso(self):
        """Quantos dos pares candidatos batem com as anotações."""
        certos = [bool(c["achados"]) for a in self.notas for c in self.base[a]["candidatos"]]
        return statistics.fmean(certos) if certos else None


def medir_filtro(propostas, resultado, amostras, gerador):
    """O AUC das notas de uma técnica nas ligações avaliáveis e o efeito de manter só as de maior nota."""
    certas = propostas.certas
    notas = np.array([resultado[a]["links"][j] for a, j in propostas.posicao], dtype=float)
    baixo, alto = np.percentile([auc(certas[i], notas[i]) for i in amostras], [2.5, 97.5])
    cortes = {}
    for c in CORTES:
        mantidas = manter(notas, c, gerador)
        confirmadas, encontradas = propostas.fluxo({propostas.posicao[i] for i in mantidas})
        cortes[str(c)] = {"batem": float(certas[mantidas].mean()),
                          "certas_mantidas": float(certas[mantidas].sum() / certas.sum()),
                          "fluxo_confirmadas": confirmadas, "fluxo_encontradas": encontradas}
    return {"auc": float(auc(certas, notas)), "intervalo_auc": [float(baixo), float(alto)], "cortes": cortes}


def medir_complemento(propostas, resultado, gerador):
    """As ligações que a técnica sugere entre os pares candidatos, as de maior nota de cada prontuário."""
    soma = collections.Counter()
    for a in propostas.notas:
        links, candidatos = propostas.base[a]["links"], propostas.base[a]["candidatos"]
        faltam = set(range(propostas.base[a]["gabarito"])).difference(*(l["achados"] for l in links))
        soma["faltavam"] += len(faltam)
        if not candidatos:
            continue
        notas = np.array(resultado[a]["candidatos"], dtype=float)
        sugeridos = np.lexsort((gerador.random(len(candidatos)), -notas))[:SUGESTOES_POR_NOTA]
        achados = [candidatos[i]["achados"] for i in sugeridos]
        certos = sum(map(bool, achados))
        soma.update(sugeridas=len(sugeridos), acertos=certos, com_acerto=certos > 0,
                    recuperadas=len(faltam.intersection(itertools.chain(*achados))))
    return {"precisao": soma["acertos"] / soma["sugeridas"],
            "notas_com_acerto": soma["com_acerto"] / len(propostas.notas),
            "faltantes_recuperadas": soma["recuperadas"] / soma["faltavam"]}


def imprimir_filtro(propostas, saida):
    tecnicas, antes = saida["tecnicas"], saida["antes_do_filtro"]
    ordem = sorted(tecnicas, key=lambda t: -tecnicas[t]["auc"])
    print(f"\n== Filtro nas {len(propostas.certas)} ligações avaliáveis ({propostas.certas.mean():.1%} batem com as"
          f" anotações)")
    print(f"   {'':20s}{'AUC':>7s}{'intervalo de 95%':>18s}" + "".join(f"{f'mantendo {c:.0%}':>26s}" for c in CORTES))
    print(f"   {'':45s}" + "".join(f"{'batem | certas mantidas':>26s}" for _ in CORTES))
    for t in ordem:
        r = tecnicas[t]
        intervalo = f"{r['intervalo_auc'][0]:.3f} a {r['intervalo_auc'][1]:.3f}"
        colunas = [f"{c['batem']:.1%} | {c['certas_mantidas']:.1%}" for c in r["cortes"].values()]
        print(f"   {t:20s}{r['auc']:7.3f}{intervalo:>18s}" + "".join(f"{coluna:>26s}" for coluna in colunas))
    print(f"\n== Fluxo inteiro mantendo 50% das avaliáveis (antes: {antes['confirmadas']:.1%} confirmadas,"
          f" {antes['encontradas']:.1%} encontradas)")
    for t in ordem:
        c = tecnicas[t]["cortes"]["0.5"]
        print(f"   {t:20s}{c['fluxo_confirmadas']:8.1%} confirmadas{c['fluxo_encontradas']:8.1%} encontradas")


def imprimir_complemento(propostas, saida):
    candidatos = sum(len(propostas.base[a]["candidatos"]) for a in propostas.notas)
    print(f"\n== Complemento: {SUGESTOES_POR_NOTA} sugestões por nota, entre {candidatos} pares"
          f" (ao acaso: {saida['complemento_ao_acaso']:.1%} batem)")
    por_tecnica = {t: r["complemento"] for t, r in saida["tecnicas"].items()}
    for t, c in sorted(por_tecnica.items(), key=lambda item: -item[1]["precisao"]):
        print(f"   {t:20s}{c['precisao']:7.1%} batem | notas com acerto {c['notas_com_acerto']:6.1%}"
              f" | das ligações que a LLM perdeu, recuperou {c['faltantes_recuperadas']:6.1%}")


def comparar(pasta, destino):
    base, por_tecnica = carregar_resultados(pasta)
    propostas, gerador = Propostas(base), np.random.default_rng(0)
    grupos, total = propostas.grupos(), sum(len(n["links"]) for n in base.values())
    print(f"\n== {len(base)} prontuários novos, {total} ligações propostas")
    for g in ("ja no grafo", "avaliavel", "conceito novo"):
        print(f"   {g:14s} {grupos[g]['fracao']:6.1%} das ligações; {grupos[g]['batem']:6.1%} batem com as anotações")
    confirmadas, encontradas = propostas.fluxo(set(propostas.posicao))
    print(f"   antes do filtro: {confirmadas:.1%} confirmadas, {encontradas:.1%} encontradas")

    amostras, tecnicas = reamostrar(propostas.posicao, propostas.notas, gerador), {}
    for tecnica, resultado in por_tecnica.items():
        if set(resultado) == set(base):
            tecnicas[tecnica] = medir_filtro(propostas, resultado, amostras, gerador)
            tecnicas[tecnica]["complemento"] = medir_complemento(propostas, resultado, gerador)
    saida = {"prontuarios": len(base), "ligacoes": total, "grupos": grupos,
             "antes_do_filtro": {"confirmadas": confirmadas, "encontradas": encontradas}, "tecnicas": tecnicas,
             "complemento_ao_acaso": propostas.complemento_ao_acaso()}
    imprimir_filtro(propostas, saida)
    imprimir_complemento(propostas, saida)
    salvar_json(saida, destino)
    print(f"\nResultados em {relativo(destino)}")


def comparar_notas(certas, de_a, de_l, amostras):
    """O AUC de uma técnica treinada nas anotações e no grafo da LLM, e a diferença entre os dois."""
    auc_a, auc_l = auc(certas, de_a), auc(certas, de_l)
    diferencas = [auc(certas[i], de_a[i]) - auc(certas[i], de_l[i]) for i in amostras]
    return {"auc_anotacoes": float(auc_a), "auc_llm": float(auc_l), "diferenca": float(auc_a - auc_l),
            "intervalo": [float(v) for v in np.percentile(diferencas, [2.5, 97.5])]}


def comparar_bases():
    """As duas bases nas ligações avaliáveis nas duas: a mesma lista de ligações, julgada por modelos treinados em cada
    grafo."""
    (base_a, tecnicas_a), (base_l, tecnicas_l) = (carregar_resultados(BASES[b]["pasta"]) for b in ("anotacoes", "llm"))
    notas = sorted(set(base_a) & set(base_l))
    links = {a: list(zip(base_a[a]["links"], base_l[a]["links"], strict=True)) for a in notas}
    posicao = [(a, j) for a in notas for j, (x, y) in enumerate(links[a]) if x["grupo"] == y["grupo"] == "avaliavel"]
    certas = np.array([base_a[a]["links"][j]["certa"] for a, j in posicao])
    amostras = reamostrar(posicao, notas, np.random.default_rng(0))
    print(f"\n== As duas bases nas mesmas {len(posicao)} ligações ({certas.mean():.1%} batem com as anotações)")
    print(f"   {'':20s}{'AUC anotações':>15s}{'AUC grafo da LLM':>18s}{'diferença':>11s}{'intervalo de 95%':>20s}")
    saida = {"ligacoes": len(posicao), "batem": float(certas.mean()), "tecnicas": {}}
    for t in [*TECNICAS, *REGRAS]:
        de_a, de_l = (np.array([tecnicas[t][a]["links"][j] for a, j in posicao], dtype=float)
                      for tecnicas in (tecnicas_a, tecnicas_l))
        r = saida["tecnicas"][t] = comparar_notas(certas, de_a, de_l, amostras)
        intervalo = "{:+.3f} a {:+.3f}".format(*r["intervalo"])
        print(f"   {t:20s}{r['auc_anotacoes']:15.3f}{r['auc_llm']:18.3f}{r['diferenca']:+11.3f}{intervalo:>20s}")
    print("   (diferença positiva: treinar nas anotações separa melhor)")
    salvar_json(saida, SAIDA_COMPARACAO)
    print(f"\nResultados em {relativo(SAIDA_COMPARACAO)}")


def main():
    argumentos = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    argumentos.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                            help="núcleos de CPU usados pelo PyTorch (padrão: metade)")
    partes = argumentos.add_subparsers(dest="parte", required=True)
    a = partes.add_parser("avaliar", help="os prontuários de cada parte chegando ao grafo inicial")
    a.add_argument("--rapido", action="store_true", help="uma parte só, com 20 épocas: testa o código")
    a.add_argument("--base", choices=list(BASES), default="anotacoes", help="o grafo inicial (padrão: o das anotações)")
    partes.add_parser("comparar", help="as tabelas finais, com o que já foi salvo")
    args = argumentos.parse_args()

    preparar_terminal()
    torch.set_num_threads(args.threads)
    print(f"PyKEEN {pykeen.get_version()} | PyTorch {torch.__version__} | {args.threads} núcleos")
    if args.parte == "avaliar":
        avaliar(args)
    else:
        for b in BASES:
            print(f"\n######## {BASES[b]['nome']}")
            comparar(BASES[b]["pasta"], BASES[b]["saida"])
        comparar_bases()


if __name__ == "__main__":
    main()
