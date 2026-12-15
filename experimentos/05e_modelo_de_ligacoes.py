"""
Experimento 5e: um modelo treinado com as anotações decide quais conceitos se ligam.

O BioBERTpt classifica cada par de conceitos a até 60 caracteres: sem ligação, associação ou negação. Treina em 200
notas, escolhe a época e o limiar em 30 e é medido em 50, ao lado do qwen2.5:7b e da regra de ligar conceitos vizinhos
no texto.

Saída: results/experimento5e_teste.json

Uso (ambiente conda): python experimentos/05e_modelo_de_ligacoes.py
"""
import argparse
import collections
import copy
import math
import os
import random
import re
import sys
import time
import xml.etree.ElementTree as ET

from comum import RAIZ, carregar, ler_json, relativo

SAIDA_JSON = os.path.join(RAIZ, "results", "experimento5e_teste.json")
SEMENTE = 0
CLASSES = ("nenhuma", "associated_with", "negation_of")
DISTANCIA_MAXIMA = 60  # caracteres entre os dois conceitos de um par candidato
FAIXAS = (2, 5, 10, 20, 40, DISTANCIA_MAXIMA)  # faixas de distância que o modelo vê
FIM_DE_FRASE = r"[.;!?]\s|\n"
EPOCAS = 6
PACIENCIA = 2
LOTE = 4  # janelas por lote
TAXA, TAXA_DA_CABECA = 5e-5, 1e-3
LIMIARES = [k / 20 for k in range(1, 20)]
LITERAIS = {"valor", "tempo"}
TIPOS_DE_LITERAIS = {"tem_dose", "tem_valor", "tem_tempo"}
# O tipo da ligação pelas categorias: (tipo, categorias da origem, categorias do destino), na ordem em que são
# testados. Procedimento com doença ou sintoma fica "associado a": pode ser tratamento (cirurgia) ou resultado
# (biópsia).
TIPOS_PELAS_CATEGORIAS = (
    ("localizado_em", {"sinal_sintoma", "doenca", "procedimento", "exame"}, {"anatomia"}),
    ("trata", {"medicamento"}, {"doenca", "sinal_sintoma"}),
    ("tem_resultado", {"exame"}, {"sinal_sintoma", "doenca"}),
    ("tem_dose", {"medicamento", "procedimento"}, {"valor", "tempo"}),
    ("tem_valor", {"exame", "sinal_sintoma"}, {"valor"}),
    ("tem_tempo", {"doenca", "medicamento", "exame", "sinal_sintoma", "procedimento"}, {"tempo"}),
)

# Partes, listas de conceitos e relações do qwen: as do experimento 5d (e, por ele, do 5c, do 5b e do 5)
grafo = carregar("05d_grafo_do_texto.py")
ner, piloto = grafo.ner, grafo.piloto
INDICE = {c: i for i, c in enumerate(ner.CATEGORIAS)}


def anotacoes_e_relacoes(arquivo, texto):
    """Os conceitos anotados, {(início, fim): categoria}, e as relações anotadas, {(conceito, conceito): classe}, com o
    par na ordem do texto."""
    raiz = ET.parse(arquivo).getroot()
    por_id, conceitos, relacoes = {}, {}, {}
    for a in raiz.iter("annotation"):
        lugar, _ = ner.localizar(a, texto)
        if lugar and lugar[1] > lugar[0]:
            por_id[a.get("id")] = lugar
            conceitos.setdefault(lugar, ner.rotulo(a.get("tag") or ""))
    for r in raiz.iter("rel"):
        a, b = por_id.get(r.get("annotation1")), por_id.get(r.get("annotation2"))
        if a and b and a != b and r.get("reltype") in CLASSES:
            relacoes[tuple(sorted((a, b)))] = CLASSES.index(r.get("reltype"))
    return conceitos, relacoes


def relacoes_entre_conceitos(arquivo):
    """As relações anotadas como piloto.ler_nota as lê, sem as que tocam um valor ou um tempo."""
    raiz = ET.parse(arquivo).getroot()
    anotacoes = {a.get("id"): (a.get("text") or "", ner.rotulo(a.get("tag") or ""))
                 for a in raiz.findall(".//annotation")}
    saida = []
    for r in raiz.findall(".//rel"):
        a, b = anotacoes.get(r.get("annotation1")), anotacoes.get(r.get("annotation2"))
        if a and b and not {a[1], b[1]} & LITERAIS:
            saida.append((a[0], r.get("reltype"), b[0]))
    return saida


def preparar(tokenizador, arquivo, item=None):
    """Texto, tokens, conceitos e relações anotadas de uma nota. Com o item marcado no 5d (notas de teste), também os
    conceitos que o modelo de conceitos marcou e o que as medidas usam."""
    texto = ner.texto_cru(arquivo)
    anotados, relacoes = anotacoes_e_relacoes(arquivo, texto)
    codigo = tokenizador(texto, add_special_tokens=False, return_offsets_mapping=True)
    nota = {"arquivo": os.path.basename(arquivo), "caminho": arquivo, "texto": texto, "ids": codigo["input_ids"],
            "offsets": codigo["offset_mapping"], "anotados": anotados, "relacoes": relacoes}
    if item:
        _, spans, nota["lista"] = grafo.conceitos_da_nota(item)
        nota["marcados"] = {(a, b): c for a, b, c in spans}
        nota["nota"], nota["relacoes_entre_conceitos"] = piloto.ler_nota(arquivo), relacoes_entre_conceitos(arquivo)
    return nota


def faixa(texto, s1, s2):
    """A faixa de distância entre dois conceitos, e se há um fim de frase entre eles."""
    distancia = max(0, max(s1[0], s2[0]) - min(s1[1], s2[1]))
    k = next(k for k, limite in enumerate(FAIXAS) if distancia <= limite)
    return k + len(FAIXAS) * bool(re.search(FIM_DE_FRASE, texto[min(s1[1], s2[1]):max(s1[0], s2[0])]))


def conceitos_na_janela(conceitos, offsets, a, b):
    """Os conceitos que cabem inteiros nos tokens de a a b: ((início, fim), categoria, primeiro e último token)."""
    dentro = []
    for (inicio, fim), categoria in sorted(conceitos.items()):
        if inicio < offsets[a][0] or fim > offsets[b - 1][1]:
            continue
        tokens = [k for k in range(a, b) if offsets[k][0] < fim and offsets[k][1] > inicio]
        if tokens:  # posições no exemplo, depois do token especial do começo
            dentro.append(((inicio, fim), categoria, tokens[0] - a + 1, tokens[-1] - a + 2))
    return dentro


def pares_candidatos(nota, conceitos):
    """Os pares de conceitos a até DISTANCIA_MAXIMA caracteres, com a classe anotada e a entrada do modelo."""
    pares = []
    for x, (s1, c1, a1, b1) in enumerate(conceitos):
        for s2, c2, a2, b2 in conceitos[x + 1:]:
            if s2[0] - s1[1] > DISTANCIA_MAXIMA:
                break  # os conceitos estão em ordem: os seguintes estão ainda mais longe
            pares.append({"par": (s1, s2), "categorias": (c1, c2), "classe": nota["relacoes"].get((s1, s2), 0),
                          "entrada": (a1, b1, a2, b2, INDICE[c1], INDICE[c2], faixa(nota["texto"], s1, s2))})
    return pares


def janelas_da_nota(nota, conceitos, tokenizador):
    """As janelas de tokens da nota (as mesmas do 5c), cada uma com os pares candidatos entre os conceitos que
    cabem inteiros nela. conceitos: {(início, fim): categoria}."""
    saida = []
    for a, b in ner.janelas(len(nota["ids"])):
        pares = pares_candidatos(nota, conceitos_na_janela(conceitos, nota["offsets"], a, b))
        if pares:
            saida.append({"ids": [tokenizador.cls_token_id, *nota["ids"][a:b], tokenizador.sep_token_id],
                          "pares": pares})
    return saida


def criar_modelo():
    import torch
    import transformers

    class Ligacoes(torch.nn.Module):
        """O BioBERTpt lê a janela; cada conceito é a média dos seus tokens, e uma camada pequena diz a classe
        do par a partir dos dois conceitos, das categorias e da distância."""

        def __init__(self):
            super().__init__()
            self.bert = transformers.AutoModel.from_pretrained(ner.MODELO_BASE)
            tamanho = self.bert.config.hidden_size
            self.categoria = torch.nn.Embedding(len(ner.CATEGORIAS), 32)
            self.distancia = torch.nn.Embedding(2 * len(FAIXAS), 16)
            self.cabeca = torch.nn.Sequential(torch.nn.Linear(3 * tamanho + 2 * 32 + 16, 256), torch.nn.ReLU(),
                                              torch.nn.Dropout(0.1), torch.nn.Linear(256, len(CLASSES)))

        def forward(self, ids, mascara, pares):
            estados = self.bert(input_ids=ids, attention_mask=mascara).last_hidden_state
            soma = torch.nn.functional.pad(estados.cumsum(1), (0, 0, 1, 0))  # soma[:, p] = soma dos p primeiros

            def media(janela, inicio, fim):
                return (soma[janela, fim] - soma[janela, inicio]) / (fim - inicio).unsqueeze(-1).to(soma.dtype)

            janela, a1, b1, a2, b2, c1, c2, d = pares.T
            e1, e2 = media(janela, a1, b1), media(janela, a2, b2)
            partes = [e1, e2, e1 * e2, self.categoria(c1), self.categoria(c2), self.distancia(d)]
            return self.cabeca(torch.cat(partes, -1))

    return Ligacoes()


def tensores(janelas, enchimento):
    """ids, máscara, entradas dos pares e classes de um lote de janelas."""
    import torch

    maior = max(len(j["ids"]) for j in janelas)
    ids = torch.full((len(janelas), maior), enchimento)
    mascara = torch.zeros((len(janelas), maior), dtype=torch.long)
    pares, classes = [], []
    for linha, j in enumerate(janelas):
        ids[linha, :len(j["ids"])], mascara[linha, :len(j["ids"])] = torch.tensor(j["ids"]), 1
        pares += [(linha, *p["entrada"]) for p in j["pares"]]
        classes += [p["classe"] for p in j["pares"]]
    return ids, mascara, torch.tensor(pares), torch.tensor(classes)


def pontuar(modelo, tokenizador, nota, conceitos):
    """A chance de cada classe para cada par candidato; num par que cai em duas janelas, vale a janela em que a
    ligação é mais provável."""
    import torch

    melhor, janelas = {}, janelas_da_nota(nota, conceitos, tokenizador)
    with torch.no_grad():
        for i in range(0, len(janelas), 8):
            lote = janelas[i:i + 8]
            chances = torch.softmax(modelo(*tensores(lote, tokenizador.pad_token_id)[:3]), -1).tolist()
            for p, c in zip([p for j in lote for p in j["pares"]], chances):
                if p["par"] not in melhor or c[0] < melhor[p["par"]][0]:
                    melhor[p["par"]] = c
    return melhor


def aceitas(pontos, limiar):
    """{par: classe} dos pares com chance de ligação de pelo menos `limiar`; a classe é a mais provável entre
    as duas de ligação."""
    return {par: 1 + (c[2] > c[1]) for par, c in pontos.items() if 1 - c[0] >= limiar}


def medidas_dos_pares(previstos, gabarito):
    """Precisão, revocação e F1 dos pares ligados com a classe certa; previstos e gabarito: {nota: {par: classe}}."""
    certos = sum(previstos[n].get(par) == classe for n in gabarito for par, classe in gabarito[n].items())
    p = piloto.fracao(certos, sum(len(v) for v in previstos.values())) or 0.0
    r = piloto.fracao(certos, sum(len(v) for v in gabarito.values())) or 0.0
    return {"precisao": p, "revocacao": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def melhor_limiar(pontos, gabarito):
    return max(((limiar, medidas_dos_pares({n: aceitas(pontos[n], limiar) for n in pontos}, gabarito))
                for limiar in LIMIARES), key=lambda x: x[1]["f1"])


def criar_otimizador(modelo):
    """Uma taxa para o BioBERTpt e outra, maior, para as camadas novas."""
    import torch

    cabeca = [p for nome, p in modelo.named_parameters() if not nome.startswith("bert.")]
    return torch.optim.AdamW([{"params": modelo.bert.parameters(), "lr": TAXA},
                              {"params": cabeca, "lr": TAXA_DA_CABECA}], weight_decay=0.01)


def perda_do_lote(modelo, lote, enchimento):
    import torch

    ids, mascara, entrada, classes = tensores(lote, enchimento)
    return torch.nn.functional.cross_entropy(modelo(ids, mascara, entrada), classes)


def treinar(tokenizador, treino, validacao):
    """Treina nas notas de treino e devolve o modelo da época com o maior F1 na validação (com o melhor limiar),
    o limiar e o histórico."""
    import torch

    torch.manual_seed(SEMENTE)
    exemplos = [j for n in treino for j in janelas_da_nota(n, n["anotados"], tokenizador)]
    modelo = criar_modelo()
    otimizador = criar_otimizador(modelo)
    agenda = ner.criar_agenda(otimizador, EPOCAS * math.ceil(len(exemplos) / LOTE))
    pares = [p["classe"] for j in exemplos for p in j["pares"]]
    print(f"{len(exemplos)} janelas de treino com {len(pares)} pares candidatos ({sum(c > 0 for c in pares)} ligados);"
          f" até {EPOCAS} épocas; PyTorch {torch.__version__} com {torch.get_num_threads()} threads")

    gabarito = {n["arquivo"]: n["relacoes"] for n in validacao}
    historico, melhor, sem_melhorar = [], None, 0
    for epoca in range(1, EPOCAS + 1):
        comeco, ordem = time.time(), list(exemplos)
        random.Random(SEMENTE + epoca).shuffle(ordem)
        perda = ner.treinar_epoca(modelo, otimizador, agenda,
                                  (perda_do_lote(modelo, ordem[i:i + LOTE], tokenizador.pad_token_id)
                                   for i in range(0, len(ordem), LOTE)))
        modelo.eval()
        pontos = {n["arquivo"]: pontuar(modelo, tokenizador, n, n["anotados"]) for n in validacao}
        limiar, m = melhor_limiar(pontos, gabarito)
        historico.append({"epoca": epoca, "perda_media": perda, "limiar": limiar, "validacao": m,
                          "minutos": round((time.time() - comeco) / 60, 1)})
        print(f"   época {epoca}: perda {perda:.3f}; validação F1 {100 * m['f1']:.1f}%"
              f" (precisão {100 * m['precisao']:.1f}%, revocação {100 * m['revocacao']:.1f}%, limiar {limiar});"
              f" {historico[-1]['minutos']} min")
        if melhor is None or m["f1"] > melhor[0]:
            melhor, sem_melhorar = (m["f1"], limiar, copy.deepcopy(modelo.state_dict())), 0
        else:
            sem_melhorar += 1
            if sem_melhorar == PACIENCIA:
                break
    modelo.load_state_dict(melhor[2])
    modelo.eval()
    return modelo, melhor[1], historico


def tipo_da_ligacao(c1, c2, classe):
    """O tipo da ligação pelas categorias dos dois conceitos, e se a ordem deles deve ser trocada."""
    if classe == 2:
        return "nega", c2 == "negacao" and c1 != "negacao"
    for tipo, origens, destinos in TIPOS_PELAS_CATEGORIAS:
        if c1 in origens and c2 in destinos:
            return tipo, False
        if c2 in origens and c1 in destinos:
            return tipo, True
    return "associado_a", False


def como_relacoes(nota, ligados):
    """As relações de uma nota no formato do qwen ({origem, relacao, destino}, mais as categorias), sem repetir.
    ligados: {(conceito, conceito): (categoria, categoria, classe)}."""
    saida = {}
    for (s1, s2), (c1, c2, classe) in sorted(ligados.items()):
        tipo, trocar = tipo_da_ligacao(c1, c2, classe)
        t1, t2 = (" ".join(nota["texto"][a:b].split()) for a, b in (s1, s2))
        if trocar:
            t1, t2, c1, c2 = t2, t1, c2, c1
        relacao = {"origem": t1, "relacao": tipo, "destino": t2, "categorias": [c1, c2]}
        chave = piloto.chave_da_relacao(relacao)
        if chave[0] and chave[2]:
            saida.setdefault(chave, relacao)
    return list(saida.values())


def do_modelo(nota, conceitos, pontos, limiar):
    return como_relacoes(nota, {par: (conceitos[par[0]], conceitos[par[1]], classe)
                                for par, classe in aceitas(pontos, limiar).items()})


def dos_vizinhos(nota):
    """Cada conceito marcado ligado ao seguinte no texto, se estiverem a até DISTANCIA_MAXIMA caracteres e sem um
    fim de frase entre eles; a ligação é uma negação se um dos dois for negação."""
    marcados, ligados = sorted(nota["marcados"].items()), {}
    for (s1, c1), (s2, c2) in zip(marcados, marcados[1:]):
        if 0 <= s2[0] - s1[1] <= DISTANCIA_MAXIMA and not re.search(FIM_DE_FRASE, nota["texto"][s1[1]:s2[0]]):
            ligados[(s1, s2)] = (c1, c2, 2 if "negacao" in (c1, c2) else 1)
    return como_relacoes(nota, ligados)


def chance_de_ligacao(pontos, mencoes_1, mencoes_2):
    """A maior chance de ligação que o modelo treinado dá entre as menções de dois conceitos."""
    pares = [tuple(sorted((m1, m2))) for m1 in mencoes_1 for m2 in mencoes_2]
    return max((1 - pontos[par][0] for par in pares if par in pontos), default=0.0)


def do_qwen(nota, registro, pontos=None, limiar=None):
    """As relações do qwen no 5d, com as categorias das pontas (ponta do 5d). Com os pontos do modelo treinado, só as
    que ele também aceita."""
    conceitos = {piloto.normalizar(c["texto"]): c["categoria"] for c in nota["lista"]}
    mencoes = collections.defaultdict(list)
    for a, b in nota["marcados"]:
        mencoes[piloto.normalizar(" ".join(nota["texto"][a:b].split()))].append((a, b))
    saida = []
    for r in registro["relacoes"]:
        (t1, c1), (t2, c2) = (grafo.ponta(r[k], conceitos).rsplit("|", 1) for k in ("origem", "destino"))
        if pontos is None or chance_de_ligacao(pontos, mencoes[t1], mencoes[t2]) >= limiar:
            saida.append({**r, "categorias": [c1, c2]})
    return saida


def medir(notas, relacoes_por_nota):
    """As medidas do 5d (piloto.resumir) com todas as ligações e só com as ligações entre conceitos (sem as que
    tocam valores ou tempos, nas extraídas e nas anotadas), e quantos "trata" por nota."""
    resultado = {}
    for nome in ("todas", "entre conceitos"):
        execucoes = []
        for n in notas:
            nota, relacoes = n["nota"], relacoes_por_nota[n["arquivo"]]
            if nome == "entre conceitos":
                nota = {**nota, "relacoes": n["relacoes_entre_conceitos"]}
                relacoes = [r for r in relacoes
                            if r["relacao"] not in TIPOS_DE_LITERAIS and not set(r["categorias"]) & LITERAIS]
            execucoes.append({"avaliacao": piloto.avaliar(nota, relacoes, "livre"), "segundos": 0})
        resultado[nome] = piloto.resumir(execucoes, "livre")
    resultado["trata_por_nota"] = piloto.fracao(
        sum(r["relacao"] == "trata" for n in notas for r in relacoes_por_nota[n["arquivo"]]), len(notas))
    return resultado


def sortear_notas(args, tokenizador):
    """As notas de treino e de validação, das partes 2 a 5, e as de teste, da parte 1, todas fora do piloto."""
    do_piloto = {os.path.basename(a) for a in ner.divisao()[2]}
    partes = [[a for a in p if os.path.basename(a) not in do_piloto] for p in grafo.partes()]
    resto = random.Random(SEMENTE).sample(sorted(a for p in partes[1:] for a in p), args.treino + args.validacao)
    arquivos_teste = sorted(random.Random(SEMENTE).sample(partes[0], args.teste))
    itens = {n["arquivo"]: n for n in ler_json(grafo.arquivo_conceitos(1))["notas"]}
    return ([preparar(tokenizador, a) for a in sorted(resto[:args.treino])],
            [preparar(tokenizador, a) for a in sorted(resto[args.treino:])],
            [preparar(tokenizador, a, itens[os.path.basename(a)]) for a in arquivos_teste])


def ligar_de_cada_forma(teste, pontos, pontos_anotados, limiar):
    """{forma: {nota: relações}}, do modelo treinado e das formas com que ele é comparado."""
    registros = grafo.registros_de_relacoes()
    formas = {
        "qwen (5d)": lambda n, a: do_qwen(n, registros[a]),
        "vizinhos": lambda n, a: dos_vizinhos(n),
        "modelo treinado": lambda n, a: do_modelo(n, n["marcados"], pontos[a], limiar),
        "qwen conferido": lambda n, a: do_qwen(n, registros[a], pontos[a], limiar),
        "modelo, conceitos anotados": lambda n, a: do_modelo(n, n["anotados"], pontos_anotados[a], limiar)}
    return {nome: {n["arquivo"]: ligar(n, n["arquivo"]) for n in teste} for nome, ligar in formas.items()}


CABECALHO_DAS_MEDIDAS = (f"{'ligações/nota':>14s}{'anotadas achadas':>18s}{'(exata)':>9s}{'batem c/ anotações':>20s}"
                         f"{'negações':>10s}{'trata/nota':>12s}")


def colunas_das_medidas(m, recorte):
    """As medidas de uma forma, nas colunas do cabeçalho. recorte: todas as ligações ou só as entre conceitos."""
    pct, r = piloto.pct, m[recorte]
    batem = None if r["relacoes_novas"] is None else 1 - r["relacoes_novas"]
    return (f"{r['relacoes_por_nota']:14.1f}{pct(r['relacoes_anotadas_achadas_parcial']):>18s}"
            f"{pct(r['relacoes_anotadas_achadas_exata']):>9s}{pct(batem):>20s}{pct(r['negacoes_achadas_parcial']):>10s}"
            f"{m['trata_por_nota']:12.1f}")


def imprimir_medidas(medidas, n_notas):
    for recorte, titulo in (("todas", "todas as ligações"),
                            ("entre conceitos", "só entre conceitos (sem valor, dose e tempo)")):
        print(f"\n== {n_notas} notas de teste, {titulo}")
        print(f"   {'forma':28s}{CABECALHO_DAS_MEDIDAS}")
        for forma, m in medidas.items():
            print(f"   {forma:28s}{colunas_das_medidas(m, recorte)}")


def main():
    argumentos = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    argumentos.add_argument("--treino", type=int, default=200, help="notas de treino (das partes 2 a 5)")
    argumentos.add_argument("--validacao", type=int, default=30, help="notas para escolher a época e o limiar")
    argumentos.add_argument("--teste", type=int, default=50, help="notas de teste (da parte 1)")
    args = argumentos.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    import transformers

    transformers.logging.set_verbosity_error()
    tokenizador, comeco = transformers.AutoTokenizer.from_pretrained(ner.MODELO_BASE), time.time()
    treino, validacao, teste = sortear_notas(args, tokenizador)
    print(f"{len(treino)} notas de treino, {len(validacao)} de validação, {len(teste)} de teste;"
          f" preparadas em {time.time() - comeco:.0f} s")

    modelo, limiar, historico = treinar(tokenizador, treino, validacao)
    pontos = {n["arquivo"]: pontuar(modelo, tokenizador, n, n["marcados"]) for n in teste}
    pontos_anotados = {n["arquivo"]: pontuar(modelo, tokenizador, n, n["anotados"]) for n in teste}
    formas = ligar_de_cada_forma(teste, pontos, pontos_anotados, limiar)
    medidas = {nome: medir(teste, relacoes) for nome, relacoes in formas.items()}
    dos_pares = medidas_dos_pares({n["arquivo"]: aceitas(pontos_anotados[n["arquivo"]], limiar) for n in teste},
                                  {n["arquivo"]: n["relacoes"] for n in teste})
    grafo.salvar({"protocolo": {"notas_treino": [n["arquivo"] for n in treino],
                                "notas_validacao": [n["arquivo"] for n in validacao],
                                "notas_teste": [n["arquivo"] for n in teste], "distancia_maxima": DISTANCIA_MAXIMA,
                                "limiar": limiar, "minutos": round((time.time() - comeco) / 60, 1)},
                  "historico": historico, "teste_com_conceitos_anotados": dos_pares, "medidas": medidas,
                  "relacoes": {nome: relacoes for nome, relacoes in formas.items() if nome != "qwen (5d)"}}, SAIDA_JSON)

    pct = piloto.pct
    print(f"\n   modelo treinado, conceitos anotados, pares com a classe certa: precisão {pct(dos_pares['precisao'])},"
          f" revocação {pct(dos_pares['revocacao'])}, F1 {pct(dos_pares['f1'])} (limiar {limiar})")
    imprimir_medidas(medidas, len(teste))
    print(f"\nMedidas em {relativo(SAIDA_JSON)} ({(time.time() - comeco) / 60:.0f} min)")


if __name__ == "__main__":
    main()
