"""
Experimento 5 (piloto): relações extraídas do texto de 20 notas por um modelo de linguagem.

Compara duas formas: livre (o modelo recebe só o texto) e guiada (recebe também os conceitos dos anotadores). O gabarito
são as anotações do SemClinBr. Os textos são comparados sem acentos nem pontuação, de forma exata ou parcial.

Saídas: results/experimento5_piloto.json e results/experimento5_relacoes_para_avaliar.csv

Uso (com o Ollama rodando; só a biblioteca padrão):
    python experimentos/05_piloto_grafo_do_texto.py
    python experimentos/05_piloto_grafo_do_texto.py --notas 2    # teste rápido
"""
import argparse
import collections
import csv
import glob
import json
import os
import random
import re
import statistics
import sys
import time
import unicodedata
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

from comum import RAIZ, relativo, salvar_json

PASTA_XML = os.path.join(RAIZ, "data", "raw")
SAIDA_JSON = os.path.join(RAIZ, "results", "experimento5_piloto.json")
SAIDA_CSV = os.path.join(RAIZ, "results", "experimento5_relacoes_para_avaliar.csv")
MODELOS = ("llama3.2", "qwen2.5:7b")
FORMAS = ("livre", "guiada")
SEMENTE = 0
NOVAS_PARA_AVALIAR = 10  # por modelo e forma
TENTATIVAS = 20  # se o Ollama cair, tenta de novo a cada 30 s, por até 10 minutos

TIPOS = {
    "localizado_em": "achado, sintoma, lesão, dispositivo ou procedimento -> parte do corpo ou região"
                     " (ex.: dor -> MIE)",
    "tem_dose": "medicamento, dieta ou terapia -> dose, via ou frequência (ex.: dipirona -> 1 g 6/6h)",
    "tem_valor": "medida, sinal vital ou exame -> valor numérico (ex.: PA -> 120/80 mmHg)",
    "tem_resultado": "exame ou avaliação -> resultado ou achado (ex.: RX de tórax -> sem alterações)",
    "trata": "medicamento ou procedimento -> doença ou sintoma que trata (ex.: dipirona -> febre)",
    "tem_tempo": "evento, achado ou procedimento -> quando ocorreu ou quanto durou (ex.: cirurgia -> há 2 dias)",
    "nega": "palavra de negação -> o que foi negado (ex.: sem -> febre)",
    "associado_a": "outra relação clínica entre os dois conceitos",
}

MAX_RELACOES = 30  # sem um limite, os modelos podem repetir relações até estourar o tamanho da resposta
ESQUEMA = {
    "type": "object",
    "properties": {"relacoes": {"type": "array", "maxItems": MAX_RELACOES, "items": {
        "type": "object",
        "properties": {"origem": {"type": "string"}, "relacao": {"type": "string", "enum": list(TIPOS)},
                       "destino": {"type": "string"}},
        "required": ["origem", "relacao", "destino"],
    }}},
    "required": ["relacoes"],
}

PROMPT = """Você é um especialista em informática clínica. Leia a nota clínica abaixo, escrita em \
português por profissionais de saúde, e extraia as relações entre os conceitos clínicos que ela contém.

Regras:
- Cada relação liga dois conceitos que aparecem no texto. Copie cada conceito exatamente como está \
escrito na nota.
- Cada conceito deve ser curto, de uma a quatro palavras (por exemplo: "dor", "MIE", "acesso venoso \
periférico"), e não uma frase inteira.
- Não invente conceitos nem relações que a nota não afirma. Os exemplos abaixo só explicam os tipos; \
não os copie.
- Não repita relações. Liste no máximo {maximo} relações, as mais importantes.
{regra_lista}- Use um destes tipos de relação:
{tipos}

Nota clínica:
\"\"\"{texto}\"\"\"

Responda em JSON, no formato {{"relacoes": [{{"origem": "...", "relacao": "...", "destino": "..."}}]}}."""

REGRA_LISTA = """- Use como origem e destino apenas os conceitos desta lista, já marcados por anotadores \
humanos (a categoria entre parênteses é só uma ajuda; não a copie):
{conceitos}
"""


def normalizar(t):
    """Maiúsculas, sem acentos, sem pontuação e sem o que estiver entre parênteses."""
    t = re.sub(r"\([^)]*\)", " ", t or "")
    t = unicodedata.normalize("NFKD", t.upper())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^A-Z0-9]+", " ", t).split())


def casa(a, b, parcial):
    """Os dois textos (já normalizados) são o mesmo conceito: iguais, ou um contém o outro e cobre
    pelo menos metade das palavras dele (uma frase inteira não casa com cada palavra que contém)."""
    if not a or not b:
        return False
    if a == b:
        return True
    curto, longo = sorted((a, b), key=len)
    return parcial and f" {curto} " in f" {longo} " and len(curto.split()) >= len(longo.split()) / 2


def ler_nota(arquivo):
    raiz = ET.parse(arquivo).getroot()
    anotacoes = {a.get("id"): {"texto": a.get("text") or "", "categoria": a.get("tag") or ""}
                 for a in raiz.findall(".//annotation")}
    relacoes = [(anotacoes[r.get("annotation1")]["texto"], r.get("reltype"), anotacoes[r.get("annotation2")]["texto"])
                for r in raiz.findall(".//rel")
                if r.get("annotation1") in anotacoes and r.get("annotation2") in anotacoes]
    return {"arquivo": os.path.basename(arquivo), "texto": raiz.findtext("TEXT") or "",
            "anotacoes": list(anotacoes.values()), "relacoes": relacoes}


def prompt_para(nota, forma):
    regra_lista = ""
    if forma == "guiada":
        vistos, linhas = set(), []
        for a in nota["anotacoes"]:
            if normalizar(a["texto"]) and normalizar(a["texto"]) not in vistos:
                vistos.add(normalizar(a["texto"]))
                linhas.append(f"  - {a['texto']} ({a['categoria']})")
        regra_lista = REGRA_LISTA.format(conceitos="\n".join(linhas))
    tipos = "\n".join(f"  - {nome}: {descricao}" for nome, descricao in TIPOS.items())
    return PROMPT.format(regra_lista=regra_lista, tipos=tipos, texto=nota["texto"], maximo=MAX_RELACOES)


def chamar(url, corpo=None, timeout=1800):
    """Resposta em JSON do Ollama: POST quando há corpo, GET quando não há."""
    dados = None if corpo is None else json.dumps(corpo).encode("utf-8")
    pedido = urllib.request.Request(url, data=dados, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(pedido, timeout=timeout) as resposta:
        return json.loads(resposta.read().decode("utf-8"))


def versao_do_ollama(host):
    """Encerra o programa se o Ollama não responder."""
    try:
        return chamar(f"{host}/api/version", timeout=10).get("version")
    except (OSError, ValueError) as erro:
        sys.exit(f"Não foi possível falar com o Ollama em {host} ({erro}). Ele está rodando?")


def carregar_modelo(modelo, host, **opcoes):
    """Põe o modelo na memória, para a carga não contar no tempo da primeira nota."""
    chamar(f"{host}/api/generate", {"model": modelo, "prompt": "ok", "stream": False, "keep_alive": "30m", **opcoes,
                                    "options": {"num_ctx": 8192, "num_predict": 1}})


def insistir(url, corpo):
    """Como chamar, mas espera e tenta de novo se o Ollama estiver reiniciando."""
    for tentativa in range(TENTATIVAS):
        try:
            return chamar(url, corpo)
        except urllib.error.HTTPError:
            raise  # o servidor respondeu com erro: tentar de novo não adianta
        except (urllib.error.URLError, ConnectionError):
            if tentativa == TENTATIVAS - 1:
                raise
            time.sleep(30)


def perguntar(prompt, modelo, host, esquema, maximo_tokens=2000):
    """Resposta crua do modelo (JSON no formato do esquema) e quantos tokens ele gerou."""
    resposta = insistir(f"{host}/api/generate",
                        {"model": modelo, "prompt": prompt, "stream": False, "format": esquema, "keep_alive": "30m",
                         "options": {"temperature": 0, "seed": SEMENTE, "num_ctx": 8192,
                                     "num_predict": maximo_tokens}})
    return resposta.get("response") or "", resposta.get("eval_count")


def ler_relacoes(crua):
    """As relações da resposta e se ela veio cortada no limite de tamanho (aí valem as que chegaram completas)."""
    try:
        return json.loads(crua).get("relacoes", []), False
    except json.JSONDecodeError:
        padrao = r'\{\s*"origem"\s*:\s*"([^"]*)"\s*,\s*"relacao"\s*:\s*"([^"]*)"\s*,\s*"destino"\s*:\s*"([^"]*)"\s*\}'
        return [dict(zip(("origem", "relacao", "destino"), m)) for m in re.findall(padrao, crua)], True


def chave_da_relacao(r):
    """Duas relações com a mesma chave são a mesma."""
    return normalizar(r["origem"]), r["relacao"], normalizar(r["destino"])


def limpar_relacoes(relacoes):
    """As relações sem repetições e sem as que têm uma das pontas vazia."""
    limpas = {}
    for r in relacoes:
        r = {k: str(r.get(k, "")).strip() for k in ("origem", "relacao", "destino")}
        chave = chave_da_relacao(r)
        if chave[0] and chave[2]:
            limpas.setdefault(chave, r)
    return list(limpas.values())


def extrair(prompt, modelo, host):
    """Relações extraídas, a resposta crua, se ela veio cortada e os tokens."""
    crua, tokens = perguntar(prompt, modelo, host, ESQUEMA)
    relacoes, cortada = ler_relacoes(crua)
    return limpar_relacoes(relacoes), crua, cortada, tokens


def ligam(par, outro, parcial):
    """Os dois pares de conceitos (já normalizados) são os mesmos, em qualquer sentido."""
    (a, b), (c, d) = par, outro
    return (casa(a, c, parcial) and casa(b, d, parcial)) or (casa(a, d, parcial) and casa(b, c, parcial))


def gabarito_das_relacoes(nota):
    """[(conceito, conceito, tipo)] das relações anotadas, sem repetir pares."""
    gabarito = {}
    for a, tipo, b in nota["relacoes"]:
        a, b = normalizar(a), normalizar(b)
        if a and b and a != b:
            gabarito[frozenset((a, b))] = (a, b, tipo)
    return list(gabarito.values())


def contar_acertos(anotados, conceitos, pares, gabarito, parcial):
    """Quantos conceitos anotados, relações anotadas e negações anotadas a extração achou. pares: ((conceito, conceito),
    tipo) de cada relação extraída."""
    negacoes = [(a, b) for a, b, tipo in gabarito if tipo == "negation_of"]
    que_negam = [par for par, tipo in pares if tipo == "nega"]
    return (sum(any(casa(a, c, parcial) for c in conceitos) for a in anotados),
            sum(any(ligam(par, (a, b), parcial) for par, _ in pares) for a, b, _ in gabarito),
            sum(any(ligam(par, anotado, parcial) for par in que_negam) for anotado in negacoes))


def avaliar(nota, extraidas, forma):
    """Compara a extração de uma nota com as anotações dela."""
    texto, gabarito = f" {normalizar(nota['texto'])} ", gabarito_das_relacoes(nota)
    anotados = {normalizar(a["texto"]) for a in nota["anotacoes"]} - {""}
    pares = [((normalizar(r["origem"]), normalizar(r["destino"])), r["relacao"]) for r in extraidas]
    conceitos = {c for par, _ in pares for c in par}
    resultado = {"relacoes_extraidas": len(extraidas), "conceitos_extraidos": len(conceitos),
                 "conceitos_no_texto": sum(f" {c} " in texto for c in conceitos),
                 "relacoes_anotadas": len(gabarito),
                 "negacoes_anotadas": sum(tipo == "negation_of" for _, _, tipo in gabarito),
                 "tipos": dict(collections.Counter(r["relacao"] for r in extraidas))}
    if forma == "guiada":
        resultado["conceitos_da_lista"] = len(conceitos & anotados)
    for modo in ("exata", "parcial"):
        dos_conceitos, das_relacoes, das_negacoes = contar_acertos(anotados, conceitos, pares, gabarito,
                                                                   modo == "parcial")
        if forma == "livre":
            resultado[f"conceitos_anotados_achados_{modo}"] = dos_conceitos
        resultado[f"relacoes_anotadas_achadas_{modo}"] = das_relacoes
        resultado[f"negacoes_achadas_{modo}"] = das_negacoes
    resultado["novas"] = [r for r, (par, _) in zip(extraidas, pares)
                          if not any(ligam(par, (a, b), True) for a, b, _ in gabarito)]
    resultado["anotados_distintos"] = len(anotados)
    return resultado


def trecho(texto, *termos, margem=90):
    """Trecho da nota em volta do primeiro termo encontrado, para quem for avaliar."""
    for termo in termos:
        i = texto.lower().find(termo.lower())
        if i >= 0:
            inicio, fim = max(0, i - margem), min(len(texto), i + len(termo) + margem)
            return ("…" if inicio else "") + texto[inicio:fim].replace("\n", " ") + ("…" if fim < len(texto) else "")
    return "(nenhum dos dois termos aparece igual no texto)"


def fracao(parte, todo):
    return parte / todo if todo else None


def resumir(execucoes, forma):
    soma = collections.Counter()
    tipos = collections.Counter()
    for e in execucoes:
        for chave, valor in e["avaliacao"].items():
            if isinstance(valor, (int, float)) and not isinstance(valor, bool):
                soma[chave] += valor
        tipos.update(e["avaliacao"]["tipos"])
    resumo = {
        "notas": len(execucoes), "falhas": sum(1 for e in execucoes if e.get("erro")),
        "respostas_cortadas": sum(1 for e in execucoes if e.get("cortada")),
        "relacoes_por_nota": fracao(soma["relacoes_extraidas"], len(execucoes)),
        "conceitos_no_texto": fracao(soma["conceitos_no_texto"], soma["conceitos_extraidos"]),
        "relacoes_novas": fracao(sum(len(e["avaliacao"]["novas"]) for e in execucoes), soma["relacoes_extraidas"]),
        "segundos_por_nota": statistics.fmean(e["segundos"] for e in execucoes) if execucoes else None,
        "tipos": dict(tipos.most_common()),
    }
    for modo in ("exata", "parcial"):
        resumo[f"relacoes_anotadas_achadas_{modo}"] = fracao(soma[f"relacoes_anotadas_achadas_{modo}"],
                                                             soma["relacoes_anotadas"])
        resumo[f"negacoes_achadas_{modo}"] = fracao(soma[f"negacoes_achadas_{modo}"], soma["negacoes_anotadas"])
        if forma == "livre":
            resumo[f"conceitos_anotados_achados_{modo}"] = fracao(soma[f"conceitos_anotados_achados_{modo}"],
                                                                  soma["anotados_distintos"])
    if forma == "guiada":
        resumo["conceitos_da_lista"] = fracao(soma["conceitos_da_lista"], soma["conceitos_extraidos"])
    return resumo


def pct(v):
    return "    -" if v is None else f"{100 * v:5.1f}%"


def conferir_modelos(modelos, host):
    """Encerra o programa se o Ollama não responder ou se faltar algum modelo."""
    try:
        instalados = {m["name"] for m in chamar(f"{host}/api/tags", timeout=10).get("models", [])}
    except (OSError, ValueError) as erro:
        sys.exit(f"Não foi possível falar com o Ollama em {host} ({erro}). Ele está rodando?")
    faltando = [m for m in modelos if m not in instalados and f"{m}:latest" not in instalados]
    if faltando:
        sys.exit(f"Modelos que não estão no Ollama: {faltando}. Rode: ollama pull <modelo>")


def sortear_notas(quantas):
    arquivos = sorted(glob.glob(os.path.join(PASTA_XML, "*.xml")))
    return [ler_nota(a) for a in sorted(random.Random(SEMENTE).sample(arquivos, min(quantas, len(arquivos))))]


def extrair_nota(nota, modelo, forma, host):
    """O registro de uma nota: relações extraídas, resposta crua e avaliação. Uma falha fica no campo "erro"."""
    comeco, registro = time.time(), {"modelo": modelo, "forma": forma, "nota": nota["arquivo"]}
    try:
        extraidas, crua, cortada, tokens = extrair(prompt_para(nota, forma), modelo, host)
    except (OSError, ValueError) as erro:  # sem conexão, erro do servidor ou resposta que não é JSON
        extraidas, crua, cortada, tokens = [], None, None, None
        registro["erro"] = repr(erro)
    registro.update(relacoes=extraidas, resposta=crua, cortada=cortada, tokens=tokens,
                    segundos=round(time.time() - comeco, 1), avaliacao=avaliar(nota, extraidas, forma))
    return registro


def situacao_da_resposta(registro):
    return " FALHOU" if registro.get("erro") else " (resposta cortada)" if registro["cortada"] else ""


def extrair_todas(notas, modelo, forma, host, dados):
    """Uma forma de extração com um modelo, em todas as notas, gravando a cada uma."""
    print(f"\n== {modelo}, extração {forma}")
    execucoes = []
    for numero, nota in enumerate(notas, 1):
        registro = extrair_nota(nota, modelo, forma, host)
        execucoes.append(registro)
        dados["execucoes"].append(registro)
        salvar_json(dados, SAIDA_JSON)
        a = registro["avaliacao"]
        print(f"   [{numero}/{len(notas)}] {nota['arquivo']}: {a['relacoes_extraidas']} relações,"
              f" {a['relacoes_anotadas_achadas_parcial']}/{a['relacoes_anotadas']} anotadas achadas"
              f"{situacao_da_resposta(registro)} ({registro['segundos']} s)")
    dados["resumo"][f"{modelo} | {forma}"] = resumir(execucoes, forma)
    salvar_json(dados, SAIDA_JSON)
    return execucoes


def gravar_amostra(execucoes, notas):
    """Planilha com relações que não estão nas anotações, para avaliar à mão.
    execucoes: {(modelo, forma): registros}."""
    rng = random.Random(SEMENTE)
    texto_da_nota = {n["arquivo"]: n["texto"] for n in notas}
    linhas = []
    for (modelo, forma), registros in execucoes.items():
        novas = [(e["nota"], r) for e in registros for r in e["avaliacao"]["novas"]]
        for nota, r in rng.sample(novas, min(NOVAS_PARA_AVALIAR, len(novas))):
            linhas.append([modelo, forma, nota, r["origem"], r["relacao"], r["destino"],
                           trecho(texto_da_nota[nota], r["origem"], r["destino"]), "", ""])
    rng.shuffle(linhas)  # quem avalia não deve saber de qual modelo veio cada relação
    with open(SAIDA_CSV, "w", encoding="utf-8-sig", newline="") as f:
        escritor = csv.writer(f, delimiter=";")
        escritor.writerow(["modelo", "forma", "nota", "origem", "relacao", "destino", "trecho da nota",
                           "faz sentido? (s/n)", "observação"])
        escritor.writerows(linhas)
    return len(linhas)


def imprimir_tabela(resumos, titulo, largura):
    """As medidas de cada forma de extração, uma por linha."""
    print("\n== Resumo (somando as notas)")
    print(f"   {titulo:{largura}s}{'relações/nota':>14s}{'conceitos no texto':>20s}{'anotadas achadas':>18s}"
          f"{'(exata)':>9s}{'negações':>10s}{'novas':>8s}{'s/nota':>8s}")
    for nome, r in resumos.items():
        print(f"   {nome:{largura}s}{r['relacoes_por_nota']:14.1f}{pct(r['conceitos_no_texto']):>20s}"
              f"{pct(r['relacoes_anotadas_achadas_parcial']):>18s}{pct(r['relacoes_anotadas_achadas_exata']):>9s}"
              f"{pct(r['negacoes_achadas_parcial']):>10s}{pct(r['relacoes_novas']):>8s}{r['segundos_por_nota']:8.0f}")


def main():
    argumentos = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    argumentos.add_argument("--notas", type=int, default=20, help="notas sorteadas para o piloto")
    argumentos.add_argument("--modelos", nargs="+", default=list(MODELOS), help="modelos do Ollama")
    argumentos.add_argument("--host", default="http://127.0.0.1:11434", help="endereço do Ollama")
    args = argumentos.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    conferir_modelos(args.modelos, args.host)

    notas = sortear_notas(args.notas)
    print(f"{len(notas)} notas sorteadas (semente {SEMENTE}): {sum(len(n['texto']) for n in notas)} caracteres,"
          f" {sum(len(n['anotacoes']) for n in notas)} anotações, {sum(len(n['relacoes']) for n in notas)} relações")
    dados = {"protocolo": {"semente": SEMENTE, "modelos": args.modelos, "formas": FORMAS, "tipos": TIPOS,
                           "prompt": PROMPT, "regra_lista": REGRA_LISTA, "esquema": ESQUEMA},
             "notas": [n["arquivo"] for n in notas], "execucoes": [], "resumo": {}}
    execucoes = {(modelo, forma): extrair_todas(notas, modelo, forma, args.host, dados)
                 for modelo in args.modelos for forma in FORMAS}
    na_planilha = gravar_amostra(execucoes, notas)

    imprimir_tabela(dados["resumo"], "modelo | forma", 24)
    for nome, r in dados["resumo"].items():
        extra = (f"conceitos anotados achados {pct(r['conceitos_anotados_achados_parcial']).strip()}"
                 if "conceitos_anotados_achados_parcial" in r else
                 f"conceitos dentro da lista {pct(r['conceitos_da_lista']).strip()}")
        print(f"   {nome}: {extra}; falhas {r['falhas']}; respostas cortadas {r['respostas_cortadas']};"
              f" tipos {r['tipos']}")
    print(f"\nResultados em {relativo(SAIDA_JSON)}")
    print(f"Relações novas para avaliar à mão: {relativo(SAIDA_CSV)} ({na_planilha} linhas)")


if __name__ == "__main__":
    main()
