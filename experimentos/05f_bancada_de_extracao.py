"""
Experimento 5f: comparação dos modelos de linguagem na extração das relações, em 50 notas.

Formas:
    1a   qwen2.5:7b, sem exemplos no pedido      3b   medgemma:4b
    1b   qwen2.5:7b, com duas notas de exemplo   4    qwen3.5:27b
    2    qwen3.5:9b                              6    qwen3.5:35b-a3b
    3a   gemma4:e4b                              5-X  a forma X com uma segunda leitura de cada relação
As formas 2 a 6 usam o pedido da 1b.

Saídas:
    results/experimento5f/<forma>.jsonl
    results/experimento5f_resultados.json
    results/experimento5f_trata_para_conferir (.csv e .json)

Uso (com o Ollama rodando):
    python experimentos/05f_bancada_de_extracao.py rodar 1b    # continua de onde parou
    python experimentos/05f_bancada_de_extracao.py medir
    python experimentos/05f_bancada_de_extracao.py amostra
"""
import argparse
import collections
import functools
import json
import os
import random
import sys
import time

from comum import RAIZ, carregar, ler_json, ler_jsonl, relativo

PASTA = os.path.join(RAIZ, "results", "experimento5f")
SAIDA_JSON = os.path.join(RAIZ, "results", "experimento5f_resultados.json")
PLANILHA_TRATA = os.path.join(RAIZ, "results", "experimento5f_trata_para_conferir.csv")
AMOSTRA_TRATA = os.path.join(RAIZ, "results", "experimento5f_trata_para_conferir.json")
TRATA_POR_FORMA = 30
EXEMPLOS = ("9596.xml", "9792.xml")
TIPOS = ("trata", "tem_resultado", "localizado_em", "nega", "associado_a")
FORMAS = {
    "1a": ("qwen2.5:7b", False),
    "1b": ("qwen2.5:7b", True),
    "2": ("qwen3.5:9b", True),
    "3a": ("gemma4:e4b", True),
    "3b": ("medgemma:4b", True),
    "4": ("qwen3.5:27b", True),
    "6": ("qwen3.5:35b-a3b", True),
}
RELACOES_POR_CONFERENCIA = 40
# Pares de formas comparados nas mesmas notas (5d: o qwen do 5d; 5e: o modelo treinado do 5e), e as medidas:
# (parte, todo) das contagens
COMPARACOES = (("1b", "5d"), ("1a", "1b"), ("2", "1b"), ("3a", "2"), ("3b", "3a"), ("4", "2"), ("4", "3a"),
               ("5-2", "2"), ("5-3a", "3a"), ("5-4", "4"), ("2", "5e"), ("4", "5e"), ("6", "4"), ("6", "2"),
               ("6", "5e"))
MEDIDAS_COMPARADAS = {"anotadas achadas": ("achadas", "anotadas"), "batem c/ anotações": ("batem", "extraidas"),
                      "negações": ("negacoes_achadas", "negacoes")}
REAMOSTRAS = 2000

# Notas de teste, medidas e formas de referência: as do teste do experimento 5e (e, por ele, do 5d)
ligacoes = carregar("05e_modelo_de_ligacoes.py")
grafo, ner, piloto = ligacoes.grafo, ligacoes.ner, ligacoes.piloto
conferencia = carregar("05d_conferir_relacoes.py")

PROMPT = """Você é um especialista em informática clínica. Leia a nota clínica abaixo, escrita em \
português por profissionais de saúde, e extraia as relações entre os conceitos clínicos que ela contém.

Regras:
- Use como origem e destino apenas os conceitos da lista da nota, copiados como estão na lista (a \
categoria entre parênteses é só uma ajuda; não a copie).
- Não invente relações que a nota não afirma.
- Não repita relações. Liste no máximo {maximo} relações, as mais importantes.
- Use um destes tipos de relação:
{tipos}
{exemplos}
Conceitos da nota:
{conceitos}

Nota clínica:
\"\"\"{texto}\"\"\"

Responda em JSON, no formato {{"relacoes": [{{"origem": "...", "relacao": "...", "destino": "..."}}]}}."""

PROMPT_EXEMPLOS = """
Exemplos de notas com as relações que anotadores humanos marcaram nelas:
{exemplos}"""

PROMPT_EXEMPLO = """
Conceitos da nota:
{conceitos}

Nota clínica:
\"\"\"{texto}\"\"\"

Resposta:
{resposta}
"""

PROMPT_CONFERIR = """Você é um especialista em informática clínica. Abaixo estão uma nota clínica, escrita em \
português por profissionais de saúde, e relações entre conceitos que foram extraídas dela. Para cada relação, \
diga se a nota realmente afirma essa relação, com esse tipo e nessa direção (true), ou não (false).

Tipos de relação:
{tipos}

Nota clínica:
\"\"\"{texto}\"\"\"

Relações:
{relacoes}

Responda em JSON, no formato {{"respostas": [{{"numero": 1, "certa": true}}]}}, com uma resposta para cada \
relação."""

ESQUEMA = {
    "type": "object",
    "properties": {"relacoes": {"type": "array", "maxItems": piloto.MAX_RELACOES, "items": {
        "type": "object",
        "properties": {"origem": {"type": "string"}, "relacao": {"type": "string", "enum": list(TIPOS)},
                       "destino": {"type": "string"}},
        "required": ["origem", "relacao", "destino"],
    }}},
    "required": ["relacoes"],
}
ESQUEMA_CONFERIR = {
    "type": "object",
    "properties": {"respostas": {"type": "array", "items": {
        "type": "object", "properties": {"numero": {"type": "integer"}, "certa": {"type": "boolean"}},
        "required": ["numero", "certa"],
    }}},
    "required": ["respostas"],
}


def arquivo_da_forma(chave):
    return os.path.join(PASTA, f"{chave}.jsonl")


def nome_da_forma(chave):
    if chave.startswith("5-"):
        return f"{nome_da_forma(chave[2:])} + segunda leitura"
    modelo, exemplos = FORMAS[chave]
    return f"{modelo}, 5 tipos" + (" + exemplos" if exemplos else "")


def modelo_da_forma(chave):
    return FORMAS[chave[2:] if chave.startswith("5-") else chave][0]


def nota_marcada(item):
    """Uma nota marcada no 5d (um item de conceitos_parte<k>.json), com o texto, os conceitos marcados (ajustados
    às palavras, como no 5d) e a nota lida do XML."""
    caminho = os.path.join(piloto.PASTA_XML, item["arquivo"])
    texto, spans, lista = grafo.conceitos_da_nota(item)
    return {"arquivo": item["arquivo"], "caminho": caminho, "texto": texto, "spans": spans, "lista": lista,
            "marcados": {(a, b): c for a, b, c in spans}, "nota": piloto.ler_nota(caminho)}


def notas_de_teste():
    """As 50 notas de teste do 5e, marcadas, com as relações anotadas."""
    arquivos = ler_json(ligacoes.SAIDA_JSON)["protocolo"]["notas_teste"]
    itens = {n["arquivo"]: n for n in ler_json(grafo.arquivo_conceitos(1))["notas"]}
    return [{**nota_marcada(itens[a]),
             "relacoes_entre_conceitos": ligacoes.relacoes_entre_conceitos(os.path.join(piloto.PASTA_XML, a))}
            for a in arquivos]


def linhas_da_lista(conceitos):
    return "\n".join(f"  - {c['texto']} ({c['categoria']})" for c in conceitos)


def texto_dos_tipos():
    return "\n".join(f"  - {nome}: {piloto.TIPOS[nome]}" for nome in TIPOS)


@functools.cache
def exemplos():
    """O trecho do pedido com as notas de exemplo e as relações anotadas entre conceitos de cada uma."""
    partes = []
    for arquivo in EXEMPLOS:
        caminho = os.path.join(piloto.PASTA_XML, arquivo)
        texto = ner.texto_cru(caminho)
        anotados, relacoes = ligacoes.anotacoes_e_relacoes(caminho, texto)
        conceitos = ner.lista_de_conceitos(texto, [(a, b, c) for (a, b), c in anotados.items()
                                                   if c not in ligacoes.LITERAIS])
        ligados = {par: (anotados[par[0]], anotados[par[1]], classe) for par, classe in relacoes.items()
                   if not {anotados[par[0]], anotados[par[1]]} & ligacoes.LITERAIS}
        resposta = {"relacoes": [{k: r[k] for k in ("origem", "relacao", "destino")}
                                 for r in ligacoes.como_relacoes({"texto": texto}, ligados)]}
        partes.append(PROMPT_EXEMPLO.format(conceitos=linhas_da_lista(conceitos), texto=" ".join(texto.split()),
                                            resposta=json.dumps(resposta, ensure_ascii=False)))
    return PROMPT_EXEMPLOS.format(exemplos="".join(partes))


def pedidos(n, com_exemplos):
    """Os pedidos para uma nota: a nota inteira se a lista (sem valores e tempos) cabe num pedido; se não, um
    pedido por pedaço de frases inteiras, como no 5d."""
    trecho_exemplos = exemplos() if com_exemplos else ""
    spans = [s for s in n["spans"] if s[2] not in ligacoes.LITERAIS]
    conceitos = [c for c in n["lista"] if c["categoria"] not in ligacoes.LITERAIS]

    def pedido(texto, lista):
        return PROMPT.format(maximo=piloto.MAX_RELACOES, tipos=texto_dos_tipos(), exemplos=trecho_exemplos,
                             conceitos=linhas_da_lista(lista), texto=texto)

    if len(conceitos) <= grafo.CONCEITOS_POR_PEDIDO:
        return [pedido(n["nota"]["texto"], conceitos)]
    mencoes = grafo.mencoes_da_lista(n["texto"], spans, conceitos)
    return [pedido(n["texto"][a:b].replace("\r\n", "\n").strip(),
                   [conceitos[i] for i in sorted({c for p, c in mencoes if a <= p < b})])
            for a, b in grafo.pedacos(n["texto"], mencoes)]


class Modelo:
    """Um modelo do Ollama. Os que pensam antes de responder rodam sem pensar, como os outros."""

    def __init__(self, nome, host):
        self.nome, self.host = nome, host
        self.sem_pensar = "thinking" in piloto.chamar(f"{host}/api/show", {"model": nome}).get("capabilities", [])
        self.opcoes = {"think": False} if self.sem_pensar else {}

    def carregar(self):
        piloto.carregar_modelo(self.nome, self.host, **self.opcoes)

    def perguntar(self, prompt, esquema, maximo_tokens=2000):
        """Resposta crua, tokens gerados e se a resposta chegou ao limite de tamanho."""
        resposta = piloto.insistir(f"{self.host}/api/generate", {
            "model": self.nome, "prompt": prompt, "stream": False, "format": esquema, "keep_alive": "30m",
            "options": {"temperature": 0, "seed": piloto.SEMENTE, "num_ctx": 8192, "num_predict": maximo_tokens},
            **self.opcoes})
        return resposta.get("response") or "", resposta.get("eval_count"), resposta.get("done_reason") == "length"

    def extrair(self, prompt):
        """Como piloto.extrair, só com os 5 tipos da bancada."""
        crua, tokens, no_limite = self.perguntar(prompt, ESQUEMA)
        relacoes, cortada = piloto.ler_relacoes(crua)
        return ([r for r in piloto.limpar_relacoes(relacoes) if r["relacao"] in TIPOS], crua, cortada or no_limite,
                tokens)


def registros(chave):
    """O último registro de cada nota já feita na forma."""
    return {r["nota"]: r for r in ler_jsonl(arquivo_da_forma(chave))}


def ler_conferencia(crua):
    """{número da relação: certa ou não} da resposta da segunda leitura; nada, se ela não é um JSON inteiro."""
    try:
        return {x.get("numero"): x.get("certa") for x in json.loads(crua).get("respostas", [])}
    except json.JSONDecodeError:
        return {}


def conferir_relacoes(n, relacoes, modelo):
    """A segunda leitura: as relações que o modelo confirma, as que ele rejeita e as respostas cruas. Sem resposta, a
    relação fica."""
    ficam, saem, cruas = [], [], []
    for i in range(0, len(relacoes), RELACOES_POR_CONFERENCIA):
        lote = list(enumerate(relacoes[i:i + RELACOES_POR_CONFERENCIA], 1))
        lista = "\n".join(f"{k}. {r['origem']} -> {r['relacao']} -> {r['destino']}" for k, r in lote)
        prompt = PROMPT_CONFERIR.format(tipos=texto_dos_tipos(), texto=n["nota"]["texto"], relacoes=lista)
        crua, _, _ = modelo.perguntar(prompt, ESQUEMA_CONFERIR, maximo_tokens=1500)
        cruas.append(crua)
        certas = ler_conferencia(crua)
        for k, r in lote:
            (saem if certas.get(k) is False else ficam).append(r)
    return ficam, saem, cruas


def ligar_nota(n, modelo, com_exemplos):
    """Os campos do registro de uma nota: pedidos, relações, respostas cruas, se alguma veio cortada e os tokens."""
    so_literais = all(c["categoria"] in ligacoes.LITERAIS for c in n["lista"])
    prompts = [] if so_literais else pedidos(n, com_exemplos)
    return {"pedidos": len(prompts), **grafo.juntar_respostas([modelo.extrair(prompt) for prompt in prompts])}


def fazer_nota(n, chave, base, modelo):
    """O registro de uma nota numa forma. base: os registros da forma que a segunda leitura confere."""
    comeco, registro = time.time(), {"nota": n["arquivo"], "forma": chave, "modelo": modelo.nome}
    try:
        if base is None:
            registro.update(ligar_nota(n, modelo, FORMAS[chave][1]))
        else:
            registro["base"] = chave[2:]
            ficam, saem, cruas = conferir_relacoes(n, base[n["arquivo"]]["relacoes"], modelo)
            registro.update(relacoes=ficam, rejeitadas=saem, respostas=cruas)
    except (OSError, ValueError) as erro:  # sem conexão, erro do servidor ou resposta que não é JSON
        registro.update(relacoes=[], erro=repr(erro))
    registro["segundos"] = round(time.time() - comeco, 1)
    return registro


def sem_erro(registros_da_forma):
    return {a for a, r in registros_da_forma.items() if not r.get("erro")}


def rodar(chave, host):
    versao, modelo, notas = piloto.versao_do_ollama(host), Modelo(modelo_da_forma(chave), host), notas_de_teste()
    base = registros(chave[2:]) if chave.startswith("5-") else None
    if base is not None and len(sem_erro(base)) < len(notas):
        sys.exit(f"A forma {chave[2:]} ainda não terminou: rode antes a forma {chave[2:]}.")
    feitas = sem_erro(registros(chave))
    pendentes = [n for n in notas if n["arquivo"] not in feitas]
    print(f"Ollama {versao}; forma {chave}: {nome_da_forma(chave)}{' (sem pensar)' if modelo.sem_pensar else ''};"
          f" {len(pendentes)} de {len(notas)} notas para fazer")
    if not pendentes:
        return
    modelo.carregar()
    os.makedirs(PASTA, exist_ok=True)
    for numero, n in enumerate(pendentes, 1):
        registro = fazer_nota(n, chave, base, modelo)
        with open(arquivo_da_forma(chave), "a", encoding="utf-8") as f:
            f.write(json.dumps(registro, ensure_ascii=False) + "\n")
        print(f"   [{numero}/{len(pendentes)}] {n['arquivo']}: {len(registro['relacoes'])} relações"
              + (f", {len(registro['rejeitadas'])} rejeitadas" if "rejeitadas" in registro else "")
              + f" ({registro['segundos']} s)" + (f" ERRO: {registro['erro']}" if registro.get("erro") else ""))


def chaves_feitas():
    """As formas que já têm registros, na ordem da bancada."""
    todas = [*FORMAS, *(f"5-{k}" for k in FORMAS)]
    return [k for k in todas if os.path.exists(arquivo_da_forma(k))]


def contagens_entre_conceitos(n, relacoes):
    """As contagens de piloto.avaliar de uma nota, só entre conceitos (o mesmo recorte de ligacoes.medir)."""
    nota = {**n["nota"], "relacoes": n["relacoes_entre_conceitos"]}
    relacoes = [r for r in relacoes
                if r["relacao"] not in ligacoes.TIPOS_DE_LITERAIS and not set(r["categorias"]) & ligacoes.LITERAIS]
    a = piloto.avaliar(nota, relacoes, "livre")
    return {"achadas": a["relacoes_anotadas_achadas_parcial"], "anotadas": a["relacoes_anotadas"],
            "batem": a["relacoes_extraidas"] - len(a["novas"]), "extraidas": a["relacoes_extraidas"],
            "negacoes_achadas": a["negacoes_achadas_parcial"], "negacoes": a["negacoes_anotadas"]}


def comparar(de_a, de_b, sorteios, parte, todo):
    """A diferença de uma medida entre duas formas nas mesmas notas, com o intervalo de 95% dos sorteios.
    de_a e de_b: as contagens de cada nota."""
    def medida(contagens, indices):
        return piloto.fracao(sum(contagens[i][parte] for i in indices), sum(contagens[i][todo] for i in indices))

    pares = [(medida(de_a, s), medida(de_b, s)) for s in sorteios]
    diferencas = sorted(a - b for a, b in pares if a is not None and b is not None)
    todas = range(len(de_a))
    return {"diferenca": medida(de_a, todas) - medida(de_b, todas),
            "de": diferencas[round(0.025 * (len(diferencas) - 1))],
            "ate": diferencas[round(0.975 * (len(diferencas) - 1))]}


def comparacoes(notas, relacoes):
    """As diferenças entre pares de formas, por um bootstrap pareado: as notas sorteadas com reposição, as mesmas para
    as duas formas. relacoes: {forma: {nota: relações}}."""
    contagens = {k: [contagens_entre_conceitos(n, relacoes[k][n["arquivo"]]) for n in notas] for k in relacoes}
    rng = random.Random(piloto.SEMENTE)
    sorteios = [[rng.randrange(len(notas)) for _ in notas] for _ in range(REAMOSTRAS)]
    return {f"{a} - {b}": {nome: comparar(contagens[a], contagens[b], sorteios, parte, todo)
                           for nome, (parte, todo) in MEDIDAS_COMPARADAS.items()}
            for a, b in COMPARACOES if a in contagens and b in contagens}


def medir_formas(notas):
    """A situação e as medidas de cada forma nas notas já feitas, e as relações das formas que têm todas as notas."""
    situacao, medidas, completas = {}, {}, {}
    for chave in chaves_feitas():
        regs = registros(chave)
        prontas = [n for n in notas if n["arquivo"] in sem_erro(regs)]
        if not prontas:
            continue
        relacoes = {n["arquivo"]: ligacoes.do_qwen(n, regs[n["arquivo"]]) for n in prontas}
        medidas[chave] = ligacoes.medir(prontas, relacoes)
        if len(prontas) == len(notas):
            completas[chave] = relacoes
        situacao[chave] = {"nome": nome_da_forma(chave), "notas": len(prontas),
                           "com_erro": len(regs) - len(sem_erro(regs)),
                           "segundos_por_nota": sum(regs[n["arquivo"]]["segundos"] for n in prontas) / len(prontas),
                           "respostas_cortadas": sum(bool(regs[n["arquivo"]].get("cortada")) for n in prontas)}
    return situacao, medidas, completas


def imprimir_formas(dados):
    """As medidas das formas do 5e e da bancada, só entre conceitos e com todas as ligações."""
    total, situacao = dados["notas_de_teste"], dados["formas"]
    linhas = [(f"5e: {nome}", m, "") for nome, m in dados["referencias_do_5e"].items()
              if nome != "modelo, conceitos anotados"]
    for k, m in dados["medidas"].items():
        s = situacao[k]
        parcial = "" if s["notas"] == total else f" ({s['notas']} notas)"
        linhas.append((f"{k}: {s['nome']}{parcial}", m, f"{s['segundos_por_nota']:8.0f}"))
    for recorte, titulo in (("entre conceitos", "só entre conceitos (sem valor, dose e tempo)"),
                            ("todas", "todas as ligações")):
        print(f"\n== {total} notas de teste, {titulo}")
        print(f"   {'forma':56s}{ligacoes.CABECALHO_DAS_MEDIDAS}{'s/nota':>8s}")
        for rotulo, m, segundos in linhas:
            print(f"   {rotulo:56s}{ligacoes.colunas_das_medidas(m, recorte)}{segundos}")
    for k, s in situacao.items():
        if s["com_erro"] or s["respostas_cortadas"]:
            print(f"   {k}: {s['com_erro']} notas com erro, {s['respostas_cortadas']} com resposta cortada")


def imprimir_comparacoes(diferencas, n_notas):
    print(f"\n== Diferenças nas mesmas {n_notas} notas, só entre conceitos, em pontos, com o intervalo de 95%"
          f" ({REAMOSTRAS} sorteios das notas; 5d é o qwen do 5d e 5e, o modelo treinado do 5e)")
    print(f"   {'comparação':14s}" + "".join(f"{nome:>28s}" for nome in MEDIDAS_COMPARADAS))
    for par, d in diferencas.items():
        print(f"   {par:14s}" + "".join(f"{100 * m['diferenca']:+.1f} ({100 * m['de']:+.1f} a {100 * m['ate']:+.1f})"
                                       .rjust(28) for m in d.values()))


def medir():
    notas, do_5e, do_5d = notas_de_teste(), ler_json(ligacoes.SAIDA_JSON), grafo.registros_de_relacoes()
    situacao, medidas, completas = medir_formas(notas)
    completas["5d"] = {n["arquivo"]: ligacoes.do_qwen(n, do_5d[n["arquivo"]]) for n in notas}
    completas["5e"] = do_5e["relacoes"]["modelo treinado"]
    trata = medir_trata()
    dados = {"notas_de_teste": len(notas), "formas": situacao, "medidas": medidas,
             "referencias_do_5e": do_5e["medidas"], "comparacoes": comparacoes(notas, completas),
             "trata_conferido_a_mao": trata}
    grafo.salvar(dados, SAIDA_JSON)

    imprimir_formas(dados)
    imprimir_comparacoes(dados["comparacoes"], len(notas))
    if trata:
        print("\n   \"trata\" conferidos à mão (certas / respondidas):")
        for k, t in trata.items():
            print(f"   {k:14s}{t['certas']:4d} / {t['respondidas']:<4d}{piloto.pct(t['fracao']):>8s}")
    print(f"\nMedidas em {relativo(SAIDA_JSON)}")


def chave_do_trata(nota, r):
    """A mesma relação "trata" em formas diferentes: a nota e os dois termos, normalizados."""
    return nota, piloto.normalizar(r["origem"]), piloto.normalizar(r["destino"])


def so_trata(registro):
    return [r for r in registro["relacoes"] if r["relacao"] == "trata"]


def sortear_tratas(fontes):
    """Até TRATA_POR_FORMA relações "trata" de cada forma, misturadas e sem repetir; cada uma diz de que formas veio.
    fontes: {forma: {nota: registro}}."""
    rng, sorteadas = random.Random(piloto.SEMENTE), {}
    for forma, regs in fontes.items():
        tratas = [(a, r) for a, reg in sorted(regs.items()) if not reg.get("erro") for r in so_trata(reg)]
        for a, r in rng.sample(tratas, min(TRATA_POR_FORMA, len(tratas))):
            linha = sorteadas.setdefault(chave_do_trata(a, r), {"nota": a, **r, "formas": []})
            if forma not in linha["formas"]:
                linha["formas"].append(forma)
    linhas = list(sorteadas.values())
    rng.shuffle(linhas)  # quem confere não deve saber de onde veio cada relação
    return linhas


def amostra():
    """A planilha de relações "trata" para conferir à mão, com as letras de 05d_conferir_relacoes.py."""
    if os.path.exists(PLANILHA_TRATA):
        sys.exit(f"{relativo(PLANILHA_TRATA)} já existe e pode ter respostas.")
    de_teste = {n["arquivo"] for n in notas_de_teste()}
    fontes = {"5d": {a: r for a, r in grafo.registros_de_relacoes().items() if a in de_teste},
              **{k: registros(k) for k in chaves_feitas() if not k.startswith("5-")}}
    linhas = sortear_tratas(fontes)
    conferencia.gravar_planilha(linhas, PLANILHA_TRATA)
    grafo.salvar({"linhas": [{"numero": numero, **x} for numero, x in enumerate(linhas, 1)]}, AMOSTRA_TRATA)
    por_forma = collections.Counter(forma for x in linhas for forma in x["formas"])
    print(f"Planilha: {relativo(PLANILHA_TRATA)} ({len(linhas)} linhas;"
          f" {', '.join(f'{k}: {por_forma[k]}' for k in fontes)};"
          f" {sum(len(x['formas']) > 1 for x in linhas)} linhas sorteadas em mais de uma forma)")


def contar_respostas(linhas, respostas, segundas):
    """{forma: quantas relações "trata" receberam cada letra}. Numa forma com segunda leitura, contam as da forma de
    base que ela manteve; as outras vão para "<forma>, tiradas"."""
    contagem = collections.defaultdict(collections.Counter)
    for numero, resposta in respostas.items():
        x = linhas[numero]
        for forma in x["formas"]:
            contagem[forma][resposta] += 1
            segunda = segundas.get(f"5-{forma}", {}).get(x["nota"])
            if segunda and not segunda.get("erro"):
                ficou = chave_do_trata(x["nota"], x) in {chave_do_trata(x["nota"], r) for r in so_trata(segunda)}
                contagem[f"5-{forma}" + ("" if ficou else ", tiradas")][resposta] += 1
    return contagem


def medir_trata():
    """Quantas relações "trata" de cada forma foram marcadas como certas na planilha."""
    if not (os.path.exists(PLANILHA_TRATA) and os.path.exists(AMOSTRA_TRATA)):
        return None
    linhas = {x["numero"]: x for x in ler_json(AMOSTRA_TRATA)["linhas"]}
    respostas, _ = conferencia.ler_respostas(PLANILHA_TRATA)
    contagem = contar_respostas(linhas, respostas, {k: registros(k) for k in chaves_feitas() if k.startswith("5-")})
    medidas = {}
    for forma in (k for c in ("5d", *chaves_feitas()) for k in (c, f"{c}, tiradas") if k in contagem):
        certas, respondidas = contagem[forma]["s"], sum(contagem[forma].values())
        medidas[forma] = {"certas": certas, "respondidas": respondidas, "fracao": piloto.fracao(certas, respondidas)}
    return medidas or None


def main():
    argumentos = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    argumentos.add_argument("parte", choices=("rodar", "medir", "amostra"))
    argumentos.add_argument("forma", nargs="?", help="a forma da bancada (parte rodar): " + ", ".join(FORMAS)
                            + " ou 5-<forma> para a segunda leitura")
    argumentos.add_argument("--host", default="http://127.0.0.1:11434", help="endereço do Ollama")
    args = argumentos.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    if args.parte == "rodar":
        forma = args.forma or ""
        if (forma[2:] if forma.startswith("5-") else forma) not in FORMAS:
            sys.exit(f"Forma desconhecida: {args.forma}")
        rodar(forma, args.host)
    elif args.parte == "medir":
        medir()
    else:
        amostra()


if __name__ == "__main__":
    main()
