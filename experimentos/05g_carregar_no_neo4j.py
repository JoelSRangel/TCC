"""
Carrega no Neo4j o grafo do experimento 5g, para consulta no Neo4j Browser.

Cada conceito vira um nó com o grupo como rótulo (Doenca, Medicamento, SinalSintoma...) e grafo = "5g"; cada ligação
traz completo = true ou filtrado = true, conforme o grafo em que está. Os nós :Entidade, do grafo das anotações, não são
alterados. Cada carga substitui a anterior.

Uso (com o usuário e a senha do .env):
    python experimentos/05g_carregar_no_neo4j.py                    # todas as partes
    python experimentos/05g_carregar_no_neo4j.py --pasta parte1     # só uma parte
    python experimentos/05g_carregar_no_neo4j.py --testar           # só lê e confere os arquivos
    python experimentos/05g_carregar_no_neo4j.py --apagar           # tira o grafo 5g do banco
"""
import argparse
import base64
import collections
import json
import os
import re
import sys
import urllib.error
import urllib.request

from comum import RAIZ, ler_json, relativo

PASTA = os.path.join(RAIZ, "results", "experimento5g")
GRAFO = "5g"  # a marca dos nós e das ligações deste grafo no banco
LOTE = 1000  # nós ou ligações por pedido ao Neo4j

CONSULTAS = (
    ("um pedaço do grafo", "MATCH p=()-[r {completo: true}]->() RETURN p LIMIT 300"),
    ("um conceito e os vizinhos dele",
     'MATCH p=(c)-[r {completo: true}]-() WHERE c.grafo = "5g" AND toLower(c.name) CONTAINS "angina" RETURN p'),
    ("um pedaço do grafo filtrado", "MATCH p=()-[r {filtrado: true}]->() RETURN p LIMIT 300"),
    ("quantos conceitos de cada categoria",
     'MATCH (n) WHERE n.grafo = "5g" RETURN labels(n)[0] AS categoria, count(*) AS conceitos ORDER BY conceitos DESC'),
)


def rotulo(categoria):
    return "".join(p.capitalize() for p in categoria.split("_"))  # sinal_sintoma -> SinalSintoma


def ler_triplas(caminho):
    with open(caminho, encoding="utf-8") as f:
        return [tuple(linha.rstrip("\n").split("\t")) for linha in f if linha.strip()]


def ler_grafo(pasta):
    """Os nós (por rótulo) e as ligações (por tipo) dos grafos completo e filtrado da pasta, com as duas marcas, e
    quantos nós não estão no entidades.json."""
    if not os.path.exists(os.path.join(pasta, "grafo_completo.tsv")):
        sys.exit(f"Não há grafo em {relativo(pasta)}: rode antes a parte montar do 05g.")
    entidades = ler_json(os.path.join(pasta, "entidades.json"))
    completo, filtrado = (ler_triplas(os.path.join(pasta, f"grafo_{nome}.tsv")) for nome in ("completo", "filtrado"))
    todas, completo, filtrado = list(dict.fromkeys(completo + filtrado)), set(completo), set(filtrado)
    nos, sem_dados = collections.defaultdict(list), 0
    for chave in dict.fromkeys(e for o, _, d in todas for e in (o, d)):
        texto, categoria = chave.rsplit("|", 1)
        no = {"id": chave, "name": texto, "categoria": categoria, "grafo": GRAFO}
        if chave in entidades:
            e = entidades[chave]
            no.update(name=e["texto"], ocorrencias=e["ocorrencias"], notas=e["notas"])
        else:
            sem_dados += 1
        nos[rotulo(categoria)].append(no)
    ligacoes = collections.defaultdict(list)
    for o, tipo, d in todas:
        ligacoes[tipo.upper()].append({"origem": o, "destino": d, "completo": (o, tipo, d) in completo,
                                       "filtrado": (o, tipo, d) in filtrado})
    return nos, ligacoes, sem_dados


def ler_env(caminho):
    """As variáveis de um .env: linhas CHAVE=valor, com ou sem export e aspas."""
    variaveis = {}
    with open(caminho, encoding="utf-8") as f:
        for linha in f:
            m = re.match(r"\s*(?:export\s+)?(\w+)\s*=(.*)", linha)
            if m:
                valor = m[2].strip()
                entre_aspas = len(valor) > 1 and valor[0] == valor[-1] and valor[0] in "'\""
                variaveis[m[1]] = valor[1:-1] if entre_aspas else valor
    return variaveis


def credenciais():
    """Usuário e senha do Neo4j: do ambiente ou, se não estiverem lá, do .env da raiz (como faz o config.py)."""
    caminho = os.path.join(RAIZ, ".env")
    do_arquivo = ler_env(caminho) if os.path.exists(caminho) else {}
    usuario, senha = (os.environ.get(k) or do_arquivo.get(k) for k in ("NEO4J_USER", "NEO4J_PASSWORD"))
    if not senha:
        sys.exit("NEO4J_PASSWORD não definida: preencha a senha do seu Neo4j no .env da raiz (veja .env.example).")
    return usuario or "neo4j", senha


class Neo4j:
    """O pouco da API HTTP do Neo4j que a carga usa: uma consulta por pedido, cada uma na sua transação."""

    def __init__(self, http, banco):
        try:
            with urllib.request.urlopen(http, timeout=10) as resposta:
                descoberta = json.load(resposta)
        except (OSError, ValueError) as erro:
            sys.exit(f"O Neo4j não respondeu em {http} ({erro}). Ele está ligado?")
        self.versao = descoberta.get("neo4j_version", "?")
        self.edicao = descoberta.get("neo4j_edition", "?")
        modelo = descoberta.get("transaction", http.rstrip("/") + "/db/{databaseName}/tx")
        self.url = modelo.replace("{databaseName}", banco) + "/commit"
        # elementId() existe a partir do Neo4j 5 (as versões de 2025 em diante são numeradas pelo ano)
        principal = self.versao.split(".")[0]
        self.funcao_id = "elementId" if principal.isdigit() and int(principal) >= 5 else "id"
        usuario, senha = credenciais()
        self.cabecalhos = {"Content-Type": "application/json", "Accept": "application/json;charset=UTF-8",
                           "Authorization": "Basic " + base64.b64encode(f"{usuario}:{senha}".encode()).decode()}

    def rodar(self, consulta, **parametros):
        corpo = json.dumps({"statements": [{"statement": consulta, "parameters": parametros}]}).encode("utf-8")
        pedido = urllib.request.Request(self.url, data=corpo, headers=self.cabecalhos, method="POST")
        try:
            with urllib.request.urlopen(pedido, timeout=300) as resposta:
                conteudo = json.load(resposta)
        except urllib.error.HTTPError as erro:
            sys.exit("O Neo4j recusou o usuário ou a senha do .env." if erro.code == 401
                     else f"O Neo4j respondeu com erro {erro.code} em {self.url}.")
        except OSError as erro:
            sys.exit(f"A conexão com o Neo4j caiu ({erro}).")
        if conteudo.get("errors"):
            sys.exit(f"O Neo4j recusou a consulta: {conteudo['errors'][0].get('message')}")
        resultado = conteudo["results"][0]
        return [dict(zip(resultado["columns"], linha["row"])) for linha in resultado["data"]]


def apagar(banco):
    """Tira do banco os nós do 5g e as ligações deles, aos poucos; os nós :Entidade nunca entram."""
    total = 0
    while True:
        resposta = banco.rodar("MATCH (n) WHERE n.grafo = $grafo AND NOT n:Entidade WITH n LIMIT $lote"
                               " DETACH DELETE n RETURN count(*) AS apagados", grafo=GRAFO, lote=5 * LOTE)
        total += resposta[0]["apagados"]
        if not resposta[0]["apagados"]:
            return total


def carregar_no_banco(banco, nos, ligacoes):
    fid, ids = banco.funcao_id, {}
    for r, lista in sorted(nos.items()):
        for i in range(0, len(lista), LOTE):
            linhas = banco.rodar(f"UNWIND $nos AS dados CREATE (n:`{r}`) SET n = dados"
                                 f" RETURN dados.id AS id, {fid}(n) AS eid", nos=lista[i:i + LOTE])
            ids.update((linha["id"], linha["eid"]) for linha in linhas)
    for tipo, lista in sorted(ligacoes.items()):
        for i in range(0, len(lista), LOTE):
            lote = [{"a": ids[l["origem"]], "b": ids[l["destino"]], "completo": l["completo"],
                     "filtrado": l["filtrado"]} for l in lista[i:i + LOTE]]
            banco.rodar(f"UNWIND $ligacoes AS l MATCH (a) WHERE {fid}(a) = l.a MATCH (b) WHERE {fid}(b) = l.b"
                        f" CREATE (a)-[r:`{tipo}`]->(b) SET r.completo = l.completo, r.filtrado = l.filtrado,"
                        f" r.grafo = $grafo", ligacoes=lote, grafo=GRAFO)


def contar_no_banco(banco):
    """Conceitos, ligações do completo e ligações do filtrado que o 5g tem no banco."""
    nos = banco.rodar("MATCH (n) WHERE n.grafo = $grafo RETURN count(n) AS nos", grafo=GRAFO)[0]["nos"]
    ligacoes = banco.rodar("MATCH ()-[r]->() WHERE r.grafo = $grafo RETURN"
                           " sum(CASE WHEN r.completo THEN 1 ELSE 0 END) AS completo,"
                           " sum(CASE WHEN r.filtrado THEN 1 ELSE 0 END) AS filtrado", grafo=GRAFO)[0]
    return nos, ligacoes["completo"], ligacoes["filtrado"]


def contar_nos_arquivos(nos, ligacoes):
    """As mesmas contagens de contar_no_banco, nos arquivos."""
    todas = [l for lista in ligacoes.values() for l in lista]
    return sum(map(len, nos.values())), sum(l["completo"] for l in todas), sum(l["filtrado"] for l in todas)


def descrever(pasta, nos, ligacoes, sem_dados):
    n_nos, completo, filtrado = contar_nos_arquivos(nos, ligacoes)
    so_filtrado = sum(not l["completo"] for lista in ligacoes.values() for l in lista)
    print(f"Grafo em {relativo(pasta)}: {n_nos} conceitos, {completo} ligações no"
          f" completo e {filtrado} no filtrado ({so_filtrado} delas desviradas pelo filtro)")
    print("   conceitos: " + ", ".join(f"{r} {len(l)}" for r, l in sorted(nos.items(), key=lambda x: -len(x[1]))))
    por_tipo = {tipo: sum(l["completo"] for l in lista) for tipo, lista in ligacoes.items()}
    print("   ligações do completo: " + ", ".join(f"{t} {n}" for t, n in sorted(por_tipo.items(), key=lambda x: -x[1])))
    if sem_dados:
        print(f"   {sem_dados} conceitos das ligações não estão no entidades.json (entram só com o texto da chave)")


def carregar_e_conferir(banco, nos, ligacoes):
    print(f"   {apagar(banco)} nós de uma carga anterior do 5g apagados")
    carregar_no_banco(banco, nos, ligacoes)
    no_banco, nos_arquivos = contar_no_banco(banco), contar_nos_arquivos(nos, ligacoes)
    if no_banco == nos_arquivos:
        print(f"   carregado e conferido: o banco tem os {nos_arquivos[0]} conceitos e as ligações dos arquivos")
    else:
        print(f"   ATENÇÃO: o banco ficou com {no_banco[0]} conceitos, {no_banco[1]} ligações no completo e"
              f" {no_banco[2]} no filtrado, e os arquivos têm {nos_arquivos[0]}, {nos_arquivos[1]} e {nos_arquivos[2]}")


def main():
    argumentos = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    argumentos.add_argument("--pasta", default="prontas",
                            help="pasta do grafo dentro de results/experimento5g (prontas, parte1, ...)")
    argumentos.add_argument("--http", default="http://localhost:7474", help="endereço HTTP do Neo4j")
    argumentos.add_argument("--banco", default="neo4j", help="nome do banco dentro do Neo4j")
    argumentos.add_argument("--testar", action="store_true", help="só lê e confere os arquivos, sem o Neo4j")
    argumentos.add_argument("--apagar", action="store_true", help="tira o grafo do 5g do banco")
    args = argumentos.parse_args()

    if args.apagar:
        banco = Neo4j(args.http, args.banco)
        print(f"Neo4j {banco.versao} ({banco.edicao}): {apagar(banco)} nós do 5g apagados, com as ligações deles")
        return

    pasta = os.path.join(PASTA, args.pasta)
    nos, ligacoes, sem_dados = ler_grafo(pasta)
    descrever(pasta, nos, ligacoes, sem_dados)
    if args.testar:
        return

    banco = Neo4j(args.http, args.banco)
    print(f"Neo4j {banco.versao} ({banco.edicao}), banco {args.banco}")
    carregar_e_conferir(banco, nos, ligacoes)
    print(f"\nPara ver: abra {args.http}/browser/, entre com o seu usuário e senha e cole uma destas consultas:")
    for o_que, consulta in CONSULTAS:
        print(f"   {o_que}:\n      {consulta}")


if __name__ == "__main__":
    main()
