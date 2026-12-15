"""
Experimento 5g: o grafo do texto das 998 notas, ligado pelo qwen3.5:27b.

Usa os conceitos marcados no experimento 5d e o pedido da forma 4 do 5f. As notas são processadas parte por parte, e
cada parte pronta gera um grafo completo e um filtrado. As medidas não contam as 20 notas do piloto nem as 2 de exemplo.

Saídas: results/experimento5g/ (relacoes.jsonl, parte<k>/ e prontas/) e results/experimento5g_resultados.json

Uso (com o Ollama rodando):
    python experimentos/05g_grafo_do_texto_27b.py ligar --montar    # todas as partes; continua de onde parou
    python experimentos/05g_grafo_do_texto_27b.py ligar 1           # só a parte 1
    python experimentos/05g_grafo_do_texto_27b.py montar
Para pausar, crie um arquivo vazio chamado PAUSAR em results/experimento5g.
"""
import argparse
import collections
import csv
import json
import os
import sys
import time

from comum import RAIZ, carregar, ler_json, ler_jsonl, relativo

PASTA = os.path.join(RAIZ, "results", "experimento5g")
SAIDA_RELACOES = os.path.join(PASTA, "relacoes.jsonl")
PASTA_PRONTAS = os.path.join(PASTA, "prontas")
ARQUIVO_PAUSA = os.path.join(PASTA, "PAUSAR")
SAIDA_JSON = os.path.join(RAIZ, "results", "experimento5g_resultados.json")
FORMA = "4"  # a forma da bancada usada aqui
LEIA_ME = """\
# Experimento 5g: o grafo do texto ligado pelo qwen3.5:27b

Refeito por `python -X utf8 experimentos/05g_grafo_do_texto_27b.py montar` em {quando}. O script explica o método no \
começo do arquivo.

As 998 notas do SemClinBr estão nas mesmas 5 partes do experimento 5d. Os conceitos de cada nota vêm do
modelo de conceitos do 5d que não viu a parte dela. As ligações vêm do qwen3.5:27b, com o pedido da forma 4
da bancada (5f): os 5 tipos (trata, tem_resultado, localizado_em, nega, associado_a) e duas notas de exemplo.

## Situação das partes

| Parte | Notas | Ligadas | Pronta | Grafo da parte |
|---|---|---|---|---|
{tabela}

O grafo de todas as partes prontas juntas fica em `prontas/` ({partes_prontas}).

## Arquivos

- `relacoes.jsonl`: uma linha por nota ligada, com o arquivo .xml (`nota`), a `parte`, as `relacoes`
  (origem, relacao, destino), as respostas cruas do modelo, os `segundos` e `quando` ela foi ligada. As 50
  notas trazidas da bancada têm `de`. Se uma nota aparece duas vezes, vale a última linha.
- `parte<k>_notas.csv`: os arquivos .xml da parte k e a situação de cada um (ligada, trazida da bancada,
  com erro ou pendente). É atualizado a cada nota enquanto a parte é ligada; abre no Excel.
- `parte<k>/` e `prontas/`, um grafo cada:
  - `notas.txt`: os arquivos .xml que entraram no grafo;
  - `grafo_completo.tsv`: todas as ligações entre conceitos, uma tripla por linha (origem, tipo, destino),
    separadas por tabulação, sem cabeçalho;
  - `grafo_filtrado.tsv`: só as ligações que respeitam as regras de categoria do experimento 5b;
  - `entidades.json`: cada entidade (`texto normalizado|categoria`) com o texto mais comum, a categoria,
    as notas em que aparece e quantos vizinhos tem em cada grafo.
- `../experimento5g_resultados.json`: as medidas contra as anotações e o tamanho dos grafos.

## Como pausar e continuar

- Para pausar a ligação das notas, crie um arquivo vazio chamado `PAUSAR` nesta pasta: ela para depois da
  nota em que está.
- Para continuar, apague o `PAUSAR` e rode
  `python -X utf8 experimentos/05g_grafo_do_texto_27b.py ligar --montar` (no Windows, com o Ollama aberto).
  Ela continua de onde parou e monta os grafos cada vez que uma parte fica pronta.

## Para usar no PyKEEN

```python
from pykeen.triples import TriplesFactory
triplas = TriplesFactory.from_path("results/experimento5g/prontas/grafo_completo.tsv")
```

## Observações

- Os grafos não têm as ligações que tocam valores ou tempos (os tipos tem_dose, tem_valor e tem_tempo
  saíram). O `entidades.json` tem todos os conceitos das listas, fora os valores e os tempos, mesmo os que
  não entraram em nenhuma ligação: esses têm 0 vizinhos.
- As medidas não contam as 20 notas do piloto, que serviram para ajustar os pedidos, nem as 2 notas de
  exemplo (9596.xml e 9792.xml), cuja resposta vai no próprio pedido. Os grafos têm todas as notas.
"""

# O pedido, a extração e as notas marcadas: os da bancada (5f) e, por ela, os do 5d
bancada = carregar("05f_bancada_de_extracao.py")
grafo, ligacoes, piloto = bancada.grafo, bancada.ligacoes, bancada.piloto
MODELO, COM_EXEMPLOS = bancada.FORMAS[FORMA]


def registros_de_relacoes():
    """O último registro de cada nota já ligada."""
    return {r["nota"]: r for r in ler_jsonl(SAIDA_RELACOES)}


def gravar(registros):
    with open(SAIDA_RELACOES, "a", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in registros)


def arquivo_da_parte(k):
    return os.path.join(PASTA, f"parte{k}_notas.csv")


def situacao_da_nota(registro):
    if registro is None:
        return "pendente"
    if registro.get("erro"):
        return "com erro"
    return "trazida da bancada (5f)" if registro.get("de") else "ligada"


def atualizar_lista_da_parte(k, itens):
    """A planilha das notas (arquivos .xml) da parte k, com a situação de cada uma. Se ela estiver aberta no Excel, fica
    para a próxima nota."""
    registros, temporario = registros_de_relacoes(), arquivo_da_parte(k) + ".tmp"
    try:
        with open(temporario, "w", encoding="utf-8-sig", newline="") as f:
            escritor = csv.writer(f, delimiter=";")
            escritor.writerow(["nota", "situação", "relações", "segundos", "ligada em"])
            for item in itens:
                r = registros.get(item["arquivo"])
                escritor.writerow([item["arquivo"], situacao_da_nota(r), *(
                    [len(r["relacoes"]), r.get("segundos", ""), r.get("quando", "")] if r else ["", "", ""])])
        os.replace(temporario, arquivo_da_parte(k))
    except OSError as erro:
        print(f"   (não deu para atualizar {relativo(arquivo_da_parte(k))}: {erro})")


def trazer_as_da_bancada():
    """Os registros das 50 notas de teste que a forma 4 da bancada já ligou, com o mesmo modelo, pedido e lista."""
    feitas = registros_de_relacoes()
    trazidas = [{**r, "parte": 1, "de": f"5f, forma {FORMA}"} for a, r in sorted(bancada.registros(FORMA).items())
                if not r.get("erro") and a not in feitas]
    if trazidas:
        gravar(trazidas)
        print(f"   {len(trazidas)} notas da parte 1 trazidas da bancada (5f, forma {FORMA})")


def notas_da_parte(k):
    return ler_json(grafo.arquivo_conceitos(k))["notas"]


def ligadas_da_parte(itens, registros):
    """Os arquivos da parte já ligados sem erro."""
    return [i["arquivo"] for i in itens if i["arquivo"] in registros and not registros[i["arquivo"]].get("erro")]


def ligar_nota(item, k, modelo):
    """O registro das relações de uma nota da parte k. Uma falha fica no campo "erro"."""
    comeco, registro = time.time(), {"nota": item["arquivo"], "parte": k}
    try:
        registro.update(bancada.ligar_nota(bancada.nota_marcada(item), modelo, COM_EXEMPLOS))
    except (OSError, ValueError) as erro:  # sem conexão, erro do servidor ou resposta que não é JSON
        registro.update(relacoes=[], erro=repr(erro))
    registro.update(segundos=round(time.time() - comeco, 1), quando=time.strftime("%Y-%m-%d %H:%M:%S"))
    return registro


def ligar_parte(k, itens, pendentes, modelo):
    """Liga as notas pendentes da parte k, gravando cada uma. Devolve se terminou (o arquivo PAUSAR interrompe)."""
    modelo.carregar()
    comeco = time.time()
    for numero, item in enumerate(pendentes, 1):
        if os.path.exists(ARQUIVO_PAUSA):
            print(f"\nPausado. Para continuar, apague {relativo(ARQUIVO_PAUSA)} e rode a parte ligar"
                  f" de novo: ela continua de onde parou.")
            return False
        registro = ligar_nota(item, k, modelo)
        gravar([registro])
        atualizar_lista_da_parte(k, itens)
        restante = (time.time() - comeco) / numero * (len(pendentes) - numero)
        print(f"   [{numero}/{len(pendentes)}] {item['arquivo']}: {len(registro['relacoes'])} relações"
              f" ({registro['segundos']} s; a parte termina por volta de"
              f" {time.strftime('%d/%m %H:%M', time.localtime(time.time() + restante))})"
              + (f" ERRO: {registro['erro']}" if registro.get("erro") else ""))
    return True


def ligar(partes, host, montar_cada_parte):
    versao, modelo = piloto.versao_do_ollama(host), bancada.Modelo(MODELO, host)
    print(f"Ollama {versao}; {MODELO}{' (sem pensar)' if modelo.sem_pensar else ''}, com o pedido da forma {FORMA} da"
          f" bancada")
    os.makedirs(PASTA, exist_ok=True)
    trazer_as_da_bancada()
    for k in partes:
        itens = notas_da_parte(k)
        feitas = ligadas_da_parte(itens, registros_de_relacoes())
        pendentes = [item for item in itens if item["arquivo"] not in feitas]
        atualizar_lista_da_parte(k, itens)
        print(f"\n== Parte {k}: {len(pendentes)} de {len(itens)} notas para ligar"
              f" (lista em {relativo(arquivo_da_parte(k))})")
        if not pendentes:
            continue
        if not ligar_parte(k, itens, pendentes, modelo):
            return
        if montar_cada_parte and len(ligadas_da_parte(itens, registros_de_relacoes())) == len(itens):
            print(f"\n== Parte {k} pronta: montando os grafos")
            try:
                montar()
            except Exception as erro:  # um erro ao montar não para a ligação das outras partes
                print(f"   Erro ao montar: {erro!r}")
    print(f"\nRelações em {relativo(SAIDA_RELACOES)}")


def pasta_da_parte(k):
    return os.path.join(PASTA, f"parte{k}")


def sem_literais(tripla):
    return not {grafo.categoria_da(tripla[0]), grafo.categoria_da(tripla[2])} & ligacoes.LITERAIS


def montar_grafo(notas, registros, pasta):
    """Grava o grafo das notas, sem as ligações que tocam valores ou tempos."""
    do_texto = grafo.GrafoDoTexto({a: n["lista"] for a, n in notas.items()}, registros, ligacoes.LITERAIS)
    do_texto.gravar(pasta)
    with open(os.path.join(pasta, "notas.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(a + "\n" for a in sorted(notas))
    return do_texto


def medir_notas(notas, registros, registros_5d, fora):
    """As medidas do qwen3.5:27b (5g) e do qwen2.5:7b (5d) nas mesmas notas, sem as notas de fora."""
    avaliadas = [{**n, "relacoes_entre_conceitos": ligacoes.relacoes_entre_conceitos(n["caminho"])}
                 for a, n in sorted(notas.items()) if a not in fora]
    medidas = {"notas": len(avaliadas)}
    for nome, regs in (("qwen3.5:27b (5g)", registros), ("qwen2.5:7b (5d)", registros_5d)):
        relacoes = {n["arquivo"]: ligacoes.do_qwen(n, regs[n["arquivo"]]) for n in avaliadas}
        medidas[nome] = ligacoes.medir(avaliadas, relacoes)
    return medidas


def grafos_para_comparar(notas, do_texto, registros_5d):
    """O tamanho e as ligações dos grafos do 5g, do grafo completo do 5d e do grafo das anotações, nas mesmas notas
    (no 5d, só entre conceitos, sem os tipos de valor, dose e tempo)."""
    do_5d = collections.defaultdict(set)
    for arquivo, n in notas.items():
        conceitos = {piloto.normalizar(c["texto"]): c["categoria"] for c in n["lista"]}
        for t in grafo.triplas_da_nota(registros_5d[arquivo]["relacoes"], conceitos)[0]:
            if sem_literais(t) and t[1] not in ligacoes.TIPOS_DE_LITERAIS:
                do_5d[t].add(arquivo)
    anotacoes = grafo.grafo_das_anotacoes([n["caminho"] for n in notas.values()], grafo.chave_do_texto)
    return {"5g, completo": grafo.estatisticas(do_texto.completo),
            "5g, filtrado": grafo.estatisticas(do_texto.filtrado),
            "5d, completo, entre conceitos": grafo.estatisticas(do_5d),
            "anotações": grafo.estatisticas(anotacoes)}


def escrever_leia_me(situacao, prontas):
    tabela = "\n".join(f"| {k} | {s['notas']} | {s['ligadas']} | {'sim' if k in prontas else 'não'} | "
                       f"{f'`parte{k}/`' if k in prontas else '—'} |" for k, s in situacao.items())
    partes_prontas = f"parte{'s' if len(prontas) > 1 else ''} {', '.join(map(str, prontas))}"
    with open(os.path.join(PASTA, "LEIA-ME.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(LEIA_ME.format(quando=time.strftime("%d/%m/%Y %H:%M"), tabela=tabela, partes_prontas=partes_prontas))


def situacao_das_partes(partes, registros):
    """Quantas notas cada parte tem, quantas estão ligadas e em quantas horas."""
    print("== Partes")
    situacao = {}
    for k, itens in partes.items():
        ligadas = ligadas_da_parte(itens, registros)
        horas = sum(registros[a].get("segundos", 0) for a in ligadas) / 3600
        situacao[k] = {"notas": len(itens), "ligadas": len(ligadas), "horas": horas}
        print(f"   parte {k}: {len(ligadas)} de {len(itens)} notas ligadas, {horas:.1f} horas"
              + (" (pronta)" if len(ligadas) == len(itens) else ""))
    return situacao


def imprimir_medidas(medidas):
    pct = piloto.pct
    print("\n== Ligações entre conceitos, contra as anotações (sem as notas do piloto e as de exemplo)")
    print(f"   {'notas':28s}{'modelo':20s}{'ligações/nota':>14s}{'encontradas':>13s}{'confirmadas':>13s}"
          f"{'negações':>10s}{'trata/nota':>12s}")
    for grupo, m in medidas.items():
        rotulo = f"{grupo} ({m['notas']})"
        for nome in ("qwen3.5:27b (5g)", "qwen2.5:7b (5d)"):
            r = m[nome]["entre conceitos"]
            confirmadas = None if r["relacoes_novas"] is None else 1 - r["relacoes_novas"]
            print(f"   {rotulo:28s}{nome:20s}{r['relacoes_por_nota']:14.1f}"
                  f"{pct(r['relacoes_anotadas_achadas_parcial']):>13s}{pct(confirmadas):>13s}"
                  f"{pct(r['negacoes_achadas_parcial']):>10s}{m[nome]['trata_por_nota']:12.1f}")


def imprimir_grafos(grafos):
    pct = piloto.pct
    print("\n== Grafos (nas mesmas notas)")
    print(f"   {'notas':28s}{'grafo':32s}{'entidades':>10s}{'triplas':>9s}{'vizinhos':>9s}{'um vizinho':>11s}"
          f"{'maior parte ligada':>19s}")
    for grupo, gs in grafos.items():
        for nome, g in gs.items():
            print(f"   {grupo:28s}{nome:32s}{g['entidades']:10d}{g['triplas']:9d}{g['vizinhos_media']:9.1f}"
                  f"{pct(g['com_um_vizinho']):>11s}{pct(g['maior_componente']):>19s}")


def montar():
    registros, registros_5d = registros_de_relacoes(), grafo.registros_de_relacoes()
    partes = {k: notas_da_parte(k) for k in range(1, grafo.PARTES + 1)}
    situacao = situacao_das_partes(partes, registros)
    prontas = [k for k, s in situacao.items() if s["ligadas"] == s["notas"]]
    if not prontas:
        sys.exit("Nenhuma parte pronta ainda: o grafo só é montado com partes inteiras.")

    fora = {os.path.basename(a) for a in grafo.ner.divisao()[2]} | set(bancada.EXEMPLOS)
    medidas, grafos, todas = {}, {}, {}
    for k in prontas:
        notas = {i["arquivo"]: bancada.nota_marcada(i) for i in partes[k]}
        todas.update(notas)
        do_texto = montar_grafo(notas, registros, pasta_da_parte(k))
        medidas[f"parte {k}"] = medir_notas(notas, registros, registros_5d, fora)
        grafos[f"parte {k}"] = grafos_para_comparar(notas, do_texto, registros_5d)
    juntas = f"partes {', '.join(map(str, prontas))} juntas"
    if len(prontas) > 1:
        medidas[juntas] = medir_notas(todas, registros, registros_5d, fora)
    grafos[juntas] = grafos_para_comparar(todas, montar_grafo(todas, registros, PASTA_PRONTAS), registros_5d)
    grafo.salvar({"modelo": MODELO, "forma_da_bancada": FORMA, "partes": situacao, "prontas": prontas,
                  "fora_das_medidas": sorted(fora), "medidas": medidas, "grafos": grafos}, SAIDA_JSON)
    escrever_leia_me(situacao, prontas)

    imprimir_medidas(medidas)
    imprimir_grafos(grafos)
    print(f"\nGrafos em {relativo(PASTA)} (veja o LEIA-ME.md); medidas em {relativo(SAIDA_JSON)}")


def main():
    argumentos = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    argumentos.add_argument("parte", choices=("ligar", "montar"))
    argumentos.add_argument("partes", nargs="*", type=int,
                            help="as partes das notas para ligar, de 1 a 5 (sem nenhuma, todas, na ordem)")
    argumentos.add_argument("--montar", action="store_true",
                            help="na parte ligar, monta os grafos cada vez que uma parte fica pronta")
    argumentos.add_argument("--host", default="http://127.0.0.1:11434", help="endereço do Ollama (parte ligar)")
    args = argumentos.parse_args()
    if not set(args.partes) <= set(range(1, grafo.PARTES + 1)):
        argumentos.error(f"as partes vão de 1 a {grafo.PARTES}")
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    if args.parte == "ligar":
        ligar(args.partes or range(1, grafo.PARTES + 1), args.host, args.montar)
    else:
        montar()


if __name__ == "__main__":
    main()
