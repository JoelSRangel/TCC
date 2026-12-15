"""
Tabelas e números do capítulo de resultados, lidos de results/ e mostrados no formato do texto.

Uso:
    python analises/tabelas_do_texto.py parte1    # comparação das técnicas (experimentos 1, 1b e 1c)
    python analises/tabelas_do_texto.py parte2    # agrupamento e vizinho mais próximo (3 e 3b)
    python analises/tabelas_do_texto.py parte3    # grafo extraído do texto (5 a 5g e 6)
    python analises/tabelas_do_texto.py parte4    # usos e guia (4, 4b, 7, 8 e 9)
"""
import collections
import json
import os
import sys

import corpus
from estrutura_do_grafo import estrutura

RESULTADOS = os.path.join(corpus.RAIZ, "results")
MODELOS = ("TransE", "TransE-128", "ComplEx", "RotatE")
METRICAS = ("MRR", "Hits@1", "Hits@3", "Hits@10")
LADOS = ("MRR", "MRR_origem", "MRR_destino")
PERDAS = {"marginranking": "margem", "softplus": "softplus", "nssa": "adversarial (NSSA)"}
# MRR da fase inicial (analises/resultados_preliminares.py)
PRELIMINAR = {"TransE": 0.0048, "ComplEx": 0.0013, "RotatE": 0.0357}
NAS_5_PARTES = "partes 1, 2, 3, 4, 5 juntas"


def ler(*caminho):
    with open(os.path.join(RESULTADOS, *caminho), encoding="utf-8") as f:
        return json.load(f)


def n(v, casas=4):
    return f"{v:.{casas}f}".replace(".", ",")


def pc(v):
    return f"{n(100 * v, 1)}%"


def pontos(diferenca, intervalo):
    """Uma diferença entre porcentagens, com o intervalo de 95%."""
    return f"{n(100 * diferenca, 1)} pontos ({n(100 * intervalo[0], 1)} a {n(100 * intervalo[1], 1)})"


def auc(valor, intervalo):
    return f"AUC {n(valor, 3)} ({n(intervalo[0], 3)} a {n(intervalo[1], 3)})"


def mais_ou_menos(x):
    return f"{n(x['media'])} $\\pm$ {n(x['desvio'])}"


def linha_da_tabela(*colunas):
    return "   " + " & ".join(colunas) + " \\\\"


# Parte 1: comparação das técnicas
def mostrar_protocolo(amplo):
    t, protocolo = amplo["triplas"], amplo["protocolo"]
    parada, epocas = protocolo["parada_antecipada"], [e["melhor_epoca"] for e in amplo["final"]]
    print("== Divisão das ligações")
    print(f"   treino {t['treino']}, validação {t['validacao']}, teste {t['teste']}; entidades {t['entidades']}")
    print(f"   configurações por modelo: {len(protocolo['configuracoes'])}; modelos: {len(protocolo['modelos'])};"
          f" treinos de seleção: {len(amplo['selecao'])}; treinos finais: {len(amplo['final'])}")
    print(f"   lote {protocolo['lote']}; até {protocolo['max_epocas']} épocas; validação a cada"
          f" {parada['frequency']} épocas; para depois de {parada['patience']} medições sem melhora de"
          f" {parada['relative_delta']:.0%}")
    print(f"   melhor época dos treinos finais: de {min(epocas)} a {max(epocas)}")


def tabelas_da_predicao(resumo, popular, acaso):
    print("\n== Tabela: configuração escolhida para cada modelo (maior MRR na validação)")
    for m in MODELOS:
        c = resumo[m]["configuracao"]
        print(linha_da_tabela(m, str(resumo[m]["dimensao"]), PERDAS[c["perda"]], str(c["negativos"]),
                              n(c["taxa"], 3 if c["taxa"] < 0.01 else 2)))

    print("\n== Tabela: predição de links no teste (média e desvio padrão de 5 sementes)")
    for m in MODELOS:
        print(linha_da_tabela(m, *(mais_ou_menos(resumo[m]["teste"][k]) for k in METRICAS)))
    print(linha_da_tabela("Popularidade (sem treino)", *(n(popular["teste"][k]) for k in METRICAS)))
    print(linha_da_tabela("Ao acaso", *(n(acaso[k]) for k in METRICAS)))

    print("\n== Tabela: MRR por tipo de relação e por lado previsto")
    popular = popular["teste_por_relacao"]
    print("   colunas: " + " | ".join(f"{r}: total, origem, destino" for r in popular)
          + " | ligações de teste: " + ", ".join(f"{r} {p['triplas']}" for r, p in popular.items()))
    for m in MODELOS:
        por_relacao = resumo[m]["teste_por_relacao"]
        print(linha_da_tabela(m, *(n(por_relacao[r][k]["media"]) for r in popular for k in LADOS)))
    print(linha_da_tabela("Popularidade (sem treino)", *(n(p[k]) for p in popular.values() for k in LADOS)))


def numeros_da_predicao(resumo, popular, acaso):
    print("\n== Números citados no texto")
    mrr, pop = {m: resumo[m]["teste"]["MRR"]["media"] for m in MODELOS}, popular["teste"]["MRR"]
    for m in MODELOS:
        preliminar = "" if m not in PRELIMINAR else (f"; no resultado preliminar era {n(PRELIMINAR[m])}"
                                                     f" ({n(mrr[m] / PRELIMINAR[m], 1)} vezes menos)")
        print(f"   {m}: MRR {n(mrr[m])} = {n(mrr[m] / pop, 2)} vez o da popularidade ({n(pop)}) e"
              f" {n(mrr[m] / acaso['MRR'], 0)} vezes o do acaso{preliminar}")
    print(f"   RotatE, Hits@10: {pc(resumo['RotatE']['teste']['Hits@10']['media'])};"
          f" popularidade: {pc(popular['teste']['Hits@10'])}")
    for r, p in popular["teste_por_relacao"].items():
        da_relacao = {m: resumo[m]["teste_por_relacao"][r]["MRR"]["media"] for m in MODELOS}
        melhor = max(MODELOS, key=da_relacao.get)
        print(f"   {r}: melhor modelo {melhor} ({n(da_relacao[melhor])}); popularidade {n(p['MRR'])};"
              f" razão {n(da_relacao[melhor] / p['MRR'], 1)}")


def parte1():
    amplo, basico = ler("experimento1_ampliado_resultados.json"), ler("experimento1_resultados.json")
    popular = ler("experimento1c_popularidade.json")["resultados"]["popularidade"]
    complex_1b = ler("experimento1b_complex.json")
    resumo, acaso = amplo["resumo"], amplo["referencia_ao_acaso"]
    mostrar_protocolo(amplo)
    tabelas_da_predicao(resumo, popular, acaso)
    numeros_da_predicao(resumo, popular, acaso)
    na_basica = {m: n(basico["resumo"][m]["teste"]["MRR"]["media"]) for m in ("TransE", "ComplEx", "RotatE")}
    print("   grade básica (taxa 0,001; 1 ou 16 negativos; margem ou softplus): "
          + "; ".join(f"{m} {mrr}" for m, mrr in na_basica.items()))
    c = complex_1b["resumo"]
    print(f"   ComplEx sem regularização (experimento 1b), melhor de {len(complex_1b['selecao'])} configurações: MRR "
          f"{mais_ou_menos(c['teste']['MRR'])} ({c['configuracao']})")


# Parte 2: agrupamento e vizinho mais próximo
def tabelas_do_agrupamento(modelos, valores_k):
    print("== Tabela: separação das categorias semânticas (média e desvio padrão de 5 sementes)")
    for m in MODELOS:
        c = modelos[m]["categorias"]
        print(linha_da_tabela(m, mais_ou_menos(c["silhouette"]), mais_ou_menos(c["davies_bouldin"]))
              + f"      (entidades: {modelos[m]['entidades']}; valores por entidade: {modelos[m]['dimensao_real']})")

    print("\n== Tabela: K-means, Silhouette (S) e Davies-Bouldin (DB), média de 5 sementes")
    print("   colunas: K | " + " | ".join(f"{m}: S, DB" for m in MODELOS))
    for k in valores_k:
        com_k = [modelos[m]["kmeans"][str(k)] for m in MODELOS]
        print(linha_da_tabela(str(k), *(n(x[medida]["media"], casas) for x in com_k
                                        for medida, casas in (("silhouette", 3), ("davies_bouldin", 2)))))
    for m in MODELOS:
        s = {k: v["silhouette"]["media"] for k, v in modelos[m]["kmeans"].items()}
        desvio = max(v["silhouette"]["desvio"] for v in modelos[m]["kmeans"].values())
        print(f"   {m}: Silhouette de {n(min(s.values()), 3)} a {n(max(s.values()), 3)}"
              f" (maior em K = {max(s, key=s.get)}); maior desvio entre sementes {n(desvio, 3)}")


def tabela_dos_vizinhos(modelos, aleatorio, vizinhos):
    print("\n== Tabela: o vizinho mais próximo de cada entidade (cosseno), média de 5 sementes")
    print("   colunas: mediana da similaridade | entidades com vizinho de similaridade 0,5 ou mais | e, por tipo de"
          " par, a parte das entidades (e a mediana da similaridade)")
    grupos = ("equivalentes", "ligadas entre si", "ligação em comum", "outras")
    for m in MODELOS:
        v, r = modelos[m]["vizinho"], vizinhos["modelos"][m]["resumo"]
        print(linha_da_tabela(m, n(v["mediana"]["media"], 2), f"{n(100 * v['fracao_0_5_ou_mais']['media'], 1)}\\%",
                              *(f"{n(100 * r[g]['fracao'], 1)}\\% ({n(r[g]['mediana'], 2)})" for g in grupos)))
    for dimensao, a in aleatorio.items():
        print(f"   vetores ao acaso com {dimensao} valores: mediana {n(a['mediana'], 2)};"
              f" com vizinho de 0,5 ou mais: {pc(a['fracao_0_5_ou_mais'])}")


def parte2():
    agrupamento = ler("experimento3_agrupamento_experimento1_ampliado.json")
    vizinhos = ler("experimento3b_vizinhos_estrutura.json")
    modelos = agrupamento["modelos"]
    tabelas_do_agrupamento(modelos, agrupamento["valores_k"])
    tabela_dos_vizinhos(modelos, agrupamento["aleatorio"], vizinhos)

    print("\n== Números citados no texto")
    print(f"   entidades com uma única ligação no grafo de treino: {pc(vizinhos['fracao_uma_ligacao'])}")
    print(f"   entidades com pelo menos uma equivalente (as mesmas ligações): {pc(vizinhos['fracao_com_equivalente'])}")
    silhouettes = {m: modelos[m]["categorias"]["silhouette"]["media"] for m in MODELOS}
    menor, maior = min(silhouettes, key=silhouettes.get), max(silhouettes, key=silhouettes.get)
    print(f"   Silhouette das categorias: de {n(silhouettes[menor], 2)} ({menor}) a"
          f" {n(silhouettes[maior], 2)} ({maior})")
    for m in MODELOS:
        r = vizinhos["modelos"][m]["resumo"]
        print(f"   {m}: vizinho equivalente ou ligado à própria entidade:"
              f" {pc(r['equivalentes']['fracao'] + r['ligadas entre si']['fracao'])}")


# Parte 3: grafo extraído do texto
def mostrar_etapa_1(g5d, ner):
    print("== Etapa 1: o BioBERTpt marcando os conceitos (5 partes; cada parte marcada por um modelo que não a viu)")
    print(f"   modelo base {ner['modelo_base']}; até {ner['epocas_maximas']} épocas, paciência {ner['paciencia']};"
          f" lote {ner['lote']}; taxa {ner['taxa']}; janelas de {ner['tokens_por_janela']} tokens com sobreposição de"
          f" {ner['sobreposicao']}")
    for p in g5d["partes"]:
        print(f"   parte {p['parte']}: {p['notas_treino']} notas de treino, {p['notas_validacao']} de validação, "
              f"época escolhida {p['epoca_escolhida']}, {n(p['minutos'], 0)} min")
    for versao, x in g5d["marcacao"]["sem o piloto"].items():
        completa = x["posicao_e_categoria"]
        print(f"   {versao}: F1 com posição e categoria {pc(completa['f1'])} (precisão {pc(completa['precisao'])},"
              f" revocação {pc(completa['revocacao'])}); só posição {pc(x['so_posicao']['f1'])}")
    e1 = g5d["etapa_1"]["sem o piloto"]
    print(f"   {e1['notas']} notas; {n(e1['conceitos_listados_por_nota'], 1)} conceitos por nota; a lista contém"
          f" {pc(e1['anotados_na_lista_exata'])} (texto idêntico) / {pc(e1['anotados_na_lista_parcial'])} (em parte)"
          f" dos conceitos anotados; categoria certa em {pc(e1['categoria_certa'])}")


def extracao(medidas):
    """Entre conceitos: encontradas (texto idêntico e texto que casa em parte), confirmadas e negações encontradas."""
    x = medidas["entre conceitos"]
    return (f"{pc(x['relacoes_anotadas_achadas_exata'])} / {pc(x['relacoes_anotadas_achadas_parcial'])} | "
            f"confirmadas {pc(1 - x['relacoes_novas'])} | negações {pc(x['negacoes_achadas_parcial'])} | "
            f"{n(x['relacoes_por_nota'], 1)} relações por nota")


def mostrar_extracao(piloto_5b, bancada, g5g):
    print("\n== Piloto (20 notas, qwen2.5:7b): o que muda com a lista de conceitos (relações anotadas encontradas,"
          " em parte)")
    for forma, x in piloto_5b.items():
        print(f"   {forma}: {pc(x['relacoes_anotadas_achadas_parcial'])}")

    print("\n== Bancada (50 notas de teste, entre conceitos): encontradas (idêntico / em parte) | confirmadas |"
          " negações | segundos")
    referencias = bancada["referencias_do_5e"]
    print(f"   ligar conceitos vizinhos no texto (sem modelo): {extracao(referencias['vizinhos'])}")
    print(f"   modelo treinado com as anotações (5e): {extracao(referencias['modelo treinado'])}")
    for forma in ("1a", "1b", "2", "3a", "3b", "6", "4"):
        f = bancada["formas"][forma]
        print(f"   {f['nome']}: {extracao(bancada['medidas'][forma])} | {n(f['segundos_por_nota'], 1)} s por nota")

    print("\n== Extração final, nas 976 notas fora do piloto e dos exemplos (entre conceitos)")
    for metodo in ("qwen3.5:27b (5g)", "qwen2.5:7b (5d)"):
        print(f"   {metodo}: {extracao(g5g['medidas'][NAS_5_PARTES][metodo])}")
    horas = sum(p["horas"] for p in g5g["partes"].values())
    print(f"   tempo do qwen3.5:27b nas 998 notas: {n(horas, 1)} h ({n(60 * horas / 998, 1)} min por nota)")


def triplas_do_tsv(nome):
    with open(os.path.join(RESULTADOS, "experimento5g", "prontas", nome), encoding="utf-8") as f:
        return {tuple(l.rstrip("\r\n").split("\t")) for l in f if l.strip()}


def mostrar_estrutura(nome, triplas):
    """Entidades, arestas, vizinhos e componentes conexos, contando as ligações sem direção."""
    vizinhos = collections.defaultdict(set)
    for o, _, d in triplas:
        vizinhos[o].add(d)
        vizinhos[d].add(o)
    n_vizinhos = [len(v - {e}) for e, v in vizinhos.items()]  # uma aresta de uma entidade com ela mesma não é vizinho
    s = estrutura(vizinhos, [(o, d) for o, _, d in triplas])
    tipos = collections.Counter(r for _, r, _ in triplas)
    print(f"   {nome}: {s['nos']} entidades, {s['arestas']} arestas, {len(tipos)} tipos;"
          f" uma única aresta {pc(sum(g == 1 for g in s['grau'].values()) / s['nos'])};"
          f" um único vizinho {pc(sum(v == 1 for v in n_vizinhos) / s['nos'])};"
          f" maior componente {s['maior_componente']} ({pc(s['maior_componente'] / s['nos'])});"
          f" média de vizinhos {n(sum(n_vizinhos) / s['nos'], 2)};"
          f" grau médio (arestas por entidade) {n(s['grau_medio_todos'], 2)}")
    print(f"      tipos: {dict(tipos.most_common())}")


def mostrar_categorias(triplas):
    categorias = collections.Counter(e.rsplit("|", 1)[1] for e in sorted({x for o, _, d in triplas for x in (o, d)}))
    total, sem_grupo = sum(categorias.values()), categorias["sem_categoria"] + categorias["abreviatura"]
    print("      categorias: " + ", ".join(f"{c} {pc(v / total)}" for c, v in categorias.most_common()))
    print(f"      sem grupo (fora da lista de conceitos ou só abreviação): {sem_grupo} ({pc(sem_grupo / total)})")


def mostrar_predicao_nos_grafos(e6):
    print("\n== Predição de links nos três grafos (experimento 6; MRR no teste, média de 5 sementes)")
    for nome, g in e6.items():
        pop = g["popularidade"]["teste"]
        print(f"   {nome}: {g['triplas']} arestas, {g['entidades']} entidades; popularidade MRR {n(pop['MRR'])},"
              f" Hits@10 {n(pop['Hits@10'])}; acaso {n(g['acaso']['MRR'])}")
        for m in MODELOS:
            r = g["resumo"][m]
            print(f"      {m}: MRR {mais_ou_menos(r['teste']['MRR'])}"
                  f" ({n(r['teste']['MRR']['media'] / pop['MRR'], 2)} vez a popularidade);"
                  f" Hits@10 {n(r['teste']['Hits@10']['media'])}; configuração {r['configuracao']}")
    for grafo in ("completo", "filtrado"):
        finais = ler(f"experimento6_{grafo}_resultados.json")["final"]
        por_modelo = {m: " ".join(n(e["teste"]["MRR"]) for e in finais if e["modelo"] == m) for m in MODELOS}
        print(f"   MRR de cada semente, 5g {grafo}: "
              + "; ".join(f"{m} {valores}" for m, valores in por_modelo.items()))
    for nome in ("5g completo", "5g filtrado"):
        print(f"   por tipo de relação, {nome} (RotatE contra popularidade; arestas de teste):")
        rotate = e6[nome]["resumo"]["RotatE"]["teste_por_relacao"]
        for rel, p in e6[nome]["popularidade"]["teste_por_relacao"].items():
            print(f"      {rel}: {p['triplas']} arestas; RotatE {n(rotate[rel]['MRR']['media'])};"
                  f" popularidade {n(p['MRR'])} (origem {n(p['MRR_origem'])}, destino {n(p['MRR_destino'])})")


def parte3():
    g5g = ler("experimento5g_resultados.json")
    mostrar_etapa_1(ler("experimento5d_resultados.json"), ler("experimento5c_ner.json")["protocolo"])
    mostrar_extracao(ler("experimento5b_categorias.json")["resumo"], ler("experimento5f_resultados.json"), g5g)

    print("\n== Estrutura dos grafos (calculada aqui, com as ligações sem direção)")
    mostrar_estrutura("anotações", corpus.triplas())
    for nome in ("completo", "filtrado"):
        triplas = triplas_do_tsv(f"grafo_{nome}.tsv")
        mostrar_estrutura(f"extraído, {nome}", triplas)
        mostrar_categorias(triplas)
    repetidas = g5g["grafos"][NAS_5_PARTES]["5g, completo"]["triplas_em_duas_notas_ou_mais"]
    print(f"   extraído, completo: arestas que aparecem em uma única nota {pc(1 - repetidas)}")
    mostrar_predicao_nos_grafos(ler("experimento6_comparacao.json"))


# Parte 4: usos e guia
def mostrar_busca(rag, busca):
    print("== Busca de ligações que faltam (experimentos 4 e 4b)")
    print(f"   perguntas: {rag['perguntas_parte1']}; ligações de teste descartadas por já estarem no grafo:"
          f" {rag['ligacoes_ja_no_grafo']}; por repetirem o texto de um conceito já ligado:"
          f" {rag['ligacoes_com_texto_repetido']}")
    recuperacao = rag["recuperacao"]
    print(f"   ao acaso: {pc(recuperacao['acaso']['perguntas_com_acerto'])}")
    for fonte, r in sorted(busca["tabela"].items(), key=lambda x: -x[1]["perguntas_com_acerto"]):
        diferenca = "" if "desvio" not in r else (
            f" ± {pc(r['desvio'])}; diferença para {busca['melhor_sem_vetores']}: "
            + pontos(r["diferenca_para_a_melhor_sem_vetores"], r["intervalo_da_diferenca"]))
        print(f"   {fonte}: {pc(r['perguntas_com_acerto'])}{diferenca}")
    print(f"   experimento 4 (só RotatE, semente 0): prováveis {pc(recuperacao['prováveis']['perguntas_com_acerto'])};"
          f" parecidos com corte de 0,5 {pc(recuperacao['parecidos']['perguntas_com_acerto'])}"
          f" ({n(recuperacao['parecidos']['sugestoes_por_pergunta'], 1)} sugestões por pergunta)")


def mostrar_respostas(rag):
    m = rag["protocolo"]["modelo_de_linguagem"]
    print(f"\n== Respostas da LLM ({m['nome']}, {m['parameter_size']}, {m['quantization_level']};"
          f" {len(rag['detalhes'])} perguntas)")
    print("   contexto: acerto | precisão | resposta escondida no contexto | resposta escondida citada |"
          " conceitos citados fora do contexto")
    medidas = ("acerto", "precisao", "escondido_no_contexto", "escondido", "fora_do_contexto")
    for contexto, r in rag["respostas"].items():
        print(f"   {contexto}: " + " | ".join("-" if r[k] is None else pc(r[k]) for k in medidas))


def mostrar_diagnosticos(diagnosticos):
    print(f"\n== Sugerir diagnósticos (experimento 7; {diagnosticos['notas']} notas; cada método no grafo em que foi"
          f" melhor)")
    melhores = {}
    for nome, x in diagnosticos["metodos"].items():
        familia = nome.split(" (")[0]
        if familia not in melhores or x["acerto"]["10"] > melhores[familia][1]["acerto"]["10"]:
            melhores[familia] = (nome, x)
    for nome, x in sorted(melhores.values(), key=lambda item: -item[1]["acerto"]["10"]):
        baixo, alto = x["intervalo_10"]
        diferenca = x.get("diferenca_para_coocorrencia")
        print(f"   {nome}: entre as 10 {pc(x['acerto']['10'])} ({pc(baixo)} a {pc(alto)});"
              f" em 1º {pc(x['acerto']['1'])}; fora das 10 mais comuns {pc(x['acerto_fora_das_comuns'])}"
              + (f"; diferença para a coocorrência {pontos(diferenca[0], diferenca[1:])}" if diferenca else ""))


def mostrar_filtro(filtro, filtro_llm):
    print(f"\n== Julgar ligações novas (experimento 8; {filtro['prontuarios']} prontuários, {filtro['ligacoes']}"
          f" ligações propostas)")
    for nome, r in (("grafo das anotações", filtro), ("grafo extraído", filtro_llm)):
        print(f"   base: {nome}")
        for g, x in r["grupos"].items():
            print(f"      grupo {g}: {pc(x['fracao'])} das ligações; {pc(x['batem'])} batem com as anotações")
        for t, x in sorted(r["tecnicas"].items(), key=lambda item: -item[1]["auc"]):
            cortes = "; ".join(f"mantendo {corte}%: {pc(x['cortes'][c]['batem'])} batem,"
                               f" {pc(x['cortes'][c]['certas_mantidas'])} das certas ficam"
                               for corte, c in ((25, "0.25"), (50, "0.5")))
            print(f"      {t}: {auc(x['auc'], x['intervalo_auc'])}; {cortes}")
    antes, transe = filtro["antes_do_filtro"], filtro["tecnicas"]["TransE"]
    depois, complemento = transe["cortes"]["0.5"], transe["complemento"]
    print(f"   fluxo inteiro (TransE, mantendo 50%): confirmadas {pc(antes['confirmadas'])} ->"
          f" {pc(depois['fluxo_confirmadas'])}; encontradas {pc(antes['encontradas'])} ->"
          f" {pc(depois['fluxo_encontradas'])}")
    print(f"   sugerir ligações que a LLM não fez (TransE, 5 por nota): {pc(complemento['precisao'])} batem"
          f" (ao acaso {n(100 * filtro['complemento_ao_acaso'], 2)}%);"
          f" recuperou {pc(complemento['faltantes_recuperadas'])} das que faltavam")


def mostrar_bases_e_fluxo(bases, fluxo):
    print(f"   as duas bases nas mesmas {bases['ligacoes']} ligações (AUC anotações / extraído / diferença):")
    for t, x in bases["tecnicas"].items():
        print(f"      {t}: {n(x['auc_anotacoes'], 3)} / {n(x['auc_llm'], 3)} /"
              f" {pontos(x['diferenca'], x['intervalo'])}")
    reais = [v for k, v in fluxo["prontuarios"].items() if k.endswith(".xml")]
    total = collections.Counter()
    for v in reais:
        total.update({g: x["ligacoes"] for g, x in v["grupos"].items()})
    print(f"   demonstração com {len(reais)} prontuários nunca usados ({fluxo['tecnica']},"
          f" corte {n(fluxo['corte'], 2)}): {sum(v['ligacoes'] for v in reais)} ligações propostas; {dict(total)};"
          f" minutos da LLM por prontuário: {', '.join(n(v['segundos_da_llm'] / 60, 1) for v in reais)}")


def mostrar_outros_usos(outros):
    def em_ordem(valores):
        return "; ".join(f"{m} {pc(v)}" for m, v in sorted(valores.items(), key=lambda x: -x[1]))

    print("\n== Prever a categoria (experimento 9; melhor dos dois classificadores; média de 5 rodadas)")
    for base, d in outros["categoria"].items():
        conceitos, grupos = (int(d["tamanhos"][k]["media"]) for k in ("conceitos", "grupos"))
        valores = {m: max(c["acertos"]["media"] for c in x.values()) for m, x in d["metodos"].items()}
        print(f"   {base}: {conceitos} conceitos, {grupos} grupos; {em_ordem(valores)}")
    print("\n== Achar duplicatas (experimento 9; a gêmea entre as 10 mais parecidas)")
    for base, d in outros["duplicatas"].items():
        valores = {m: x["entre as 10"]["media"] for m, x in d["metodos"].items()}
        print(f"   {base}: {int(d['tamanhos']['consultas']['media'])} entidades com gêmea; {em_ordem(valores)}")
    e = outros["erros"]
    print(f"\n== Apontar ligações suspeitas (experimento 9; grafo extraído; {int(e['itens_por_rodada'])} ligações por"
          f" rodada, {pc(e['batem'])} batem)")
    for m, x in sorted(e["metodos"].items(), key=lambda item: -item[1]["auc"]):
        print(f"   {m}: {auc(x['auc'], x['intervalo_auc'])}; batem entre as 25% de menor nota"
              f" {pc(x['batem_no_quarto_de_menor_nota'])}, entre as 25% de maior nota"
              f" {pc(x['batem_no_quarto_de_maior_nota'])}")
    for t, x in e["ligacoes_do_treino"].items():
        print(f"   ligações do treino, {t}: AUC {n(x['auc'], 3)}; nota máxima em {pc(x['com_nota_maxima'])}")


def parte4():
    rag = ler("experimento4_rag.json")
    mostrar_busca(rag, ler("experimento4b_busca.json"))
    mostrar_respostas(rag)
    mostrar_diagnosticos(ler("experimento7_resultados.json")["todos os conceitos"])
    mostrar_filtro(ler("experimento8_resultados.json"), ler("experimento8_base_llm_resultados.json"))
    mostrar_bases_e_fluxo(ler("experimento8_comparacao_das_bases.json"), ler("experimento8", "fluxo", "resumo.json"))
    mostrar_outros_usos(ler("experimento9_resultados.json"))


PARTES = {"parte1": parte1, "parte2": parte2, "parte3": parte3, "parte4": parte4}

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) != 2 or sys.argv[1] not in PARTES:
        sys.exit(f"Uso: python analises/tabelas_do_texto.py [{' | '.join(PARTES)}]")
    PARTES[sys.argv[1]]()
