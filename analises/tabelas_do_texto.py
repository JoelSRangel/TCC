"""
Números e tabelas que vão para o texto do TCC, lidos dos resultados salvos em results/.

Cada parte do texto tem uma função aqui. O script só lê os resultados dos experimentos e mostra os valores já no
formato das tabelas do texto (LaTeX), para conferir antes de levar ao texto. Não precisa do ambiente conda.

Uso:
    python -X utf8 analises/tabelas_do_texto.py parte1    # a comparação das técnicas (experimentos 1, 1b e 1c)
    python -X utf8 analises/tabelas_do_texto.py parte2    # agrupamento e vizinho mais próximo (experimentos 3 e 3b)
    python -X utf8 analises/tabelas_do_texto.py parte3    # o grafo extraído do texto (experimentos 5 a 5g e 6)
    python -X utf8 analises/tabelas_do_texto.py parte4    # os usos e o guia (experimentos 4, 4b, 7, 8 e 9)
"""
import collections
import json
import os
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELOS = ("TransE", "TransE-128", "ComplEx", "RotatE")
METRICAS = ("MRR", "Hits@1", "Hits@3", "Hits@10")
PERDAS = {"marginranking": "margem", "softplus": "softplus", "nssa": "adversarial (NSSA)"}
# Tabela de resultados preliminares do texto (treino de 10 épocas, sem busca de configuração)
PRELIMINAR = {"TransE": 0.0048, "ComplEx": 0.0013, "RotatE": 0.0357}


def ler(nome):
    with open(os.path.join(RAIZ, "results", nome), encoding="utf-8") as f:
        return json.load(f)


def n(v, casas=4):
    return f"{v:.{casas}f}".replace(".", ",")


def mais_ou_menos(x):
    return f"{n(x['media'])} $\\pm$ {n(x['desvio'])}"


def parte1():
    amplo, basico = ler("experimento1_ampliado_resultados.json"), ler("experimento1_resultados.json")
    popular = ler("experimento1c_popularidade.json")["resultados"]["popularidade"]
    complex_1b = ler("experimento1b_complex.json")
    acaso, resumo = amplo["referencia_ao_acaso"], amplo["resumo"]

    t = amplo["triplas"]
    print("== Divisão das ligações")
    print(f"   treino {t['treino']}, validação {t['validacao']}, teste {t['teste']}; entidades {t['entidades']}")
    print(f"   configurações por modelo: {len(amplo['protocolo']['configuracoes'])}; modelos: {len(amplo['protocolo']['modelos'])};"
          f" treinos de seleção: {len(amplo['selecao'])}; treinos finais: {len(amplo['final'])}")
    parada = amplo["protocolo"]["parada_antecipada"]
    print(f"   lote {amplo['protocolo']['lote']}; até {amplo['protocolo']['max_epocas']} épocas; validação a cada {parada['frequency']} épocas;"
          f" para depois de {parada['patience']} medições sem melhora de {parada['relative_delta']:.0%}")
    epocas = [e["melhor_epoca"] for e in amplo["final"]]
    print(f"   melhor época dos treinos finais: de {min(epocas)} a {max(epocas)}")

    print("\n== Tabela: configuração escolhida para cada modelo (maior MRR na validação)")
    for m in MODELOS:
        c = resumo[m]["configuracao"]
        print(f"   {m} & {resumo[m]['dimensao']} & {PERDAS[c['perda']]} & {c['negativos']} & {n(c['taxa'], 3 if c['taxa'] < 0.01 else 2)} \\\\")

    print("\n== Tabela: predição de links no teste (média e desvio padrão de 5 sementes)")
    for m in MODELOS:
        print(f"   {m} & " + " & ".join(mais_ou_menos(resumo[m]["teste"][k]) for k in METRICAS) + " \\\\")
    print("   Popularidade (sem treino) & " + " & ".join(n(popular["teste"][k]) for k in METRICAS) + " \\\\")
    print("   Ao acaso & " + " & ".join(n(acaso[k]) for k in METRICAS) + " \\\\")

    print("\n== Tabela: MRR por tipo de relação e por lado previsto")
    relacoes = list(popular["teste_por_relacao"])
    print("   colunas: " + " | ".join(f"{r}: total, origem, destino" for r in relacoes)
          + " | ligações de teste: " + ", ".join(f"{r} {popular['teste_por_relacao'][r]['triplas']}" for r in relacoes))
    for m in MODELOS:
        linha = [n(resumo[m]["teste_por_relacao"][r][k]["media"]) for r in relacoes for k in ("MRR", "MRR_origem", "MRR_destino")]
        print(f"   {m} & " + " & ".join(linha) + " \\\\")
    print("   Popularidade (sem treino) & " + " & ".join(n(popular["teste_por_relacao"][r][k]) for r in relacoes
                                                           for k in ("MRR", "MRR_origem", "MRR_destino")) + " \\\\")

    print("\n== Números citados no texto")
    mrr = {m: resumo[m]["teste"]["MRR"]["media"] for m in MODELOS}
    pop = popular["teste"]["MRR"]
    for m in MODELOS:
        print(f"   {m}: MRR {n(mrr[m])} = {n(mrr[m] / pop, 2)} vez o da popularidade ({n(pop)}) e {n(mrr[m] / acaso['MRR'], 0)} vezes o do acaso"
              + (f"; no resultado preliminar era {n(PRELIMINAR[m])} ({n(mrr[m] / PRELIMINAR[m], 1)} vezes menos)" if m in PRELIMINAR else ""))
    print(f"   RotatE, Hits@10: {n(100 * resumo['RotatE']['teste']['Hits@10']['media'], 1)}%; popularidade: {n(100 * popular['teste']['Hits@10'], 1)}%")
    for r in relacoes:
        melhor = max(MODELOS, key=lambda m: resumo[m]["teste_por_relacao"][r]["MRR"]["media"])
        valor = resumo[melhor]["teste_por_relacao"][r]["MRR"]["media"]
        print(f"   {r}: melhor modelo {melhor} ({n(valor)}); popularidade {n(popular['teste_por_relacao'][r]['MRR'])};"
              f" razão {n(valor / popular['teste_por_relacao'][r]['MRR'], 1)}")
    print("   grade básica (taxa 0,001; 1 ou 16 negativos; margem ou softplus): "
          + "; ".join(f"{m} {n(basico['resumo'][m]['teste']['MRR']['media'])}" for m in ("TransE", "ComplEx", "RotatE")))
    c = complex_1b["resumo"]
    print(f"   ComplEx sem regularização (experimento 1b), melhor de {len(complex_1b['selecao'])} configurações: MRR "
          f"{mais_ou_menos(c['teste']['MRR'])} ({c['configuracao']})")


def parte2():
    agrupamento = ler("experimento3_agrupamento_experimento1_ampliado.json")
    vizinhos = ler("experimento3b_vizinhos_estrutura.json")
    modelos = agrupamento["modelos"]

    print("== Tabela: separação das categorias semânticas (média e desvio padrão de 5 sementes)")
    for m in MODELOS:
        c = modelos[m]["categorias"]
        print(f"   {m} & {mais_ou_menos(c['silhouette'])} & {mais_ou_menos(c['davies_bouldin'])} \\\\"
              f"      (entidades: {modelos[m]['entidades']}; valores por entidade: {modelos[m]['dimensao_real']})")

    print("\n== Tabela: K-means, Silhouette (S) e Davies-Bouldin (DB), média de 5 sementes")
    print("   colunas: K | " + " | ".join(f"{m}: S, DB" for m in MODELOS))
    for k in agrupamento["valores_k"]:
        print(f"   {k} & " + " & ".join(f"{n(modelos[m]['kmeans'][str(k)]['silhouette']['media'], 3)} & "
                                        f"{n(modelos[m]['kmeans'][str(k)]['davies_bouldin']['media'], 2)}" for m in MODELOS) + " \\\\")
    for m in MODELOS:
        s = {k: v["silhouette"]["media"] for k, v in modelos[m]["kmeans"].items()}
        desvio = max(v["silhouette"]["desvio"] for v in modelos[m]["kmeans"].values())
        print(f"   {m}: Silhouette de {n(min(s.values()), 3)} a {n(max(s.values()), 3)} (maior em K = {max(s, key=s.get)});"
              f" maior desvio entre sementes {n(desvio, 3)}")

    print("\n== Tabela: o vizinho mais próximo de cada entidade (cosseno), média de 5 sementes")
    print("   colunas: mediana da similaridade | entidades com vizinho de similaridade 0,5 ou mais | e, por tipo de par,"
          " a parte das entidades (e a mediana da similaridade)")
    grupos = ("equivalentes", "ligadas entre si", "ligação em comum", "outras")
    for m in MODELOS:
        v, r = modelos[m]["vizinho"], vizinhos["modelos"][m]["resumo"]
        print(f"   {m} & {n(v['mediana']['media'], 2)} & {n(100 * v['fracao_0_5_ou_mais']['media'], 1)}\\% & "
              + " & ".join(f"{n(100 * r[g]['fracao'], 1)}\\% ({n(r[g]['mediana'], 2)})" for g in grupos) + " \\\\")
    for dimensao, a in agrupamento["aleatorio"].items():
        print(f"   vetores ao acaso com {dimensao} valores: mediana {n(a['mediana'], 2)}; com vizinho de 0,5 ou mais: {n(100 * a['fracao_0_5_ou_mais'], 1)}%")

    print("\n== Números citados no texto")
    print(f"   entidades com uma única ligação no grafo de treino: {n(100 * vizinhos['fracao_uma_ligacao'], 1)}%")
    print(f"   entidades com pelo menos uma equivalente (as mesmas ligações): {n(100 * vizinhos['fracao_com_equivalente'], 1)}%")
    silhuetas = {m: modelos[m]["categorias"]["silhouette"]["media"] for m in MODELOS}
    print(f"   Silhouette das categorias: de {n(min(silhuetas.values()), 2)} ({min(silhuetas, key=silhuetas.get)}) a "
          f"{n(max(silhuetas.values()), 2)} ({max(silhuetas, key=silhuetas.get)})")
    for m in MODELOS:
        r = vizinhos["modelos"][m]["resumo"]
        print(f"   {m}: vizinho equivalente ou ligado à própria entidade: {n(100 * (r['equivalentes']['fracao'] + r['ligadas entre si']['fracao']), 1)}%")


def triplas_das_anotacoes():
    """As arestas do grafo das anotações, com a mesma chave dos experimentos 1 a 4 (texto normalizado + categoria)."""
    import glob
    import xml.etree.ElementTree as ET

    def chave(texto, tag):
        return " ".join((texto or "").strip().upper().split()) + "|" + str(tag)

    triplas = set()
    for arquivo in sorted(glob.glob(os.path.join(RAIZ, "data", "raw", "*.xml"))):
        raiz = ET.parse(arquivo).getroot()
        local = {a.get("id"): chave(a.get("text"), a.get("tag")) for a in raiz.findall(".//annotation")}
        for rel in raiz.findall(".//rel"):
            origem, destino = local.get(rel.get("annotation1")), local.get(rel.get("annotation2"))
            if origem and destino:
                triplas.add((origem, rel.get("reltype"), destino))
    return triplas


def triplas_do_tsv(nome):
    with open(os.path.join(RAIZ, "results", "experimento5g", "prontas", nome), encoding="utf-8") as f:
        return {tuple(l.rstrip("\r\n").split("\t")) for l in f if l.strip()}


def estrutura(triplas):
    """Entidades, arestas, tipos, vizinhos e componentes conexos, contando as ligações sem direção."""
    import collections
    vizinhos, arestas = collections.defaultdict(set), collections.Counter()
    for o, _, d in triplas:
        arestas[o] += 1
        arestas[d] += 1
        if o != d:
            vizinhos[o].add(d)
            vizinhos[d].add(o)
    entidades = set(arestas)
    vistos, maior = set(), 0
    for inicio in entidades:
        if inicio in vistos:
            continue
        pilha, tamanho = [inicio], 0
        vistos.add(inicio)
        while pilha:
            e = pilha.pop()
            tamanho += 1
            for v in vizinhos[e]:
                if v not in vistos:
                    vistos.add(v)
                    pilha.append(v)
        maior = max(maior, tamanho)
    return {"entidades": len(entidades), "arestas": len(triplas), "tipos": collections.Counter(r for _, r, _ in triplas),
            "uma aresta": sum(1 for e in entidades if arestas[e] == 1) / len(entidades),
            "um vizinho": sum(1 for e in entidades if len(vizinhos[e]) == 1) / len(entidades),
            "maior componente": maior, "media de vizinhos": sum(len(vizinhos[e]) for e in entidades) / len(entidades),
            "grau medio": 2 * len(triplas) / len(entidades),
            "categorias": collections.Counter(e.rsplit("|", 1)[1] for e in entidades)}


def parte3():
    g5d, g5g = ler("experimento5d_resultados.json"), ler("experimento5g_resultados.json")
    bancada, piloto_5b = ler("experimento5f_resultados.json"), ler("experimento5b_categorias.json")["resumo"]
    e6 = ler("experimento6_comparacao.json")
    ner = ler("experimento5c_ner.json")["protocolo"]

    def extracao(x):
        """Encontradas (texto idêntico e texto que casa em parte), confirmadas e negações encontradas."""
        return (f"{n(100 * x['relacoes_anotadas_achadas_exata'], 1)}% / {n(100 * x['relacoes_anotadas_achadas_parcial'], 1)}% | "
                f"confirmadas {n(100 * (1 - x['relacoes_novas']), 1)}% | negações {n(100 * x['negacoes_achadas_parcial'], 1)}% | "
                f"{n(x['relacoes_por_nota'], 1)} relações por nota")

    print("== Etapa 1: o BioBERTpt marcando os conceitos (5 partes; cada parte marcada por um modelo que não a viu)")
    print(f"   modelo base {ner['modelo_base']}; até {ner['epocas_maximas']} épocas, paciência {ner['paciencia']}; lote {ner['lote']};"
          f" taxa {ner['taxa']}; janelas de {ner['tokens_por_janela']} tokens com sobreposição de {ner['sobreposicao']}")
    for p in g5d["partes"]:
        print(f"   parte {p['parte']}: {p['notas_treino']} notas de treino, {p['notas_validacao']} de validação, "
              f"época escolhida {p['epoca_escolhida']}, {n(p['minutos'], 0)} min")
    m = g5d["marcacao"]["sem o piloto"]
    for versao, x in m.items():
        print(f"   {versao}: F1 com posição e categoria {n(100 * x['posicao_e_categoria']['f1'], 1)}%;"
              f" só posição {n(100 * x['so_posicao']['f1'], 1)}%")
    e1 = g5d["etapa_1"]["sem o piloto"]
    print(f"   {e1['notas']} notas; {n(e1['conceitos_listados_por_nota'], 1)} conceitos por nota; a lista contém"
          f" {n(100 * e1['anotados_na_lista_exata'], 1)}% (texto idêntico) / {n(100 * e1['anotados_na_lista_parcial'], 1)}% (em parte)"
          f" dos conceitos anotados; categoria certa em {n(100 * e1['categoria_certa'], 1)}%")

    print("\n== Piloto (20 notas, qwen2.5:7b): o que muda com a lista de conceitos (relações anotadas encontradas, em parte)")
    for forma, x in piloto_5b.items():
        print(f"   {forma}: {n(100 * x['relacoes_anotadas_achadas_parcial'], 1)}%")

    print(f"\n== Bancada (50 notas de teste, entre conceitos): encontradas (idêntico / em parte) | confirmadas | negações | segundos")
    referencias = bancada["referencias_do_5e"]
    print(f"   ligar conceitos vizinhos no texto (sem modelo): {extracao(referencias['vizinhos']['entre conceitos'])}")
    print(f"   modelo treinado com as anotações (5e): {extracao(referencias['modelo treinado']['entre conceitos'])}")
    for forma in ("1a", "1b", "2", "3a", "3b", "6", "4"):
        f = bancada["formas"][forma]
        print(f"   {f['nome']}: {extracao(bancada['medidas'][forma]['entre conceitos'])} | {n(f['segundos_por_nota'], 1)} s por nota")

    print("\n== Extração final, nas 976 notas fora do piloto e dos exemplos (entre conceitos)")
    juntas = g5g["medidas"]["partes 1, 2, 3, 4, 5 juntas"]
    for metodo in ("qwen3.5:27b (5g)", "qwen2.5:7b (5d)"):
        print(f"   {metodo}: {extracao(juntas[metodo]['entre conceitos'])}")
    horas = sum(p["horas"] for p in g5g["partes"].values())
    print(f"   tempo do qwen3.5:27b nas 998 notas: {n(horas, 1)} h ({n(60 * horas / 998, 1)} min por nota)")

    print("\n== Estrutura dos grafos (calculada aqui, com as ligações sem direção)")
    grafos = {"anotações": triplas_das_anotacoes(), "extraído, completo": triplas_do_tsv("grafo_completo.tsv"),
              "extraído, filtrado": triplas_do_tsv("grafo_filtrado.tsv")}
    for nome, triplas in grafos.items():
        s = estrutura(triplas)
        print(f"   {nome}: {s['entidades']} entidades, {s['arestas']} arestas, {len(s['tipos'])} tipos; "
              f"uma única aresta {n(100 * s['uma aresta'], 1)}%; um único vizinho {n(100 * s['um vizinho'], 1)}%; "
              f"maior componente {s['maior componente']} ({n(100 * s['maior componente'] / s['entidades'], 1)}%); "
              f"média de vizinhos {n(s['media de vizinhos'], 2)}; grau médio (arestas por entidade) {n(s['grau medio'], 2)}")
        print(f"      tipos: {dict(s['tipos'].most_common())}")
        if nome != "anotações":
            total = sum(s["categorias"].values())
            print("      categorias: " + ", ".join(f"{c} {n(100 * v / total, 1)}%" for c, v in s["categorias"].most_common()))
            sem_grupo = s["categorias"]["sem_categoria"] + s["categorias"]["abreviatura"]
            print(f"      sem grupo (fora da lista de conceitos ou só abreviação): {sem_grupo} ({n(100 * sem_grupo / total, 1)}%)")

    repetidas = g5g["grafos"]["partes 1, 2, 3, 4, 5 juntas"]["5g, completo"]["triplas_em_duas_notas_ou_mais"]
    print(f"   extraído, completo: arestas que aparecem em uma única nota {n(100 * (1 - repetidas), 1)}%")

    print("\n== Predição de links nos três grafos (experimento 6; MRR no teste, média de 5 sementes)")
    for nome, g in e6.items():
        pop = g["popularidade"]["teste"]
        print(f"   {nome}: {g['triplas']} arestas, {g['entidades']} entidades; popularidade MRR {n(pop['MRR'])}, Hits@10 {n(pop['Hits@10'])};"
              f" acaso {n(g['acaso']['MRR'])}")
        for m_ in MODELOS:
            r = g["resumo"][m_]
            print(f"      {m_}: MRR {mais_ou_menos(r['teste']['MRR'])} ({n(r['teste']['MRR']['media'] / pop['MRR'], 2)} vez a popularidade);"
                  f" Hits@10 {n(r['teste']['Hits@10']['media'])}; configuração {r['configuracao']}")
    for grafo in ("completo", "filtrado"):
        finais = ler(f"experimento6_{grafo}_resultados.json")["final"]
        print(f"   MRR de cada semente, 5g {grafo}: " + "; ".join(
            f"{m_} " + " ".join(n(e["teste"]["MRR"]) for e in finais if e["modelo"] == m_) for m_ in MODELOS))
    for nome in ("5g completo", "5g filtrado"):
        g = e6[nome]
        print(f"   por tipo de relação, {nome} (RotatE contra popularidade; arestas de teste):")
        for rel, p in g["popularidade"]["teste_por_relacao"].items():
            r = g["resumo"]["RotatE"]["teste_por_relacao"][rel]
            print(f"      {rel}: {p['triplas']} arestas; RotatE {n(r['MRR']['media'])}; popularidade {n(p['MRR'])}"
                  f" (origem {n(p['MRR_origem'])}, destino {n(p['MRR_destino'])})")


def parte4():
    rag, busca = ler("experimento4_rag.json"), ler("experimento4b_busca.json")
    diagnosticos = ler("experimento7_resultados.json")["todos os conceitos"]
    filtro, filtro_llm, bases = ler("experimento8_resultados.json"), ler("experimento8_base_llm_resultados.json"), ler("experimento8_comparacao_das_bases.json")
    fluxo = ler(os.path.join("experimento8", "fluxo", "resumo.json"))
    outros = ler("experimento9_resultados.json")
    tecnicas = ("TransE", "ComplEx", "RotatE", "Node2Vec")

    def pc(v):
        return f"{n(100 * v, 1)}%"

    def faixa(par):
        return f"{pc(par[0])} a {pc(par[1])}"

    print("== Busca de ligações que faltam (experimentos 4 e 4b)")
    print(f"   perguntas: {rag['perguntas_parte1']}; ligações de teste descartadas por já estarem no grafo: {rag['ligacoes_ja_no_grafo']};"
          f" por repetirem o texto de um conceito já ligado: {rag['ligacoes_com_texto_repetido']}")
    print(f"   ao acaso: {pc(rag['recuperacao']['acaso']['perguntas_com_acerto'])}")
    for fonte, r in sorted(busca["tabela"].items(), key=lambda x: -x[1]["perguntas_com_acerto"]):
        extra = ("" if "," not in fonte else f" ± {pc(r['desvio'])}; diferença para {busca['melhor_sem_vetores']}: "
                 f"{n(100 * r['diferenca_para_a_melhor_sem_vetores'], 1)} pontos ({n(100 * r['intervalo_da_diferenca'][0], 1)} a "
                 f"{n(100 * r['intervalo_da_diferenca'][1], 1)})")
        print(f"   {fonte}: {pc(r['perguntas_com_acerto'])}{extra}")
    print(f"   experimento 4 (só RotatE, semente 0): prováveis {pc(rag['recuperacao']['prováveis']['perguntas_com_acerto'])};"
          f" parecidos com corte de 0,5 {pc(rag['recuperacao']['parecidos']['perguntas_com_acerto'])}"
          f" ({n(rag['recuperacao']['parecidos']['sugestoes_por_pergunta'], 1)} sugestões por pergunta)")

    m = rag["protocolo"]["modelo_de_linguagem"]
    print(f"\n== Respostas da LLM ({m['nome']}, {m['parameter_size']}, {m['quantization_level']}; {len(rag['detalhes'])} perguntas)")
    print("   contexto: acerto | precisão | resposta escondida no contexto | resposta escondida citada | conceitos citados fora do contexto")
    for contexto, r in rag["respostas"].items():
        no_contexto = "-" if r["escondido_no_contexto"] is None else pc(r["escondido_no_contexto"])
        fora = "-" if r["fora_do_contexto"] is None else pc(r["fora_do_contexto"])
        print(f"   {contexto}: {pc(r['acerto'])} | {pc(r['precisao'])} | {no_contexto} | {pc(r['escondido'])} | {fora}")

    print(f"\n== Sugerir diagnósticos (experimento 7; {diagnosticos['notas']} notas; cada método no grafo em que foi melhor)")
    metodos = diagnosticos["metodos"]
    familias = collections.defaultdict(list)
    for nome in metodos:
        familias[nome.split(" (")[0]].append(nome)
    for familia, nomes in sorted(familias.items(), key=lambda x: -max(metodos[k]["acerto"]["10"] for k in x[1])):
        melhor = max(nomes, key=lambda k: metodos[k]["acerto"]["10"])
        x = metodos[melhor]
        diferenca = x.get("diferenca_para_coocorrencia")
        print(f"   {melhor}: entre as 10 {pc(x['acerto']['10'])} ({faixa(x['intervalo_10'])}); em 1º {pc(x['acerto']['1'])};"
              f" fora das 10 mais comuns {pc(x['acerto_fora_das_comuns'])}"
              + (f"; diferença para a coocorrência {n(100 * diferenca[0], 1)} pontos ({n(100 * diferenca[1], 1)} a {n(100 * diferenca[2], 1)})"
                 if diferenca else ""))

    print(f"\n== Julgar ligações novas (experimento 8; {filtro['prontuarios']} prontuários, {filtro['ligacoes']} ligações propostas)")
    for nome, r in (("grafo das anotações", filtro), ("grafo extraído", filtro_llm)):
        print(f"   base: {nome}")
        for g, x in r["grupos"].items():
            print(f"      grupo {g}: {pc(x['fracao'])} das ligações; {pc(x['batem'])} batem com as anotações")
        for t in sorted(r["tecnicas"], key=lambda t: -r["tecnicas"][t]["auc"]):
            x = r["tecnicas"][t]
            cortes = "; ".join(f"mantendo {int(100 * float(c))}%: {pc(x['cortes'][c]['batem'])} batem, {pc(x['cortes'][c]['certas_mantidas'])} das certas ficam"
                               for c in ("0.25", "0.5"))
            print(f"      {t}: AUC {n(x['auc'], 3)} ({n(x['intervalo_auc'][0], 3)} a {n(x['intervalo_auc'][1], 3)}); {cortes}")
    a = filtro["antes_do_filtro"]
    c = filtro["tecnicas"]["TransE"]["cortes"]["0.5"]
    print(f"   fluxo inteiro (TransE, mantendo 50%): confirmadas {pc(a['confirmadas'])} -> {pc(c['fluxo_confirmadas'])};"
          f" encontradas {pc(a['encontradas'])} -> {pc(c['fluxo_encontradas'])}")
    cp = filtro["tecnicas"]["TransE"]["complemento"]
    print(f"   sugerir ligações que a LLM não fez (TransE, 5 por nota): {pc(cp['precisao'])} batem (ao acaso {n(100 * filtro['complemento_ao_acaso'], 2)}%);"
          f" recuperou {pc(cp['faltantes_recuperadas'])} das que faltavam")
    print(f"   as duas bases nas mesmas {bases['ligacoes']} ligações (AUC anotações / extraído / diferença):")
    for t, x in bases["tecnicas"].items():
        print(f"      {t}: {n(x['auc_anotacoes'], 3)} / {n(x['auc_llm'], 3)} / {n(100 * x['diferenca'], 1)} pontos"
              f" ({n(100 * x['intervalo'][0], 1)} a {n(100 * x['intervalo'][1], 1)})")
    reais = {k: v for k, v in fluxo["prontuarios"].items() if k.endswith(".xml")}
    total = collections.Counter()
    for v in reais.values():
        for g, x in v["grupos"].items():
            total[g] += x["ligacoes"]
    print(f"   demonstração com {len(reais)} prontuários nunca usados ({fluxo['tecnica']}, corte {n(fluxo['corte'], 2)}):"
          f" {sum(v['ligacoes'] for v in reais.values())} ligações propostas; {dict(total)};"
          f" minutos da LLM por prontuário: {', '.join(n(v['segundos_da_llm'] / 60, 1) for v in reais.values())}")

    print("\n== Prever a categoria (experimento 9; melhor dos dois classificadores; média de 5 rodadas)")
    for base, d in outros["categoria"].items():
        valores = {mt: max(cl["acertos"]["media"] for cl in d["metodos"][mt].values()) for mt in d["metodos"]}
        print(f"   {base}: {int(d['tamanhos']['conceitos']['media'])} conceitos, {int(d['tamanhos']['grupos']['media'])} grupos; "
              + "; ".join(f"{mt} {pc(v)}" for mt, v in sorted(valores.items(), key=lambda x: -x[1])))
    print("\n== Achar duplicatas (experimento 9; a gêmea entre as 10 mais parecidas)")
    for base, d in outros["duplicatas"].items():
        print(f"   {base}: {int(d['tamanhos']['consultas']['media'])} entidades com gêmea; "
              + "; ".join(f"{mt} {pc(x['entre as 10']['media'])}" for mt, x in sorted(d["metodos"].items(), key=lambda x: -x[1]["entre as 10"]["media"])))
    e = outros["erros"]
    print(f"\n== Apontar ligações suspeitas (experimento 9; grafo extraído; {int(e['itens_por_rodada'])} ligações por rodada, {pc(e['batem'])} batem)")
    for mt, x in sorted(e["metodos"].items(), key=lambda x: -x[1]["auc"]):
        print(f"   {mt}: AUC {n(x['auc'], 3)} ({n(x['intervalo_auc'][0], 3)} a {n(x['intervalo_auc'][1], 3)}); batem entre as 25% de menor nota"
              f" {pc(x['batem_no_quarto_de_menor_nota'])}, entre as 25% de maior nota {pc(x['batem_no_quarto_de_maior_nota'])}")
    for t, x in e["ligacoes_do_treino"].items():
        print(f"   ligações do treino, {t}: AUC {n(x['auc'], 3)}; nota máxima em {pc(x['com_nota_maxima'])}")


PARTES = {"parte1": parte1, "parte2": parte2, "parte3": parte3, "parte4": parte4}

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) != 2 or sys.argv[1] not in PARTES:
        sys.exit(f"Uso: python -X utf8 analises/tabelas_do_texto.py [{' | '.join(PARTES)}]")
    PARTES[sys.argv[1]]()
