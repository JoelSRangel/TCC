"""
Relações do SemClinBr: tipos, direção, cardinalidade, composição e exemplos citados no texto.

Uso: python analises/relacoes.py
"""
import collections
import sys

from corpus import ler_notas

TIPOS = ("associated_with", "negation_of")
EXEMPLOS = (("LIMPO", "associated_with", "CURATIVO"), ("PUPILAS", "associated_with", "FOTORREAGENTES"),
            ("SEM", "negation_of", "QUEIXAS"), ("NEGA", "negation_of", "TABAGISMO"), ("SEM", "negation_of", "EDEMA"),
            ("OSTEOMIELITE", "negation_of", "NÃO ESPECIFICADA"))


def texto_de(conceito):
    return conceito.split("|")[0]


def pct(parte, total):
    return 100 * parte / total


def ler_corpus():
    """Quantas vezes cada aresta aparece, a tag de cada conceito e quantas relações de cada tipo há nos XMLs."""
    ocorrencias, por_tipo_no_xml, tag_do_conceito = collections.Counter(), collections.Counter(), {}
    n_notas = 0
    for _, anotacoes, relacoes in ler_notas():
        n_notas += 1
        tag_do_conceito.update(anotacoes.values())
        for o, tipo, d in relacoes:
            por_tipo_no_xml[tipo] += 1
            if o in anotacoes and d in anotacoes:
                ocorrencias[(anotacoes[o][0], anotacoes[d][0], tipo)] += 1
    return n_notas, ocorrencias, tag_do_conceito, por_tipo_no_xml


def mostrar_totais(por_tipo_no_xml, arestas):
    print("1. Ocorrências de cada tipo de relação nos XMLs  [texto: 9.825 e 1.600]")
    for tipo, c in por_tipo_no_xml.most_common():
        print(f"   {tipo}: {c}")

    print(f"\n2. Arestas do grafo unificado: {len(arestas)}  [texto: 9.253]")
    for tipo in TIPOS:
        n = sum(t == tipo for _, _, t in arestas)
        print(f"   {tipo}: {n} ({pct(n, len(arestas)):.1f}%)")
    print("   [texto: 8.365 (90,4%) e 888 (9,6%)]")


def mostrar_cardinalidade(arestas, tag_de):
    print("\n3. Cardinalidade, direção e arestas inversas, por tipo de relação")
    print("   [texto: associated_with N-para-N, 7,4% com inversa; negation_of 1-para-N,")
    print("    3,6% com inversa e 96% partindo de uma expressão de negação]")
    for tipo in TIPOS:
        pares = {(o, d) for o, d, t in arestas if t == tipo}
        caudas_por_cabeca = len(pares) / len({o for o, _ in pares})
        cabecas_por_cauda = len(pares) / len({d for _, d in pares})
        classe = ("1" if cabecas_por_cauda < 1.5 else "N") + "-para-" + ("1" if caudas_por_cabeca < 1.5 else "N")
        com_inversa = sum((d, o) in pares for o, d in pares)
        origem_negacao = sum("Negation" in (tag_de[o] or "") for o, _ in pares)
        print(f"   {tipo}: {classe} (caudas por cabeça {caudas_por_cabeca:.2f};"
              f" cabeças por cauda {cabecas_por_cauda:.2f}; critério de Bordes et al., limiar 1,5)")
        print(f"      com a aresta inversa: {pct(com_inversa, len(pares)):.1f}%"
              f" | origem marcada como Negation: {pct(origem_negacao, len(pares)):.1f}%")


def mostrar_composicao(arestas):
    print("\n4. Composição: caminhos a -> b -> c formados por associated_with")
    print("   [texto: 23.661 caminhos, 236 (1,0%) com a aresta direta a -> c]")
    sucessores = collections.defaultdict(set)
    for o, d, t in arestas:
        if t == "associated_with":
            sucessores[o].add(d)
    finais = [(a, c) for a, bs in sucessores.items() for b in bs for c in sucessores.get(b, ()) if c != a]
    fechados = sum(c in sucessores[a] for a, c in finais)
    print(f"   caminhos: {len(finais)} | com aresta direta: {fechados} ({pct(fechados, len(finais)):.1f}%)")


def mostrar_negacoes(arestas):
    print("\n5. Quantos conceitos diferentes cada expressão de negação nega")
    print("   [texto: SEM 351, NEGA 211, NÃO 115]")
    negados = collections.defaultdict(set)
    for o, d, t in arestas:
        if t == "negation_of":
            negados[texto_de(o)].add(d)
    print(f"   expressões de negação distintas: {len(negados)}")
    for expressao, conceitos in sorted(negados.items(), key=lambda kv: -len(kv[1]))[:3]:
        print(f"   {expressao}: {len(conceitos)}")


def mostrar_exemplos(ocorrencias):
    print("\n6. Exemplos de triplas usados no texto (vezes em que aparecem no corpus)")
    print("   [texto: LIMPO->CURATIVO 31; PUPILAS->FOTORREAGENTES 19; SEM->QUEIXAS 56;")
    print("    NEGA->TABAGISMO 19; SEM->EDEMA 25; OSTEOMIELITE->NÃO ESPECIFICADA 1]")
    for exemplo in EXEMPLOS:
        vezes = sorted((c for (o, d, t), c in ocorrencias.items() if (texto_de(o), t, texto_de(d)) == exemplo),
                       reverse=True)
        print(f"   ({', '.join(exemplo)}): {vezes}"
              "  (mais de um valor = o mesmo texto anotado com categorias diferentes)")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    n_notas, ocorrencias, tag_de, por_tipo_no_xml = ler_corpus()
    arestas = list(ocorrencias)
    print(f"Arquivos XML lidos: {n_notas}  [texto: 998]\n")
    mostrar_totais(por_tipo_no_xml, arestas)
    mostrar_cardinalidade(arestas, tag_de)
    mostrar_composicao(arestas)
    mostrar_negacoes(arestas)
    mostrar_exemplos(ocorrencias)

    print("\n7. Quantas vezes cada aresta aparece no corpus  [texto: 89,8% aparecem uma única vez]")
    uma_vez = sum(c == 1 for c in ocorrencias.values())
    print(f"   uma única vez: {uma_vez} de {len(arestas)} ({pct(uma_vez, len(arestas)):.1f}%)"
          f" | máximo: {max(ocorrencias.values())}")


if __name__ == "__main__":
    main()
