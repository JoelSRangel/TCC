"""
Relações do SemClinBr: tipos, direção, cardinalidade, composição e exemplos citados no texto.

Uso: python analises/relacoes.py
"""
import collections
import sys

from corpus import ler_notas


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


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    n_notas, ocorrencias, tag_de, por_tipo_no_xml = ler_corpus()
    arestas = list(ocorrencias)
    total = len(arestas)

    print(f"Arquivos XML lidos: {n_notas}  [texto: 998]\n")

    print("1. Ocorrências de cada tipo de relação nos XMLs  [texto: 9.825 e 1.600]")
    for tipo, c in por_tipo_no_xml.most_common():
        print(f"   {tipo}: {c}")

    print(f"\n2. Arestas do grafo unificado: {total}  [texto: 9.253]")
    for tipo in ("associated_with", "negation_of"):
        n = sum(1 for (_, _, t) in arestas if t == tipo)
        print(f"   {tipo}: {n} ({pct(n, total):.1f}%)")
    print("   [texto: 8.365 (90,4%) e 888 (9,6%)]")

    print("\n3. Cardinalidade, direção e arestas inversas, por tipo de relação")
    print("   [texto: associated_with N-para-N, 7,4% com inversa; negation_of 1-para-N,")
    print("    3,6% com inversa e 96% partindo de uma expressão de negação]")
    for tipo in ("associated_with", "negation_of"):
        pares = [(o, d) for (o, d, t) in arestas if t == tipo]
        caudas, cabecas = collections.defaultdict(set), collections.defaultdict(set)
        for o, d in pares:
            caudas[o].add(d)
            cabecas[d].add(o)
        tph = sum(len(v) for v in caudas.values()) / len(caudas)
        hpt = sum(len(v) for v in cabecas.values()) / len(cabecas)
        classe = ("1" if hpt < 1.5 else "N") + "-para-" + ("1" if tph < 1.5 else "N")
        conjunto = set(pares)
        com_inversa = sum((d, o) in conjunto for o, d in pares)
        origem_negacao = sum("Negation" in (tag_de[o] or "") for o, d in pares)
        print(f"   {tipo}: {classe} (caudas por cabeça {tph:.2f}; cabeças por cauda {hpt:.2f};"
              f" critério de Bordes et al., limiar 1,5)")
        print(f"      com a aresta inversa: {pct(com_inversa, len(pares)):.1f}%"
              f" | origem marcada como Negation: {pct(origem_negacao, len(pares)):.1f}%")

    print("\n4. Composição: caminhos a -> b -> c formados por associated_with")
    print("   [texto: 23.661 caminhos, 236 (1,0%) com a aresta direta a -> c]")
    sucessores = collections.defaultdict(set)
    for o, d, t in arestas:
        if t == "associated_with":
            sucessores[o].add(d)
    caminhos = fechados = 0
    for a, bs in sucessores.items():
        for b in bs:
            for c in sucessores.get(b, ()):
                if c != a:
                    caminhos += 1
                    fechados += c in bs
    print(f"   caminhos: {caminhos} | com aresta direta: {fechados} ({pct(fechados, caminhos):.1f}%)")

    print("\n5. Quantos conceitos diferentes cada expressão de negação nega")
    print("   [texto: SEM 351, NEGA 211, NÃO 115]")
    negados = collections.defaultdict(set)
    for (o, d, t) in arestas:
        if t == "negation_of":
            negados[texto_de(o)].add(d)
    print(f"   expressões de negação distintas: {len(negados)}")
    for expressao, conceitos in sorted(negados.items(), key=lambda kv: -len(kv[1]))[:3]:
        print(f"   {expressao}: {len(conceitos)}")

    print("\n6. Exemplos de triplas usados no texto (vezes em que aparecem no corpus)")
    print("   [texto: LIMPO->CURATIVO 31; PUPILAS->FOTORREAGENTES 19; SEM->QUEIXAS 56;")
    print("    NEGA->TABAGISMO 19; SEM->EDEMA 25; OSTEOMIELITE->NÃO ESPECIFICADA 1]")
    exemplos = [("LIMPO", "associated_with", "CURATIVO"),
                ("PUPILAS", "associated_with", "FOTORREAGENTES"),
                ("SEM", "negation_of", "QUEIXAS"),
                ("NEGA", "negation_of", "TABAGISMO"),
                ("SEM", "negation_of", "EDEMA"),
                ("OSTEOMIELITE", "negation_of", "NÃO ESPECIFICADA")]
    for origem, tipo, destino in exemplos:
        encontrados = sorted((c for (o, d, t), c in ocorrencias.items()
                              if t == tipo and texto_de(o) == origem and texto_de(d) == destino),
                             reverse=True)
        print(f"   ({origem}, {tipo}, {destino}): {encontrados}"
              "  (mais de um valor = o mesmo texto anotado com categorias diferentes)")

    print("\n7. Quantas vezes cada aresta aparece no corpus  [texto: 89,8% aparecem uma única vez]")
    uma_vez = sum(1 for c in ocorrencias.values() if c == 1)
    print(f"   uma única vez: {uma_vez} de {total} ({pct(uma_vez, total):.1f}%)"
          f" | máximo: {max(ocorrencias.values())}")


if __name__ == "__main__":
    main()
