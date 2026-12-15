"""
Como os tipos semânticos do SemClinBr viram 85 categorias e 10 grupos.

As categorias (tipo principal da anotação) são usadas nas análises de agrupamento. Os grupos, no grafo extraído do texto;
o dicionário vem de experimentos/05b_piloto_com_categorias.py.

Uso: python analises/categorias.py
"""
import ast
import collections
import os
import sys

from corpus import RAIZ, categoria, ler_notas, triplas


def dicionario_dos_grupos():
    """TIPOS_DO_GRUPO, lido do arquivo do experimento para não manter duas cópias."""
    caminho = os.path.join(RAIZ, "experimentos", "05b_piloto_com_categorias.py")
    with open(caminho, encoding="utf-8") as f:
        corpo = ast.parse(f.read()).body
    for no in corpo:
        if isinstance(no, ast.Assign) and getattr(no.targets[0], "id", "") == "TIPOS_DO_GRUPO":
            return ast.literal_eval(no.value)
    raise SystemExit(f"TIPOS_DO_GRUPO não encontrado em {caminho}")


def n(x):
    return f"{x:,}".replace(",", ".")


def pct(parte, total):
    return f"{100 * parte / total:.1f}%".replace(".", ",")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    grupos = dicionario_dos_grupos()
    grupo_do_tipo = {t: g for g, ts in grupos.items() for t in ts}

    tags, n_notas = collections.Counter(), 0
    for _, anotacoes, _ in ler_notas():
        n_notas += 1
        tags.update(tag for _, tag in anotacoes.values())
    arestas = triplas()
    total = sum(tags.values())

    por_tipo, por_grupo = collections.Counter(), collections.Counter()
    for tag, q in tags.items():
        tipos = {t for t in tag.split("|") if t != "Abbreviation"}
        por_tipo.update(dict.fromkeys(tipos, q))
        dela = {grupo_do_tipo[t] for t in tipos}
        por_grupo[next((g for g in grupos if g in dela), "sem grupo")] += q
    categorias = {categoria(t) for t in tags}
    com_relacao = {e for o, _, d in arestas for e in (o, d)}

    print(f"Notas: {n_notas}; anotações: {n(total)}")
    print("\n1. Tipos e categorias  [texto: 922 combinações; 88 tipos; 85 categorias, 84 nos grupos e 77 nas 7.961 entidades]")
    print(f"   combinações de tipos no XML: {len(tags)}")
    print(f"   tipos semânticos, com Negation e sem Abbreviation: {len(por_tipo)}")
    print(f"   categorias: {len(categorias)}; em algum dos grupos: {len(categorias & set(grupo_do_tipo))}")
    print(f"   entidades com alguma relação: {n(len(com_relacao))};"
          f" categorias entre elas: {len({categoria(e.split('|', 1)[1]) for e in com_relacao})}")

    print("\n2. Tabela dos grupos")
    print(f"   {'grupo':15s}{'tipos':>6s}{'anotações':>11s}{'%':>8s}   tipos mais frequentes")
    for g, ts in grupos.items():
        ordenados = sorted(ts, key=lambda t: -por_tipo[t])
        print(f"   {g:15s}{len(ts):6d}{n(por_grupo[g]):>11s}{pct(por_grupo[g], total):>8s}   " + "; ".join(ordenados[:3]))
    print(f"   {'sem grupo':15s}{'':6s}{n(por_grupo['sem grupo']):>11s}{pct(por_grupo['sem grupo'], total):>8s}"
          "   só Abbreviation")

    print("\n3. Arestas que ligam entidades da mesma categoria")
    print("   [texto: 6,5% no total; 7,2% em associated_with; nenhuma em negation_of]")
    mesma_total = 0
    for tipo in ("associated_with", "negation_of"):
        do_tipo = [(o, d) for o, t, d in arestas if t == tipo]
        mesma = sum(categoria(o.split("|", 1)[1]) == categoria(d.split("|", 1)[1]) for o, d in do_tipo)
        mesma_total += mesma
        print(f"   {tipo}: {mesma} de {len(do_tipo)} ({pct(mesma, len(do_tipo))})")
    print(f"   total: {mesma_total} de {len(arestas)} ({pct(mesma_total, len(arestas))})")


if __name__ == "__main__":
    main()
