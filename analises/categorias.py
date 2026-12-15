"""
Como os tipos semânticos do SemClinBr viram 85 categorias e 10 grupos.

As categorias (tipo principal da anotação) são usadas nas análises de agrupamento. Os grupos, no grafo extraído do
texto; o dicionário vem de experimentos/05b_piloto_com_categorias.py.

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


def categoria_da(entidade):
    return categoria(entidade.split("|", 1)[1])


def n(x):
    return f"{x:,}".replace(",", ".")


def pct(parte, total):
    return f"{100 * parte / total:.1f}%".replace(".", ",")


def contar(tags, grupos):
    """As anotações de cada tipo semântico e de cada grupo: o primeiro grupo, na ordem do dicionário, que tem um tipo da
    anotação. tags: {combinação de tipos no XML: anotações}."""
    grupo_do_tipo = {t: g for g, ts in grupos.items() for t in ts}
    por_tipo, por_grupo = collections.Counter(), collections.Counter()
    for tag, q in tags.items():
        tipos = {t for t in tag.split("|") if t != "Abbreviation"}
        por_tipo.update(dict.fromkeys(tipos, q))
        dela = {grupo_do_tipo[t] for t in tipos}
        por_grupo[next((g for g in grupos if g in dela), "sem grupo")] += q
    return por_tipo, por_grupo


def mostrar_grupos(grupos, por_tipo, por_grupo):
    total = sum(por_grupo.values())
    print("\n2. Tabela dos grupos")
    print(f"   {'grupo':15s}{'tipos':>6s}{'anotações':>11s}{'%':>8s}   tipos mais frequentes")
    for g, ts in grupos.items():
        mais_frequentes = sorted(ts, key=lambda t: -por_tipo[t])[:3]
        print(f"   {g:15s}{len(ts):6d}{n(por_grupo[g]):>11s}{pct(por_grupo[g], total):>8s}   "
              + "; ".join(mais_frequentes))
    print(f"   {'sem grupo':15s}{'':6s}{n(por_grupo['sem grupo']):>11s}{pct(por_grupo['sem grupo'], total):>8s}"
          "   só Abbreviation")


def mostrar_mesma_categoria(arestas):
    print("\n3. Arestas que ligam entidades da mesma categoria")
    print("   [texto: 6,5% no total; 7,2% em associated_with; nenhuma em negation_of]")
    iguais = [(tipo, categoria_da(o) == categoria_da(d)) for o, tipo, d in arestas]
    for tipo in ("associated_with", "negation_of"):
        do_tipo = [igual for t, igual in iguais if t == tipo]
        print(f"   {tipo}: {sum(do_tipo)} de {len(do_tipo)} ({pct(sum(do_tipo), len(do_tipo))})")
    total = sum(igual for _, igual in iguais)
    print(f"   total: {total} de {len(arestas)} ({pct(total, len(arestas))})")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    grupos, tags, n_notas = dicionario_dos_grupos(), collections.Counter(), 0
    for _, anotacoes, _ in ler_notas():
        n_notas += 1
        tags.update(tag for _, tag in anotacoes.values())
    arestas = triplas()
    por_tipo, por_grupo = contar(tags, grupos)
    categorias, dos_grupos = {categoria(t) for t in tags}, {t for ts in grupos.values() for t in ts}
    com_relacao = {e for o, _, d in arestas for e in (o, d)}

    print(f"Notas: {n_notas}; anotações: {n(sum(tags.values()))}")
    print("\n1. Tipos e categorias  [texto: 922 combinações; 88 tipos; 85 categorias, 84 nos grupos e 77 nas 7.961"
          " entidades]")
    print(f"   combinações de tipos no XML: {len(tags)}")
    print(f"   tipos semânticos, com Negation e sem Abbreviation: {len(por_tipo)}")
    print(f"   categorias: {len(categorias)}; em algum dos grupos: {len(categorias & dos_grupos)}")
    print(f"   entidades com alguma relação: {n(len(com_relacao))};"
          f" categorias entre elas: {len(set(map(categoria_da, com_relacao)))}")
    mostrar_grupos(grupos, por_tipo, por_grupo)
    mostrar_mesma_categoria(arestas)


if __name__ == "__main__":
    main()
