"""Leitura das anotações do SemClinBr, usada pelas outras análises."""
import glob
import os
import xml.etree.ElementTree as ET

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PASTA_XML = os.path.join(RAIZ, "data", "raw")
MARCADORES = {"Abbreviation", "Negation"}


def chave(texto, tag):
    """Identificador do conceito no grafo: texto em maiúsculas, sem espaços repetidos, e categoria do XML."""
    return " ".join((texto or "").strip().upper().split()) + "|" + str(tag)


def categoria(tag):
    """Tipo semântico principal: o primeiro que não é marcador de abreviação nem de negação."""
    tipos = list(dict.fromkeys(tag.split("|")))
    return next((t for t in tipos if t not in MARCADORES), tipos[0])


def ler_notas():
    """Para cada nota: o arquivo, {id: (conceito, tag)} e as relações (id da origem, tipo, id do destino)."""
    for arquivo in sorted(glob.glob(os.path.join(PASTA_XML, "*.xml"))):
        raiz = ET.parse(arquivo).getroot()
        anotacoes = {a.get("id"): (chave(a.get("text"), a.get("tag")), a.get("tag")) for a in raiz.iter("annotation")}
        relacoes = [(r.get("annotation1"), r.get("reltype"), r.get("annotation2")) for r in raiz.iter("rel")]
        yield arquivo, anotacoes, relacoes


def triplas():
    """Arestas distintas do grafo das anotações: (origem, tipo, destino)."""
    return {(anotacoes[o][0], tipo, anotacoes[d][0]) for _, anotacoes, relacoes in ler_notas()
            for o, tipo, d in relacoes if o in anotacoes and d in anotacoes}
