"""
Experimento 8b: dois prontuários fora do treino passam pelo fluxo inteiro.

O BioBERTpt marca os conceitos, o qwen3.5:27b propõe as ligações e o melhor modelo do experimento 8, treinado com todas
as anotações, decide: entram no grafo as ligações com nota acima da mediana das avaliáveis, e as outras vão para
revisão.

Saídas: results/experimento8/fluxo/

Uso:
    python experimentos/08b_prontuarios_novos.py treinar                                # ambiente conda
    python experimentos/08b_prontuarios_novos.py marcar data/raw/teste/8907.xml data/raw/teste/8908.xml
    python experimentos/08b_prontuarios_novos.py ligar                                  # com o Ollama rodando
    python experimentos/08b_prontuarios_novos.py decidir                                # ambiente conda
"""
import argparse
import glob
import os
import statistics
import sys
import time

from comum import RAIZ, carregar, ler_json, relativo, salvar_json

PASTA = os.path.join(RAIZ, "results", "experimento8", "fluxo")
MODELO, MAPAS = os.path.join(PASTA, "modelo_final.pt"), os.path.join(PASTA, "modelo_final_mapas.json")
RESUMO = os.path.join(PASTA, "resumo.json")
TECNICAS = ("TransE", "ComplEx", "RotatE")


def prontuarios():
    """Os arquivos dos prontuários já marcados."""
    return sorted(c for c in glob.glob(os.path.join(PASTA, "*.json")) if c not in (RESUMO, MAPAS))


def treinar():
    """O modelo final com todas as anotações, e o corte de nota vindo do experimento 8."""
    import torch

    atualizacao = carregar("08_atualizacao_do_grafo.py")
    sugestao = atualizacao.sugestao
    resultados = ler_json(atualizacao.SAIDA_JSON)["tecnicas"]
    tecnica = max(TECNICAS, key=lambda t: resultados[t]["auc"])
    base, por_tecnica = atualizacao.carregar_resultados(atualizacao.PASTA)
    corte = statistics.median(v for a, n in base.items() for l, v in zip(n["links"], por_tecnica[tecnica][a]["links"])
                              if l["grupo"] == "avaliavel")

    triplas = set().union(*sugestao.triplas_das_anotacoes(sugestao.ler_notas()).values())
    modelo, fabrica, info = sugestao.treinar_kge(triplas, atualizacao.BASES["anotacoes"]["grafo"], tecnica, 0,
                                                 sugestao.retreino.MAX_EPOCAS)
    salvar_json({"tecnica": tecnica, "corte": corte, "ligacoes": len(triplas), "entidades": fabrica.entity_to_id,
                 "relacoes": fabrica.relation_to_id, "triplas": sorted(triplas), "info": info}, MAPAS)
    torch.save(modelo, MODELO)
    print(f"{tecnica} treinado com {len(triplas)} ligações; corte de nota {corte:.4f}")


def marcar(arquivos):
    """Conceitos de cada prontuário, com o BioBERTpt. Grava também o texto, que a parte ligar precisa."""
    sugestao = carregar("07_sugestao_de_diagnosticos.py")
    for arquivo in arquivos:
        texto, xml = sugestao.ler_texto(arquivo), arquivo.endswith(".xml")
        spans = sugestao.marcar_conceitos(texto)
        lista, nome = sugestao.ner.lista_de_conceitos(texto, spans), os.path.basename(arquivo)
        salvar_json({"arquivo": nome, "caminho": arquivo, "xml": xml, "texto": texto,
                     "texto_do_pedido": sugestao.piloto.ler_nota(arquivo)["texto"] if xml else texto,
                     "spans": spans, "lista": lista}, os.path.join(PASTA, f"{os.path.splitext(nome)[0]}.json"))
        print(f"{nome}: {len(lista)} conceitos marcados")


def ligar(host):
    """As ligações propostas pelo qwen3.5:27b, com o pedido do 5g. Só usa a biblioteca padrão."""
    g5 = carregar("05g_grafo_do_texto_27b.py")
    modelo = g5.bancada.Modelo(g5.MODELO, host)
    modelo.carregar()
    for caminho in prontuarios():
        dados = ler_json(caminho)
        if "relacoes" in dados:
            continue
        n = {"arquivo": dados["arquivo"], "texto": dados["texto"], "spans": [tuple(s) for s in dados["spans"]],
             "lista": dados["lista"], "nota": {"texto": dados["texto_do_pedido"]}}
        comeco = time.time()
        registro = g5.bancada.ligar_nota(n, modelo, g5.COM_EXEMPLOS)
        dados.update(relacoes=registro["relacoes"], cortada=registro["cortada"],
                     segundos=round(time.time() - comeco, 1))
        salvar_json(dados, caminho)
        print(f"{dados['arquivo']}: {len(dados['relacoes'])} ligações em {dados['segundos']} s")


class Decisor:
    """O modelo final, que decide o destino de cada ligação proposta."""

    def __init__(self):
        import torch

        self.exp8 = carregar("08_atualizacao_do_grafo.py")
        self.mapas = ler_json(MAPAS)
        self.inicial = self.exp8.GrafoInicial(self.mapas["triplas"])
        self.nota = self.exp8.nota_kge(torch.load(MODELO, weights_only=False), self.mapas["entidades"],
                                       self.mapas["relacoes"])

    def propostas(self, dados):
        """As ligações propostas, sem as que tocam valores ou tempos."""
        conceitos = {self.exp8.piloto.normalizar(c["texto"]): c["categoria"] for c in dados["lista"]}
        triplas, _, _ = self.exp8.grafo.triplas_da_nota(dados["relacoes"], conceitos)
        return sorted(filter(self.exp8.g5.sem_literais, triplas))

    def destino(self, o, relacao, d):
        """O grupo da ligação e, se o modelo a julgou, a nota que deu."""
        grupo = self.inicial.grupo(o, d)
        if grupo != "avaliavel":
            return "já estava no grafo" if grupo == "ja no grafo" else "tem conceito novo", None
        valor = self.nota(o, d, self.exp8.tipo_no_grafo(relacao, "anotacoes"))
        return "entra no grafo" if valor >= self.mapas["corte"] else "vai para revisão", valor

    def decidir(self, dados):
        """As ligações de cada grupo, já descritas, e quantas delas batem com as anotações."""
        gabarito = self.exp8.pares_anotados(dados["caminho"]) if dados["xml"] else []
        grupos = {"entra no grafo": [], "vai para revisão": [], "já estava no grafo": [], "tem conceito novo": []}
        batem = dict.fromkeys(grupos, 0)
        for o_chave, relacao, d_chave in self.propostas(dados):
            o, d = self.exp8.texto_da(o_chave), self.exp8.texto_da(d_chave)
            grupo, valor = self.destino(o, relacao, d)
            certa = bool(self.exp8.combina(o, d, gabarito))
            batem[grupo] += certa
            grupos[grupo].append(f"  {o} --{relacao}--> {d}" + (f"  (nota {valor:.2f})" if valor is not None else "")
                                 + ("  [bate com as anotações]" if certa else ""))
        return grupos, batem, len(gabarito)


def escrever_decisoes(dados, mapas, grupos, caminho):
    total = sum(map(len, grupos.values()))
    linhas = [f"Prontuário: {dados['arquivo']}", f"Conceitos marcados pelo BioBERTpt: {len(dados['lista'])}",
              f"Ligações propostas pela LLM: {total} ({dados['segundos']} s)",
              f"Modelo: {mapas['tecnica']}, treinado com {mapas['ligacoes']} ligações;"
              f" corte de nota {mapas['corte']:.2f}"]
    for g, itens in grupos.items():
        linhas += ["", f"== {g.capitalize()}: {len(itens)}", *(itens or ["  (nenhuma)"])]
    with open(caminho, "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")


def decidir():
    """O que entra no grafo, o que vai para revisão e o que tem conceito novo, para cada prontuário."""
    decisor = Decisor()
    resumo = {"tecnica": decisor.mapas["tecnica"], "corte": decisor.mapas["corte"], "prontuarios": {}}
    for caminho in prontuarios():
        dados = ler_json(caminho)
        grupos, batem, anotadas = decisor.decidir(dados)
        total, xml = sum(map(len, grupos.values())), dados["xml"]
        escrever_decisoes(dados, decisor.mapas, grupos, f"{os.path.splitext(caminho)[0]}_decisoes.txt")
        resumo["prontuarios"][dados["arquivo"]] = {
            "conceitos": len(dados["lista"]), "ligacoes": total, "segundos_da_llm": dados["segundos"],
            "anotadas": anotadas if xml else None,
            "grupos": {g: {"ligacoes": len(i), "batem": batem[g] if xml else None} for g, i in grupos.items()}}
        print(f"{dados['arquivo']}: " + "; ".join(f"{g}: {len(i)}" for g, i in grupos.items())
              + (f" | batem com as anotações: {sum(batem.values())} de {total}" if xml else ""))
    salvar_json(resumo, RESUMO)
    print(f"Decisões em {relativo(PASTA)}")


def main():
    argumentos = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    partes = argumentos.add_subparsers(dest="parte", required=True)
    partes.add_parser("treinar", help="treina o modelo final e calcula o corte de nota (WSL)")
    m = partes.add_parser("marcar", help="marca os conceitos dos prontuários (WSL)")
    m.add_argument("arquivos", nargs="+", help="prontuários em .xml ou .txt")
    l = partes.add_parser("ligar", help="manda os prontuários ao qwen3.5:27b (Windows)")
    l.add_argument("--host", default="http://localhost:11434", help="endereço do Ollama")
    partes.add_parser("decidir", help="decide o que entra no grafo (WSL)")
    args = argumentos.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    if args.parte == "treinar":
        treinar()
    elif args.parte == "marcar":
        marcar(args.arquivos)
    elif args.parte == "ligar":
        ligar(args.host)
    else:
        decidir()


if __name__ == "__main__":
    main()
