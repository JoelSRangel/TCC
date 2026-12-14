"""
Figura do grafo extraído do texto das notas, versão completa: o BioBERTpt marcou os conceitos e a LLM qwen3.5:27b,
executada no computador do autor, ligou-os em cinco tipos de relação. O desenho é o mesmo da figura do grafo das
anotações (grafo_unificado.py): as entidades com pelo menos uma relação, o maior componente conexo em azul e os
outros componentes em cinza, num anel em volta dele.

As triplas vêm de results/experimento5g/prontas/grafo_completo.tsv, o mesmo arquivo da tabela de estrutura do texto
(analises/tabelas_do_texto.py parte3). No terminal aparecem só contagens e os nomes dos tipos de relação.

Precisa do networkx e do matplotlib, então roda no ambiente conda do projeto (no WSL):
    conda activate tcc_graphs
    cd /mnt/d/TCC
    python analises/figuras/grafo_extraido.py
Na primeira vez leva uns 13 minutos. As posições ficam guardadas em results/, e as execuções seguintes levam
segundos; --refazer calcula tudo de novo.
Saída nesta pasta: grafo_extraido.png e grafo_extraido.pdf
"""
import collections
import os
import sys

from grafo_unificado import RAIZ, br, gerar_figura

ARQUIVO = os.path.join(RAIZ, "results", "experimento5g", "prontas", "grafo_completo.tsv")
POSICOES = os.path.join(RAIZ, "results", "grafo_extraido_posicoes.npz")


def triplas_do_tsv():
    """As triplas (origem, tipo, destino) do grafo extraído, como em tabelas_do_texto.py."""
    with open(ARQUIVO, encoding="utf-8") as f:
        return {tuple(linha.rstrip("\r\n").split("\t")) for linha in f if linha.strip()}


def main():
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    if not os.path.exists(ARQUIVO):
        sys.exit(f"Não encontrei {os.path.relpath(ARQUIVO, RAIZ)}. Rode antes o experimento 5g.")
    triplas = triplas_do_tsv()
    tipos = collections.Counter(tipo for _, tipo, _ in triplas)
    print("Tipos de relação: " + "; ".join(f"{tipo} {br(n)}" for tipo, n in tipos.most_common()))
    gerar_figura(triplas, "grafo_extraido", POSICOES)


if __name__ == "__main__":
    main()
