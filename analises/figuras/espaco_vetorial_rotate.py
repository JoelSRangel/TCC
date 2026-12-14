"""
Figura do espaço vetorial do RotatE: projeção PCA dos vetores das entidades, com as 5 categorias
semânticas mais frequentes em cores. O código comum e os detalhes estão em espaco_vetorial.py.

Uso, no ambiente conda do projeto (no WSL):
    conda activate tcc_graphs
    cd /mnt/d/TCC
    python analises/figuras/espaco_vetorial_rotate.py               # execução 0
    python analises/figuras/espaco_vetorial_rotate.py --semente 2   # outra execução (0 a 4)
Saída nesta pasta: espaco_vetorial_rotate.pdf e espaco_vetorial_rotate.png
"""
from espaco_vetorial import desenhar

if __name__ == "__main__":
    desenhar("RotatE")
