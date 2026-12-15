"""
Experimento 1c: referência de popularidade para a predição de links.

Ordena as entidades pelo número de vezes que ocuparam aquela posição, naquela relação, no treino
(MarginalDistributionBaseline, do PyKEEN). Usa a divisão e a avaliação do experimento 1 e não tem sementes.

Saída: results/experimento1c_popularidade.json

Uso (ambiente conda): python experimentos/01c_referencia_popularidade.py
"""
import os

import pykeen
import torch
from pykeen.models import MarginalDistributionBaseline
from pykeen.triples import TriplesFactory

from comum import RAIZ, carregar, ler_json, preparar_terminal, relativo, salvar_json

SAIDA_JSON = os.path.join(RAIZ, "results", "experimento1c_popularidade.json")
RESULTADOS_TREINADOS = os.path.join(RAIZ, "results", "experimento1_ampliado_resultados.json")

# Leitura das triplas, divisão e avaliação: as mesmas funções do experimento 1
retreino = carregar("01_retreino_kge.py")

REFERENCIAS = {"popularidade": dict(entity_margin=False, relation_margin=True)}


def linha(nome, m):
    return (f"   {nome:22s} MRR {m['MRR']:.4f} | Hits@1 {m['Hits@1']:.4f} | Hits@10 {m['Hits@10']:.4f}"
            f" | AMRI {m['AMRI']:.4f}")


def avaliar_referencias(treino, validacao, teste):
    """Cada referência de REFERENCIAS no teste, avaliada como os modelos do experimento 1."""
    resultados = {}
    for nome, parametros in REFERENCIAS.items():
        modelo = MarginalDistributionBaseline(triples_factory=treino, **parametros)
        # O avaliador do PyKEEN 1.11 descobre o dispositivo pelos parâmetros ou buffers do modelo,
        # e as referências não têm nenhum: um buffer vazio resolve, sem mudar os escores.
        modelo.register_buffer("dispositivo", torch.empty(0))
        total, por_relacao = retreino.avaliar_teste(modelo, treino, validacao, teste)
        resultados[nome] = {"teste": total, "teste_por_relacao": por_relacao}
    return resultados


def ler_treinados():
    """O resumo dos modelos do experimento 1, se ele já foi rodado."""
    return ler_json(RESULTADOS_TREINADOS)["resumo"] if os.path.isfile(RESULTADOS_TREINADOS) else {}


def imprimir_por_relacao(resultados, treinados):
    print("\n== Por tipo de relação e lado (MRR ao prever a origem | ao prever o destino)")
    for relacao in sorted(resultados["popularidade"]["teste_por_relacao"]):
        triplas = resultados["popularidade"]["teste_por_relacao"][relacao]["triplas"]
        print(f"   {relacao} ({triplas} triplas no teste)")
        for nome, r in resultados.items():
            m = r["teste_por_relacao"][relacao]
            print(f"      {nome:22s} MRR {m['MRR']:.4f}"
                  f" (origem {m['MRR_origem']:.4f} | destino {m['MRR_destino']:.4f})")
        for rotulo, r in treinados.items():
            m = r["teste_por_relacao"][relacao]
            print(f"      {rotulo + ' (média)':22s} MRR {m['MRR']['media']:.4f}"
                  f" (origem {m['MRR_origem']['media']:.4f} | destino {m['MRR_destino']['media']:.4f})")


def main():
    preparar_terminal()
    fabrica = TriplesFactory.from_labeled_triples(triples=retreino.ler_triplas(retreino.PASTA_XML))
    treino, validacao, teste = fabrica.split(list(retreino.DIVISAO), random_state=retreino.SEMENTE_DIVISAO)
    print(f"PyKEEN {pykeen.get_version()} | {treino.num_triples} treino, {validacao.num_triples} validação,"
          f" {teste.num_triples} teste | entidades: {treino.num_entities}")

    acaso = retreino.referencia_ao_acaso(treino.num_entities)
    resultados = avaliar_referencias(treino, validacao, teste)
    salvar_json({"referencias": REFERENCIAS, "referencia_ao_acaso": acaso, "resultados": resultados}, SAIDA_JSON)

    print("\n== Teste, todas as triplas")
    print(linha("acaso", acaso))
    for nome, r in resultados.items():
        print(linha(nome, r["teste"]))
    treinados = ler_treinados()
    for rotulo, r in treinados.items():
        print(linha(f"{rotulo} (média)", {m: r["teste"][m]["media"] for m in retreino.METRICAS}))
    imprimir_por_relacao(resultados, treinados)
    print(f"\nResultados em {relativo(SAIDA_JSON)}")


if __name__ == "__main__":
    main()
