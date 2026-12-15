"""
Experimento 1b: o ComplEx sem a regularização padrão do PyKEEN.

Repete o protocolo do experimento 1 com sete configurações sem regularização, inclusive o treino que compara cada par
(origem, relação) com todas as entidades (LCWA, com perda BCE).

Saídas: results/experimento1b_complex.json e results/experimento1b_vetores/

Uso (ambiente conda): python experimentos/01b_complex.py
"""
import argparse
import os
import time

import pykeen
import torch
from pykeen.pipeline import pipeline
from pykeen.triples import TriplesFactory

from comum import RAIZ, carregar, preparar_terminal, relativo, salvar_json

# Triplas, divisão, parada antecipada e avaliação: as do experimento 1
retreino = carregar("01_retreino_kge.py")

SAIDA_JSON = os.path.join(RAIZ, "results", "experimento1b_complex.json")
PASTA_VETORES = os.path.join(RAIZ, "results", "experimento1b_vetores")
DIMENSAO, MAX_EPOCAS = 64, 300
SEMENTE_SELECAO, SEMENTES_FINAIS = 0, (0, 1, 2, 3, 4)

CONFIGURACOES = [
    {"laco": "slcwa", "perda": "softplus", "negativos": 1, "taxa": 0.001},
    {"laco": "slcwa", "perda": "softplus", "negativos": 16, "taxa": 0.001},
    {"laco": "slcwa", "perda": "marginranking", "negativos": 1, "taxa": 0.001},
    {"laco": "slcwa", "perda": "marginranking", "negativos": 16, "taxa": 0.001},
    {"laco": "slcwa", "perda": "softplus", "negativos": 16, "taxa": 0.01},
    {"laco": "lcwa", "perda": "bcewithlogits", "negativos": None, "taxa": 0.001},
    {"laco": "lcwa", "perda": "bcewithlogits", "negativos": None, "taxa": 0.01},
]


def descricao(c):
    if c["laco"] == "lcwa":
        return f"LCWA, BCE, taxa {c['taxa']}"
    return f"sLCWA, {c['perda']}, {c['negativos']} neg., taxa {c['taxa']}"


def treinar(c, semente, treino, validacao):
    inicio = time.time()
    extra = dict(loss=c["perda"], training_loop=c["laco"])
    if c["laco"] == "slcwa":
        extra.update(negative_sampler="basic", negative_sampler_kwargs=dict(num_negs_per_pos=c["negativos"]))
    resultado = pipeline(
        training=treino, validation=validacao, testing=validacao,
        model="ComplEx", model_kwargs=dict(embedding_dim=DIMENSAO, regularizer=None),
        optimizer_kwargs=dict(lr=c["taxa"]),
        training_kwargs=dict(num_epochs=MAX_EPOCAS, batch_size=retreino.LOTE, use_tqdm=False),
        stopper="early", stopper_kwargs=dict(retreino.PARADA),
        evaluation_kwargs=dict(batch_size=retreino.LOTE, use_tqdm=False),
        random_seed=semente, device="cpu", **extra,
    )
    parada = resultado.stopper
    caminho = getattr(parada, "best_model_path", None)
    if caminho is not None and caminho.is_file():
        # chegou ao máximo de épocas sem parar: recarrega os pesos da melhor época
        resultado.model.load_state_dict(torch.load(caminho, weights_only=False))
        caminho.unlink()
    regularizacao = [type(r.regularizer).__name__ if r.regularizer is not None else None
                     for r in resultado.model.entity_representations]
    info = {"epocas_treinadas": len(resultado.losses), "melhor_epoca": parada.best_epoch,
            "mrr_validacao": None if parada.best_metric is None else float(parada.best_metric),
            "regularizacao": regularizacao, "segundos": round(time.time() - inicio, 1)}
    return resultado.model, info


def sem_os_lados(medidas):
    """Só as métricas dos dois lados juntos (e o número de triplas, por relação)."""
    return {k: v for k, v in medidas.items() if k in retreino.METRICAS or k == "triplas"}


def selecionar(treino, validacao, dados):
    """A configuração de maior MRR na validação, ou None se nenhuma terminou."""
    print(f"\n== Seleção, sem regularização (semente {SEMENTE_SELECAO})")
    acaso, candidatos = dados["mrr_ao_acaso"], []
    for c in CONFIGURACOES:
        registro = dict(c)
        try:
            _, info = treinar(c, SEMENTE_SELECAO, treino, validacao)
            registro.update(info)
            candidatos.append(registro)
            print(f"   {descricao(c):38s} MRR validação {info['mrr_validacao']:.4f}"
                  f" ({info['mrr_validacao'] / acaso:.1f} vezes o acaso; melhor época {info['melhor_epoca']},"
                  f" {info['segundos']} s; regularização: {info['regularizacao']})")
        except Exception as erro:  # uma falha não pode perder as horas de treino já gravadas
            registro["erro"] = repr(erro)
            print(f"   {descricao(c):38s} FALHOU ({erro})")
        dados["selecao"].append(registro)
        salvar_json(dados, SAIDA_JSON)
    if not candidatos:
        return None
    escolhida = max(candidatos, key=lambda r: r["mrr_validacao"])
    c = {k: escolhida[k] for k in ("laco", "perda", "negativos", "taxa")}
    print(f"   escolhida: {descricao(c)}")
    return c


def avaliar_sementes(c, treino, validacao, teste, dados):
    """As execuções da configuração escolhida que terminaram, avaliadas no teste."""
    print(f"\n== Avaliação final no teste (sementes {list(SEMENTES_FINAIS)})")
    execucoes = []
    for semente in SEMENTES_FINAIS:
        registro = dict(c, semente=semente)
        try:
            modelo, info = treinar(c, semente, treino, validacao)
            total, por_relacao = retreino.avaliar_teste(modelo, treino, validacao, teste)
            vetores = retreino.salvar_vetores(modelo, treino, PASTA_VETORES, "ComplEx", semente)
            registro.update(info, teste=sem_os_lados(total),
                            teste_por_relacao={r: sem_os_lados(m) for r, m in por_relacao.items()}, vetores=vetores)
            execucoes.append(registro)
            print(f"   semente {semente}: MRR {total['MRR']:.4f} | Hits@10 {total['Hits@10']:.4f}"
                  f" | AMRI {total['AMRI']:.4f} (melhor época {info['melhor_epoca']}, {info['segundos']} s)")
        except Exception as erro:  # uma falha não pode perder as horas de treino já gravadas
            registro["erro"] = repr(erro)
            print(f"   semente {semente}: FALHOU ({erro})")
        dados["final"].append(registro)
        salvar_json(dados, SAIDA_JSON)
    return execucoes


def resumo(c, execucoes):
    relacoes = sorted(execucoes[0]["teste_por_relacao"])
    return {
        "configuracao": c, "execucoes_validas": len(execucoes),
        "teste": {m: retreino.resumir([e["teste"][m] for e in execucoes]) for m in retreino.METRICAS},
        "teste_por_relacao": {r: {m: retreino.resumir([e["teste_por_relacao"][r][m] for e in execucoes])
                                  for m in retreino.METRICAS} for r in relacoes},
    }


def main():
    argumentos = argparse.ArgumentParser()
    argumentos.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = argumentos.parse_args()
    preparar_terminal()
    torch.set_num_threads(args.threads)

    fabrica = TriplesFactory.from_labeled_triples(triples=retreino.ler_triplas(retreino.PASTA_XML))
    treino, validacao, teste = fabrica.split(list(retreino.DIVISAO), random_state=retreino.SEMENTE_DIVISAO)
    acaso = retreino.referencia_ao_acaso(treino.num_entities)["MRR"]
    print(f"PyKEEN {pykeen.get_version()} | {args.threads} núcleos | {treino.num_triples} treino,"
          f" {validacao.num_triples} validação, {teste.num_triples} teste | MRR ao acaso {acaso:.4f}")

    dados = {"configuracoes": CONFIGURACOES, "mrr_ao_acaso": acaso, "selecao": [], "final": [], "resumo": None}
    c = selecionar(treino, validacao, dados)
    if c is None:
        print("Nenhuma configuração terminou.")
        return
    execucoes = avaliar_sementes(c, treino, validacao, teste, dados)
    if execucoes:
        dados["resumo"] = resumo(c, execucoes)
        salvar_json(dados, SAIDA_JSON)
        t = dados["resumo"]["teste"]
        print(f"\n== Resumo no teste: MRR {t['MRR']['media']:.4f} ± {t['MRR']['desvio']:.4f}"
              f" ({t['MRR']['media'] / acaso:.1f} vezes o acaso) | Hits@10 {t['Hits@10']['media']:.4f}"
              f" | AMRI {t['AMRI']['media']:.4f} ± {t['AMRI']['desvio']:.4f}")
    print(f"Resultados em {relativo(SAIDA_JSON)}")


if __name__ == "__main__":
    main()
