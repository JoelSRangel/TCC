"""
Experimento 1: treino de TransE, ComplEx e RotatE no grafo das anotações, com busca de configuração.

Divide as triplas em treino, validação e teste (80/10/10, semente 42), escolhe a configuração de cada modelo pelo MRR da
validação (semente 0) e avalia a escolhida no teste com as sementes 0 a 4. As triplas vêm direto dos XMLs.

Grades: basica (perda por margem ou softplus; 1 ou 16 negativos; taxa 0,001) e ampliada (mais a perda NSSA, 64
negativos, a taxa 0,01 e o TransE com 128 dimensões).

Saídas, com o prefixo experimento1 ou experimento1_ampliado:
    results/<prefixo>_resultados.json
    results/<prefixo>_vetores/*.npz

Uso (ambiente conda):
    python experimentos/01_retreino_kge.py --grade ampliada
    python experimentos/01_retreino_kge.py --rapido    # testa o código e estima o tempo
"""
import argparse
import glob
import itertools
import json
import os
import platform
import statistics
import time
import xml.etree.ElementTree as ET

import numpy as np
import pykeen
import torch
from pykeen.evaluation import RankBasedEvaluator
from pykeen.pipeline import pipeline
from pykeen.triples import TriplesFactory

from comum import RAIZ, ler_json, preparar_terminal, relativo, salvar_json

PASTA_XML = os.path.join(RAIZ, "data", "raw")

GRADES = {
    "basica": {
        "modelos": [("TransE", "TransE", 64), ("ComplEx", "ComplEx", 64), ("RotatE", "RotatE", 64)],
        "perdas": ("marginranking", "softplus"),
        "negativos": (1, 16),
        "taxas": (0.001,),
        "prefixo": "experimento1",
    },
    "ampliada": {
        "modelos": [("TransE", "TransE", 64), ("TransE-128", "TransE", 128),
                    ("ComplEx", "ComplEx", 64), ("RotatE", "RotatE", 64)],
        "perdas": ("marginranking", "softplus", "nssa"),
        "negativos": (1, 16, 64),
        "taxas": (0.001, 0.01),
        "prefixo": "experimento1_ampliado",
    },
}
SEMENTE_SELECAO = 0
SEMENTES_FINAIS = (0, 1, 2, 3, 4)
DIVISAO, SEMENTE_DIVISAO = (0.8, 0.1, 0.1), 42
LOTE, MAX_EPOCAS = 256, 300
PARADA = dict(frequency=10, patience=3, relative_delta=0.01, metric="inverse_harmonic_mean_rank")
METRICAS = {"MRR": "inverse_harmonic_mean_rank", "Hits@1": "hits_at_1", "Hits@3": "hits_at_3",
            "Hits@10": "hits_at_10", "AMRI": "adjusted_arithmetic_mean_rank_index"}
LADOS = {"head": "origem", "tail": "destino"}
METRICAS_LADO = ("MRR", "Hits@10")
CHAVES_RESUMO = list(METRICAS) + [f"{m}_{nome}" for nome in LADOS.values() for m in METRICAS_LADO]


def chave(texto, tag):
    return " ".join((texto or "").strip().upper().split()) + "|" + str(tag)


def ler_triplas(pasta):
    """Triplas (origem, tipo, destino) distintas, como no grafo do Neo4j."""
    triplas = set()
    for arquivo in sorted(glob.glob(os.path.join(pasta, "*.xml"))):
        raiz = ET.parse(arquivo).getroot()
        local = {a.get("id"): chave(a.get("text"), a.get("tag")) for a in raiz.findall(".//annotation")}
        for rel in raiz.findall(".//rel"):
            origem = local.get(rel.get("annotation1"))
            destino = local.get(rel.get("annotation2"))
            if origem and destino:
                triplas.add((origem, rel.get("reltype"), destino))
    return np.array(sorted(triplas), dtype=str)


def metricas(resultado):
    """Métricas na variante 'realistic', casando a chave exata do PyKEEN."""
    plano = resultado.to_flat_dict()
    saida = {}
    for nome, metrica in METRICAS.items():
        valor = plano.get(f"both.realistic.{metrica}")
        saida[nome] = None if valor is None else float(valor)
    for lado, nome_lado in LADOS.items():
        for nome in METRICAS_LADO:
            valor = plano.get(f"{lado}.realistic.{METRICAS[nome]}")
            saida[f"{nome}_{nome_lado}"] = None if valor is None else float(valor)
    if saida["MRR"] is None:
        disponiveis = sorted(k for k in plano if k.startswith("both.realistic."))
        raise KeyError(f"métrica não encontrada; chaves disponíveis: {disponiveis}")
    return saida


def treinar(modelo, dimensao, config, semente, treino, validacao, max_epocas):
    """Treina com parada antecipada e devolve o modelo com os pesos da melhor época.
    config: {"perda", "negativos", "taxa"}."""
    inicio = time.time()
    resultado = pipeline(
        training=treino,
        validation=validacao,
        testing=validacao,  # a avaliação de teste é feita depois, com os pesos da melhor época
        model=modelo,
        model_kwargs=dict(embedding_dim=dimensao),
        loss=config["perda"],
        negative_sampler="basic",
        negative_sampler_kwargs=dict(num_negs_per_pos=config["negativos"]),
        optimizer_kwargs=dict(lr=config["taxa"]),
        training_kwargs=dict(num_epochs=max_epocas, batch_size=LOTE, use_tqdm=False),
        stopper="early",
        stopper_kwargs=dict(PARADA),
        evaluation_kwargs=dict(batch_size=LOTE, use_tqdm=False),
        random_seed=semente,
        device="cpu",
    )
    parada = resultado.stopper
    caminho = getattr(parada, "best_model_path", None)
    if caminho is not None and caminho.is_file():
        # chegou ao máximo de épocas sem parar: o PyKEEN não recarrega os pesos sozinho
        resultado.model.load_state_dict(torch.load(caminho, weights_only=False))
        caminho.unlink()
    info = {
        "epocas_treinadas": len(resultado.losses),
        "melhor_epoca": parada.best_epoch,
        "mrr_validacao": None if parada.best_metric is None else float(parada.best_metric),
        "segundos": round(time.time() - inicio, 1),
    }
    return resultado.model, info


def avaliar(modelo, triplas, filtros):
    avaliador = RankBasedEvaluator()  # filtrado
    resultado = avaliador.evaluate(model=modelo, mapped_triples=triplas, additional_filter_triples=filtros,
                                   batch_size=LOTE, use_tqdm=False)
    return metricas(resultado)


def avaliar_teste(modelo, treino, validacao, teste):
    filtros = [treino.mapped_triples, validacao.mapped_triples]
    total = avaliar(modelo, teste.mapped_triples, filtros)
    por_relacao = {}
    for relacao, indice in sorted(treino.relation_to_id.items()):
        subconjunto = teste.mapped_triples[teste.mapped_triples[:, 1] == indice]
        por_relacao[relacao] = {"triplas": int(len(subconjunto)), **avaliar(modelo, subconjunto, filtros)}
    return total, por_relacao


def salvar_vetores(modelo, treino, pasta, rotulo, semente):
    os.makedirs(pasta, exist_ok=True)
    vetores = modelo.entity_representations[0](indices=None).detach().cpu().numpy()
    rotulos = [None] * treino.num_entities
    for entidade, indice in treino.entity_to_id.items():
        rotulos[indice] = entidade
    caminho = os.path.join(pasta, f"{rotulo}_semente{semente}.npz")
    np.savez_compressed(caminho, ids=np.array(rotulos), vetores=vetores)
    return relativo(caminho)


def resumir(valores):
    validos = [v for v in valores if v is not None]
    if not validos:
        return None
    desvio = statistics.pstdev(validos) if len(validos) > 1 else 0.0
    return {"media": statistics.fmean(validos), "desvio": desvio, "n": len(validos)}


def referencia_ao_acaso(n):
    return {"MRR": sum(1 / k for k in range(1, n + 1)) / n,
            "Hits@1": 1 / n, "Hits@3": 3 / n, "Hits@10": 10 / n, "AMRI": 0.0}


def chave_execucao(registro):
    """Modelo, configuração e semente de uma execução (na seleção, a semente fica None)."""
    return tuple(registro.get(k) for k in ("modelo", "dimensao", "perda", "negativos", "taxa", "semente"))


def execucoes_salvas(dados, caminho):
    """As execuções sem erro já gravadas no JSON de uma rodada interrompida, se o protocolo for o mesmo."""
    if not os.path.isfile(caminho):
        return {}
    anterior = ler_json(caminho)
    for campo in ("grade", "versoes", "protocolo", "triplas"):
        if anterior.get(campo) != json.loads(json.dumps(dados[campo])):
            raise ValueError(f"o campo {campo} de {relativo(caminho)} é outro; não dá para retomar")
    return {chave_execucao(r): r for r in anterior["selecao"] + anterior["final"] if "erro" not in r}


def descricao(c):
    return f"{c['perda']:13s} {c['negativos']:2d} neg. taxa {c['taxa']}"


def modo_rapido(treino, validacao, teste, nome_grade="basica"):
    """Treina cada modelo da grade por poucas épocas, testa todo o código e estima o tempo da grade."""
    grade = GRADES[nome_grade]
    epocas = 20
    print(f"\nModo rápido: 1 configuração por modelo (softplus, 16 negativos), {epocas} épocas, semente 0.")
    print("Os números abaixo servem só para conferir o código; não são resultados.\n")
    estimativas = {}
    for rotulo, modelo_pykeen, dimensao in grade["modelos"]:
        config = {"perda": "softplus", "negativos": 16, "taxa": 0.001}
        modelo, info = treinar(modelo_pykeen, dimensao, config, 0, treino, validacao, epocas)
        total, por_relacao = avaliar_teste(modelo, treino, validacao, teste)
        por_epoca = info["segundos"] / max(info["epocas_treinadas"], 1)
        estimativas[rotulo] = por_epoca
        print(f"   {rotulo:8s} {info['epocas_treinadas']} épocas em {info['segundos']} s"
              f" ({por_epoca:.2f} s por época, com as avaliações de validação)")
        print(f"            teste: MRR {total['MRR']:.4f} | Hits@10 {total['Hits@10']:.4f} | AMRI {total['AMRI']:.4f}")
        for relacao, m in por_relacao.items():
            print(f"            {relacao}: {m['triplas']} triplas, MRR {m['MRR']:.4f}"
                  f" (origem {m['MRR_origem']:.4f}, destino {m['MRR_destino']:.4f})")
    execucoes = len(grade["perdas"]) * len(grade["negativos"]) * len(grade["taxas"]) + len(SEMENTES_FINAIS)
    pior = sum(execucoes * MAX_EPOCAS * t for t in estimativas.values())
    provavel = sum(execucoes * 100 * t for t in estimativas.values())
    print(f"\nEstimativa da grade {nome_grade} ({execucoes} execuções por modelo):")
    print(f"   se a parada antecipada agir por volta da época 100: {provavel / 3600:.1f} h")
    print(f"   pior caso, todas as execuções até {MAX_EPOCAS} épocas: {pior / 3600:.1f} h")


class Rodada:
    """Seleção e avaliação final dos modelos de uma grade. O JSON é gravado a cada execução."""

    def __init__(self, nome_grade, divisao, prefixo, extras, retomar):
        self.grade = GRADES[nome_grade]
        self.treino, self.validacao, self.teste = divisao
        prefixo = prefixo or self.grade["prefixo"]
        self.saida_json = os.path.join(RAIZ, "results", f"{prefixo}_resultados.json")
        self.pasta_vetores = os.path.join(RAIZ, "results", f"{prefixo}_vetores")
        self.configuracoes = [{"perda": p, "negativos": n, "taxa": t} for p, n, t in itertools.product(
            self.grade["perdas"], self.grade["negativos"], self.grade["taxas"])]
        self.dados = self.dados_iniciais(nome_grade, extras or {})
        self.salvas = execucoes_salvas(self.dados, self.saida_json) if retomar else {}

    def dados_iniciais(self, nome_grade, extras):
        return {
            "grade": nome_grade,
            "versoes": {"python": platform.python_version(), "pykeen": pykeen.get_version(),
                        "torch": torch.__version__},
            "protocolo": {"divisao": DIVISAO, "semente_divisao": SEMENTE_DIVISAO, "lote": LOTE,
                          "max_epocas": MAX_EPOCAS, "parada_antecipada": PARADA,
                          "modelos": self.grade["modelos"], "configuracoes": self.configuracoes,
                          "semente_selecao": SEMENTE_SELECAO, "sementes_finais": SEMENTES_FINAIS},
            "triplas": {"treino": self.treino.num_triples, "validacao": self.validacao.num_triples,
                        "teste": self.teste.num_triples, "entidades": self.treino.num_entities},
            "referencia_ao_acaso": referencia_ao_acaso(self.treino.num_entities),
            **extras,
            "selecao": [], "final": [], "resumo": {},
        }

    def salvar(self):
        salvar_json(self.dados, self.saida_json)

    def executar(self):
        for rotulo, modelo_pykeen, dimensao in self.grade["modelos"]:
            config = self.selecionar(rotulo, modelo_pykeen, dimensao)
            if config is None:
                print(f"   nenhuma configuração do {rotulo} terminou; modelo fora do resumo")
                continue
            execucoes = self.avaliar_sementes(rotulo, modelo_pykeen, dimensao, config)
            self.dados["resumo"][rotulo] = resumo_do_modelo(dimensao, config, execucoes)
            self.salvar()
        return self.dados

    def selecionar(self, rotulo, modelo_pykeen, dimensao):
        """A configuração de maior MRR na validação, ou None se nenhuma terminou."""
        print(f"\n== {rotulo} (dimensão {dimensao}): seleção da configuração (semente {SEMENTE_SELECAO})")
        candidatos = []
        for c in self.configuracoes:
            registro = {"modelo": rotulo, "dimensao": dimensao, **c}
            salva = self.salvas.get(chave_execucao(registro))
            if salva is not None:
                self.dados["selecao"].append(salva)
                print(f"   {descricao(c)}: MRR validação {salva['mrr_validacao']:.4f} (já salva)")
            else:
                self.testar_configuracao(modelo_pykeen, registro)
                self.dados["selecao"].append(registro)
                self.salvar()
            candidatos.append(salva or registro)
        candidatos = [c for c in candidatos if "erro" not in c]
        if not candidatos:
            return None
        escolhida = max(candidatos, key=lambda r: r["mrr_validacao"])
        config = {k: escolhida[k] for k in ("perda", "negativos", "taxa")}
        print(f"   escolhida: {descricao(config)}")
        return config

    def testar_configuracao(self, modelo_pykeen, registro):
        """Completa o registro com o treino de seleção; uma falha fica no campo "erro"."""
        try:
            _, info = treinar(modelo_pykeen, registro["dimensao"], registro, SEMENTE_SELECAO, self.treino,
                              self.validacao, MAX_EPOCAS)
            registro.update(info)
            if info["mrr_validacao"] is None:
                raise ValueError("a parada antecipada não registrou nenhum MRR de validação")
            print(f"   {descricao(registro)}: MRR validação {info['mrr_validacao']:.4f}"
                  f" (melhor época {info['melhor_epoca']}, {info['epocas_treinadas']} épocas, {info['segundos']} s)")
        except Exception as erro:  # uma falha não pode perder as horas de treino já gravadas
            registro["erro"] = repr(erro)
            print(f"   {descricao(registro)}: FALHOU ({erro})")

    def avaliar_sementes(self, rotulo, modelo_pykeen, dimensao, config):
        """As execuções da configuração escolhida que terminaram, avaliadas no teste."""
        print(f"== {rotulo}: avaliação final no teste (sementes {list(SEMENTES_FINAIS)})")
        execucoes = []
        for semente in SEMENTES_FINAIS:
            registro = {"modelo": rotulo, "dimensao": dimensao, **config, "semente": semente}
            salva = self.salvas.get(chave_execucao(registro))
            if salva is not None:
                self.dados["final"].append(salva)
                print(f"   semente {semente}: MRR {salva['teste']['MRR']:.4f} (já salva)")
            else:
                self.avaliar_semente(modelo_pykeen, registro)
                self.dados["final"].append(registro)
                self.salvar()
            execucoes.append(salva or registro)
        return [e for e in execucoes if "erro" not in e]

    def avaliar_semente(self, modelo_pykeen, registro):
        """Completa o registro com o treino e a avaliação no teste; uma falha fica no campo "erro"."""
        semente = registro["semente"]
        try:
            modelo, info = treinar(modelo_pykeen, registro["dimensao"], registro, semente, self.treino, self.validacao,
                                   MAX_EPOCAS)
            total, por_relacao = avaliar_teste(modelo, self.treino, self.validacao, self.teste)
            vetores = salvar_vetores(modelo, self.treino, self.pasta_vetores, registro["modelo"], semente)
            registro.update(info, teste=total, teste_por_relacao=por_relacao, vetores=vetores)
            print(f"   semente {semente}: MRR {total['MRR']:.4f} | Hits@10 {total['Hits@10']:.4f}"
                  f" | AMRI {total['AMRI']:.4f} (melhor época {info['melhor_epoca']}, {info['segundos']} s)")
        except Exception as erro:  # uma falha não pode perder as horas de treino já gravadas
            registro["erro"] = repr(erro)
            print(f"   semente {semente}: FALHOU ({erro})")


def resumo_do_modelo(dimensao, config, execucoes):
    """Média e desvio de cada métrica entre as sementes."""
    relacoes = sorted(execucoes[0]["teste_por_relacao"]) if execucoes else []
    return {
        "dimensao": dimensao,
        "configuracao": config,
        "execucoes_validas": len(execucoes),
        "teste": {m: resumir([e["teste"][m] for e in execucoes]) for m in CHAVES_RESUMO},
        "teste_por_relacao": {r: {m: resumir([e["teste_por_relacao"][r][m] for e in execucoes])
                                  for m in CHAVES_RESUMO} for r in relacoes},
    }


def imprimir_resumo(dados):
    print("\n== Resumo no teste (média ± desvio padrão entre as sementes)")
    acaso = dados["referencia_ao_acaso"]
    print(f"   {'acaso':10s} MRR {acaso['MRR']:.4f} | Hits@10 {acaso['Hits@10']:.4f} | AMRI 0")
    for rotulo, r in dados["resumo"].items():
        t = r["teste"]
        if t["MRR"] is None:
            continue
        print(f"   {rotulo:10s} MRR {t['MRR']['media']:.4f} ± {t['MRR']['desvio']:.4f}"
              f" | Hits@10 {t['Hits@10']['media']:.4f} ± {t['Hits@10']['desvio']:.4f}"
              f" | AMRI {t['AMRI']['media']:.4f} ({r['execucoes_validas']} execuções válidas;"
              f" {descricao(r['configuracao'])})")


def modo_completo(nome_grade, divisao, prefixo=None, extras=None, retomar=False):
    """Seleção e avaliação final da grade. divisao: (treino, validação, teste). Com prefixo e extras, o experimento 6
    usa o mesmo protocolo em outro grafo."""
    rodada = Rodada(nome_grade, divisao, prefixo, extras, retomar)
    print(f"Grade {nome_grade}: {len(rodada.configuracoes)} configurações por modelo,"
          f" {len(rodada.grade['modelos'])} modelos")
    if retomar:
        print(f"Retomada: {len(rodada.salvas)} execuções já salvas em {relativo(rodada.saida_json)}")
    dados = rodada.executar()
    imprimir_resumo(dados)
    print(f"\nResultados completos em {relativo(rodada.saida_json)}")
    return dados


def main():
    argumentos = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    argumentos.add_argument("--rapido", action="store_true", help="poucas épocas: testa o código e estima o tempo")
    argumentos.add_argument("--grade", choices=sorted(GRADES), default="basica", help="grade de configurações")
    argumentos.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                            help="núcleos de CPU usados pelo PyTorch (padrão: metade)")
    args = argumentos.parse_args()

    preparar_terminal()
    torch.set_num_threads(args.threads)

    triplas = ler_triplas(PASTA_XML)
    fabrica = TriplesFactory.from_labeled_triples(triples=triplas)
    treino, validacao, teste = fabrica.split(list(DIVISAO), random_state=SEMENTE_DIVISAO)
    print(f"PyKEEN {pykeen.get_version()} | PyTorch {torch.__version__} | {args.threads} núcleos")
    print(f"Triplas: {fabrica.num_triples} ({treino.num_triples} treino, {validacao.num_triples} validação,"
          f" {teste.num_triples} teste) | entidades: {fabrica.num_entities}")

    if args.rapido:
        modo_rapido(treino, validacao, teste, args.grade)
    else:
        modo_completo(args.grade, (treino, validacao, teste))


if __name__ == "__main__":
    main()
