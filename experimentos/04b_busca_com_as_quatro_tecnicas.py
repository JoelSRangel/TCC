"""
Experimento 4b: a busca do experimento 4 com TransE, ComplEx, RotatE e Node2Vec.

Repete a parte 1 com cinco sementes por técnica e calcula o intervalo de 95% da diferença para a melhor fonte sem
vetores.

Saída: results/experimento4b_busca.json

Uso (ambiente conda):
    python experimentos/04b_busca_com_as_quatro_tecnicas.py             # continua de onde parou
    python experimentos/04b_busca_com_as_quatro_tecnicas.py --rapido    # uma semente, 20 épocas
"""
import argparse
import os
import statistics
import time

import numpy as np
import torch

from comum import RAIZ, carregar, ler_json, preparar_terminal, relativo, salvar_json

SAIDA_JSON = os.path.join(RAIZ, "results", "experimento4b_busca.json")
EXPERIMENTO4 = os.path.join(RAIZ, "results", "experimento4_rag.json")
EXPERIMENTO1 = os.path.join(RAIZ, "results", "experimento1_ampliado_resultados.json")
TECNICAS = ("TransE", "ComplEx", "RotatE", "Node2Vec")
SEM_VETORES = ("popularidade", "dois saltos")
SEMENTES = (0, 1, 2, 3, 4)
REAMOSTRAS = 2000

# Perguntas, grafo e fontes: os do experimento 4; Node2Vec: o do experimento 7
rag = carregar("04_avaliacao_rag.py")
sugestao = carregar("07_sugestao_de_diagnosticos.py")
retreino, agrupamento = rag.retreino, rag.agrupamento


def acertos(sugestoes, cenario):
    """Para cada pergunta, 1 se alguma resposta escondida está entre as sugestões."""
    return [int(bool(set(sugestoes[e]) & cenario.escondidas[e])) for e in cenario.perguntas]


def parecidos(x, cenario):
    return {e: rag.melhores(x @ x[e], cenario.fora[e]) for e in cenario.perguntas}


def medir_node2vec(semente, cenario, treino, rapido):
    epocas = 1 if rapido else sugestao.N2V_EPOCAS
    indice, vetores = sugestao.treinar_node2vec({tuple(t) for t in treino.triples}, semente, epocas)
    x = vetores[[indice[e] for e in sorted(treino.entity_to_id, key=treino.entity_to_id.get)]]
    return {"parecidos": acertos(parecidos(x, cenario), cenario)}


def medir_kge(tecnica, semente, cenario, treino, validacao, rapido):
    c = ler_json(EXPERIMENTO1)["resumo"][tecnica]
    epocas = 20 if rapido else retreino.MAX_EPOCAS
    modelo, _ = retreino.treinar(tecnica, c["dimensao"], c["configuracao"], semente, treino, validacao, epocas)
    x = agrupamento.preparar(modelo.entity_representations[0](indices=None).detach().cpu().numpy())
    return {"parecidos": acertos(parecidos(x, cenario), cenario),
            "prováveis": acertos(rag.ligacoes_provaveis(modelo, cenario)[0], cenario)}


def executar(dados, saida, cenario, treino, validacao, rapido):
    """Treina e mede o que falta de cada técnica e semente, gravando a cada execução."""
    for semente in (SEMENTES[:1] if rapido else SEMENTES):
        for tecnica in TECNICAS:
            chave = f"{tecnica}_semente{semente}"
            if chave in dados["execucoes"]:
                continue
            inicio = time.time()
            execucao = (medir_node2vec(semente, cenario, treino, rapido) if tecnica == "Node2Vec"
                        else medir_kge(tecnica, semente, cenario, treino, validacao, rapido))
            dados["execucoes"][chave] = execucao
            salvar_json(dados, saida)
            print(f"   {chave:22s}" + "".join(f"  {f}: {statistics.fmean(a):.1%}" for f, a in execucao.items())
                  + f"  ({time.time() - inicio:.0f} s)", flush=True)


def montar_tabela(execucoes, fontes, melhor):
    """Média e desvio das sementes, e a diferença para a melhor fonte sem vetores, com intervalo de 95%."""
    base = np.array(fontes[melhor], dtype=float)
    sorteios = np.random.default_rng(0).integers(0, len(base), (REAMOSTRAS, len(base)))
    tabela = {f: {"perguntas_com_acerto": statistics.fmean(fontes[f])} for f in SEM_VETORES}
    for tecnica in TECNICAS:
        da_tecnica = [v for k, v in execucoes.items() if k.startswith(f"{tecnica}_semente")]
        for fonte in da_tecnica[0]:
            por_semente = np.array([e[fonte] for e in da_tecnica], dtype=float)
            diferenca = por_semente.mean(axis=0) - base
            baixo, alto = np.percentile(diferenca[sorteios].mean(axis=1), [2.5, 97.5])
            taxas = por_semente.mean(axis=1)
            tabela[f"{fonte}, {tecnica}"] = {
                "perguntas_com_acerto": float(taxas.mean()), "desvio": float(taxas.std()), "sementes": len(da_tecnica),
                "diferenca_para_a_melhor_sem_vetores": float(diferenca.mean()),
                "intervalo_da_diferenca": [float(baixo), float(alto)]}
    return tabela


def imprimir(tabela, melhor, perguntas):
    print(f"\n== A resposta escondida aparece entre as {rag.SUGESTOES} sugestões? ({perguntas} perguntas)")
    print(f"   {'fonte':24s}{'perguntas com acerto':>22s}{'desvio':>9s}{f'diferença para {melhor} (95%)':>42s}")
    for fonte, r in sorted(tabela.items(), key=lambda x: -x[1]["perguntas_com_acerto"]):
        if fonte in SEM_VETORES:
            print(f"   {fonte + ' (sem vetores)':24s}{r['perguntas_com_acerto']:22.1%}")
        else:
            d, (baixo, alto) = r["diferenca_para_a_melhor_sem_vetores"], r["intervalo_da_diferenca"]
            intervalo = f"{100 * d:+.1f} ({100 * baixo:+.1f} a {100 * alto:+.1f}) pontos"
            print(f"   {fonte:24s}{r['perguntas_com_acerto']:22.1%}{r['desvio']:9.1%}{intervalo:>42s}")


def main():
    argumentos = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    argumentos.add_argument("--rapido", action="store_true", help="1 semente e 20 épocas: testa o código")
    argumentos.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                            help="núcleos de CPU usados pelo PyTorch (padrão: metade)")
    args = argumentos.parse_args()
    preparar_terminal()
    torch.set_num_threads(args.threads)

    cenario, treino, validacao = rag.ler_cenario()
    print(f"{len(cenario.perguntas)} perguntas, as mesmas do experimento 4")
    fontes = {f: acertos(s, cenario) for f, s in rag.sugestoes_sem_vetores(cenario).items()}
    antes = ler_json(EXPERIMENTO4)["recuperacao"]
    for f in SEM_VETORES:
        diferenca = statistics.fmean(fontes[f]) - antes[f]["perguntas_com_acerto"]
        assert abs(diferenca) < 1e-9, f"{f} difere do experimento 4"

    saida = SAIDA_JSON.replace(".json", "_teste.json") if args.rapido else SAIDA_JSON
    dados = {"perguntas": len(cenario.perguntas), "sem_vetores": fontes, "execucoes": {}}
    if os.path.isfile(saida):
        dados = ler_json(saida)
    executar(dados, saida, cenario, treino, validacao, args.rapido)

    melhor = max(SEM_VETORES, key=lambda f: statistics.fmean(fontes[f]))
    dados["tabela"], dados["melhor_sem_vetores"] = montar_tabela(dados["execucoes"], fontes, melhor), melhor
    salvar_json(dados, saida)
    imprimir(dados["tabela"], melhor, len(cenario.perguntas))
    print(f"\nResultados em {relativo(saida)}")


if __name__ == "__main__":
    main()
