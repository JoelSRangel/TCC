"""Funções usadas por mais de um experimento. Só depende da biblioteca padrão."""
import importlib.util
import json
import logging
import os
import sys
import warnings

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def carregar(arquivo):
    """Importa outro experimento pelo nome do arquivo, que começa com número e não aceita o import comum."""
    nome, caminho = os.path.splitext(arquivo)[0], os.path.join(RAIZ, "experimentos", arquivo)
    spec = importlib.util.spec_from_file_location(nome, caminho)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def ler_json(caminho):
    with open(caminho, encoding="utf-8") as f:
        return json.load(f)


def salvar_json(dados, caminho):
    os.makedirs(os.path.dirname(caminho), exist_ok=True)
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False, indent=2)


def ler_jsonl(caminho):
    """Os registros de um arquivo .jsonl, um por linha; nenhum se ele não existe. Uma linha cortada é ignorada."""
    if not os.path.exists(caminho):
        return []
    registros = []
    with open(caminho, encoding="utf-8") as f:
        for linha in f:
            try:
                registros.append(json.loads(linha))
            except json.JSONDecodeError:
                continue
    return registros


def relativo(caminho):
    """O caminho a partir da raiz do projeto, para as mensagens; inteiro, se estiver em outro disco."""
    try:
        return os.path.relpath(caminho, RAIZ)
    except ValueError:
        return caminho


def preparar_terminal():
    """Saída em UTF-8 e sem os avisos do PyKEEN."""
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    logging.getLogger("pykeen").setLevel(logging.ERROR)
    logging.getLogger("torch_max_mem").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", category=UserWarning)
