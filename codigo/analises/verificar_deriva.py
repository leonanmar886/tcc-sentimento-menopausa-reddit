"""Verifica se os rótulos de um arquivo de saída do LLM mudam de comportamento ao longo da ordem do arquivo.

Em requisições independentes (Batch API, temperature 0), a posição do post no arquivo não pode
afetar a resposta. Se a proporção de casos difíceis, de listas de domínios vazias ou de negativas
varia de forma sistemática por bloco, enquanto o conteúdo (VADER, RoBERTa, tamanho) é estável,
as respostas não foram geradas como requisições independentes.

Uso: python analises/verificar_deriva.py <arquivo_saida.jsonl> [tamanho_do_bloco=1000]
"""
import json, sys
import pandas as pd

arq = sys.argv[1]; bs = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
rows = [json.loads(l) for l in open(arq, encoding="utf-8") if l.strip()]
d = pd.DataFrame([{**(r.get("parsed") or r), "custom_id": r["custom_id"]} for r in rows])
sc = pd.read_csv("resultados/posts_scored.csv", usecols=["id", "rob_label", "vader_label", "n_words"])
d = d.merge(sc, left_on="custom_id", right_on="id", how="left")
d["bloco"] = range(len(d)); d["bloco"] //= bs
t = d.groupby("bloco").agg(
    neg_llm=("label", lambda x: (x == "negative").mean()),
    neg_roberta=("rob_label", lambda x: (x == "negative").mean()),
    neg_vader=("vader_label", lambda x: (x == "negative").mean()),
    dificil=("difficult", "mean"),
    sem_dominio=("symptom_domains", lambda x: x.apply(lambda v: isinstance(v, list) and len(v) == 0).mean()),
    tam_justificativa=("rationale", lambda x: x.str.len().mean()),
    palavras_post=("n_words", "median"))
print(t.round(3).to_string())
amp = t.max() - t.min()
print("\namplitude entre blocos:\n" + amp.round(3).to_string())
lim = max(0.10, 4 * (0.25 / bs) ** 0.5)  # acima do ruído amostral esperado entre blocos
alerta = amp["dificil"] > lim or amp["sem_dominio"] > lim or (amp["neg_llm"] > 1.5 * lim and amp["neg_roberta"] < lim)
print("\nRESULTADO:", "DERIVA DETECTADA - não usar este arquivo" if alerta else "sem deriva relevante")
