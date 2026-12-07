"""Envia um conjunto de posts para a Message Batches API da Anthropic, com o prompt v1 congelado.

Cada post vira uma requisição independente (mesmo system prompt e os parâmetros de config.json),
que é o procedimento descrito na metodologia. Depois de concluído o lote, baixe com:
  python llm/baixar_batch.py <msgbatch_id> <pasta> <conjunto>

Uso (na raiz do projeto, com ANTHROPIC_API_KEY definida):
  python llm/enviar_batch.py haiku-5-5  02_avaliacao_300
  python llm/enviar_batch.py haiku-5-5  03_corpus
  python llm/enviar_batch.py sonnet-5-5 03_corpus        (opcional)
Dependência: pip install anthropic
"""
import json, sys, hashlib, datetime as dt, anthropic

pasta, conjunto = sys.argv[1:3]
cfg = json.load(open(f"llm/{pasta}/config.json", encoding="utf-8"))
md = open("llm/prompt_v1.md", encoding="utf-8").read()
system = md.split("## System prompt", 1)[1].split("## User message", 1)[0].strip()
sha = hashlib.sha256(system.encode("utf-8")).hexdigest()

reqs = []
for linha in open(f"llm/{pasta}/{conjunto}.jsonl", encoding="utf-8"):
    if not linha.strip():
        continue
    p = json.loads(linha)
    reqs.append({"custom_id": p["custom_id"], "params": {
        "model": cfg["model"], "max_tokens": cfg["max_tokens"],
        **{k: cfg[k] for k in ("temperature", "thinking", "output_config") if k in cfg},
        "system": system,
        "messages": [{"role": "user", "content": f"<post>\n{p['text']}\n</post>"}]}})

client = anthropic.Anthropic()
lote = client.messages.batches.create(requests=reqs)
reg = {"batch_id": lote.id, "pasta": pasta, "conjunto": conjunto, "n": len(reqs), "model": cfg["model"],
       "max_tokens": cfg["max_tokens"],
       **{k: cfg[k] for k in ("temperature", "thinking", "output_config") if k in cfg}, "prompt_sha256": sha,
       "enviado_em": dt.datetime.now().astimezone().isoformat(timespec="seconds")}
with open("llm/lotes_enviados.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(reg) + "\n")
print(json.dumps(reg, indent=2))
print("Acompanhe no Console ou rode baixar_batch.py quando o status for 'ended'.")
