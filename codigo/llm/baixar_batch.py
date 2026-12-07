"""Baixa os resultados de um lote da Batch API da Anthropic e salva no formato lido por metricas.py.

Uso (com a variável de ambiente ANTHROPIC_API_KEY definida):
  python llm/baixar_batch.py <msgbatch_id> haiku-5-5  02_avaliacao_300
  python llm/baixar_batch.py <msgbatch_id> sonnet-5-5 02_avaliacao_300
Gera llm/<pasta>/saidas/api_<conjunto>.jsonl e imprime o uso de tokens e as falhas.
"""
import json, sys, datetime as dt, anthropic
batch_id, pasta, conjunto = sys.argv[1:4]
client = anthropic.Anthropic()
info = client.messages.batches.retrieve(batch_id)
print('status:', info.processing_status, '| contagens:', info.request_counts)
saida = f'llm/{pasta}/saidas/api_{conjunto}.jsonl'
tin = tout = 0; falhas = []; n = 0
with open(saida, 'w', encoding='utf-8') as f:
    for r in client.messages.batches.results(batch_id):
        rec = {'custom_id': r.custom_id, 'batch_id': batch_id, 'result_type': r.result.type,
               'downloaded_at': dt.datetime.now().astimezone().isoformat(timespec='seconds')}
        if r.result.type == 'succeeded':
            m = r.result.message
            txt = ''.join(b.text for b in m.content if b.type == 'text')
            rec.update(model=m.model, raw=txt, usage=m.usage.model_dump())
            tin += m.usage.input_tokens; tout += m.usage.output_tokens
            try:
                p = json.loads(txt[txt.find('{'):txt.rfind('}') + 1])
                assert p.get('label') in ('negative', 'neutral', 'positive')
                rec['parsed'] = p
            except Exception:
                falhas.append(r.custom_id); rec['parsed'] = None
        else:
            falhas.append(r.custom_id); rec['parsed'] = None
        f.write(json.dumps(rec, ensure_ascii=False) + '\n'); n += 1
print(f'{n} respostas salvas em {saida}')
print(f'tokens: entrada {tin} | saída {tout}')
print(f'falhas (erro ou JSON inválido): {len(falhas)}', falhas[:20])
