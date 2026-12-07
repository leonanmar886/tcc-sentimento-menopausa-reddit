"""Gera a amostra de anotacao v2 (300 posts) e o subconjunto da enfermeira (100).
v2: substitui os posts da amostra original cujo corpo foi removido/apagado (so restava o titulo)
por posts validos da mesma classe RoBERTa. Sementes fixas para reprodutibilidade."""
import pandas as pd, json, re
raw=pd.DataFrame(json.load(open('dados/posts_raw.json'))).drop_duplicates('id')
raw['selftext']=raw.selftext.fillna('')
raw['body_removed']=raw.selftext.isin(['[removed]','[deleted]'])|raw.title.fillna('').str.contains('Removed by moderator',case=False)
def clean(t):
    t=re.sub(r"https?://\S+"," ",t); return re.sub(r"\s+"," ",t).strip()
raw['text']=(raw.title.fillna('')+'. '+raw.selftext.where(~raw.body_removed,'')).map(clean)
s=pd.read_csv('resultados/posts_scored.csv')[['id','rob_label','vader_label','month']]
pool=s.merge(raw[['id','text','body_removed']],on='id')
a=pd.read_csv('resultados/amostra_anotacao_300.csv')[['id']].merge(pool,on='id',how='left')
keep=a[~a.body_removed]
valid=pool[(~pool.body_removed)&(~pool.id.isin(a.id))]
rep=[valid[valid.rob_label==lab].sample(n,random_state=42) for lab,n in (100-keep.rob_label.value_counts()).items()]
new=pd.concat([keep]+rep).sample(frac=1,random_state=7).reset_index(drop=True)
assert len(new)==300 and new.id.is_unique and not new.body_removed.any()
quota={'negative':34,'neutral':33,'positive':33}
enf=pd.concat([new[new.rob_label==l].sample(q,random_state=2026) for l,q in quota.items()])
new['subconjunto_enfermeira']=new.id.isin(enf.id)
new.insert(0,'n',range(1,301))
enf=new[new.subconjunto_enfermeira].sample(frac=1,random_state=11).reset_index(drop=True)
enf['n_enf']=range(1,101)
new[['n','id','month','rob_label','vader_label','subconjunto_enfermeira','text']].to_csv('anotacao/amostra_anotacao_300_v2.csv',index=False)
enf[['n_enf','id','text']].to_csv('anotacao/amostra_enfermeira_100.csv',index=False)
print(new.rob_label.value_counts().to_dict(), enf.rob_label.value_counts().to_dict(), len(keep), 'mantidos')

# planilhas: os 100 da enfermeira primeiro na planilha do Leonan (garante o kappa mesmo sem terminar os 300)
def safe(t): return "'"+t if re.match(r'^[=+\-@]',t) else t
a=pd.read_csv('anotacao/amostra_anotacao_300_v2.csv')
a=pd.concat([a[a.subconjunto_enfermeira],a[~a.subconjunto_enfermeira]]).reset_index(drop=True)
a['n_planilha']=range(1,301)
pd.DataFrame({'Nº':a.n_planilha,'Post':a.text.map(safe),'Rótulo':'','Caso difícil':'','Observação':'','ID':a.id}).to_csv('anotacao/planilha_leonan_300.csv',index=False)
a[['n_planilha','id','month','rob_label','vader_label','subconjunto_enfermeira','text']].to_csv('anotacao/amostra_anotacao_300_v2.csv',index=False)
e=pd.read_csv('anotacao/amostra_enfermeira_100.csv')
pd.DataFrame({'Nº':e.n_enf,'Post':e.text.map(safe),'Rótulo':'','Caso difícil':'','Observação':'','ID':e.id}).to_csv('anotacao/planilha_enfermeira_100.csv',index=False)
