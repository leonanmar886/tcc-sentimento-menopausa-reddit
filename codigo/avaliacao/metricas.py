"""Avaliação contra o padrão-ouro (rótulos do autor nos 300 posts, com os 29 casos da sessão de consenso substituídos).
Uso: python avaliacao/metricas.py --haiku <haiku.jsonl> --sonnet <sonnet.jsonl>
Formato de cada linha: {"custom_id", "rationale", "label", "difficult", "off_topic", "symptom_domains"}
(também aceita esses campos aninhados em "parsed", ao lado de "custom_id")
Dependências: pip install scikit-learn scipy pandas numpy  (o pacote se instala como scikit-learn; no código ele continua sendo importado como sklearn)"""
import json, os, sys, numpy as np, pandas as pd
try: sys.stdout.reconfigure(encoding='utf-8'); sys.stderr.reconfigure(encoding='utf-8')
except Exception: pass
_CWD=os.getcwd()
RAIZ=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # pasta tcc-reddit-sentimento
os.chdir(RAIZ)
def caminho(p):
    """Aceita / ou \\, absoluto ou relativo (à pasta atual ou à pasta do projeto)."""
    p=p.strip().strip('"').replace('\\',os.sep).replace('/',os.sep)
    for c in (p, os.path.join(_CWD,p), os.path.join(RAIZ,p)):
        if os.path.isfile(c): return c
    raise SystemExit(f'Arquivo não encontrado: {p}')
from sklearn.metrics import f1_score, recall_score, precision_score, accuracy_score, matthews_corrcoef, cohen_kappa_score, confusion_matrix
from scipy.stats import binomtest, spearmanr
M={'N':'negative','U':'neutral','P':'positive','-':None}; LAB=['negative','neutral','positive']
rows=[l.split() for l in open('anotacao/rotulos_humanos.txt',encoding='utf-8') if l.strip() and not l.startswith('#')]
h=pd.DataFrame([(r[0],r[1],M[r[2]],len(r)>3) for r in rows],columns=['ann','id','label','dif'])
L=h[h.ann=='L'].set_index('id'); E=h[h.ann=='E'].set_index('id')
cons={l.split()[0]:M[l.split()[1]] for l in open('anotacao/consenso.txt',encoding='utf-8') if l.strip() and not l.startswith('#')}
gold=L.label.copy(); gold.update(pd.Series(cons)); gold.to_csv('avaliacao/padrao_ouro.csv',header=['label'])
a=pd.read_csv('anotacao/amostra_anotacao_300_v2.csv').set_index('id')
df=pd.DataFrame({'ref':gold,'VADER':a.vader_label.reindex(gold.index),'RoBERTa':a.rob_label.reindex(gold.index)})
import argparse
ap=argparse.ArgumentParser(description='Métricas contra o padrão-ouro. Cada arquivo de LLM é um JSONL com uma linha por post e os campos custom_id, rationale, label, difficult, off_topic e symptom_domains.')
ap.add_argument('--haiku',help='classificações do Haiku 5.5 sobre o padrão-ouro (.jsonl)')
ap.add_argument('--sonnet',help='classificações do Sonnet 5.5 sobre o padrão-ouro (.jsonl)')
args=ap.parse_args()
CAMPOS={'custom_id','rationale','label','difficult','off_topic','symptom_domains'}
def llm(p,nome):
    out={};inval=[];ln=0
    for l in open(p,encoding='utf-8'):
        if not l.strip(): continue
        ln+=1; o=json.loads(l)
        if isinstance(o.get('parsed'),dict): o={'custom_id':o.get('custom_id'),**o['parsed']}  # formato com os campos aninhados em "parsed"
        falta=CAMPOS-set(o)
        if falta: raise SystemExit(f'{p}, linha {ln}: faltam os campos {sorted(falta)}')
        if o['label'] in LAB: out[o['custom_id']]=o['label']
        else: inval.append(o['custom_id'])
    s=pd.Series(out); fora=sorted(set(s.index)-set(gold.index)); falt=sorted(set(gold.index)-set(s.index))
    print(f'{nome}: {len(s)} rótulos válidos | inválidos {len(inval)} {inval[:10]} | fora do padrão-ouro {len(fora)} | posts do padrão-ouro sem rótulo {len(falt)} {falt[:10]}')
    return s
for nome,p in [('Haiku 5.5',args.haiku),('Sonnet 5.5',args.sonnet)]:
    if p: df[nome]=llm(caminho(p),nome).reindex(gold.index)
metodos=[c for c in df if c!='ref']
print('métodos avaliados:',metodos)
print('padrão-ouro:',df.ref.value_counts().to_dict(), '| alterados pelo consenso:', int((gold!=L.label).sum()))
c=pd.DataFrame({'L':L.label,'E':E.label}).dropna()
print(f"anotadores antes do consenso (n={len(c)}): {100*(c.L==c.E).mean():.1f}% kappa={cohen_kappa_score(c.L,c.E):.3f}")
print(pd.crosstab(c.L,c.E))
rng=np.random.default_rng(42)
def boot(y,p,f,B=2000):
    y=np.array(y);p=np.array(p);n=len(y);v=[f(y[i],p[i]) for i in (rng.integers(0,n,n) for _ in range(B))];return np.percentile(v,[2.5,97.5])
mf=lambda y,p:f1_score(y,p,average='macro',labels=LAB)
res=[];pc=[]
for m in metodos:
    s=df.dropna(subset=[m]);y,p=s.ref,s[m];lo,hi=boot(y,p,mf)
    res.append(dict(metodo=m,n=len(s),macroF1=mf(y,p),IC_lo=lo,IC_hi=hi,AvgRec=recall_score(y,p,average='macro',labels=LAB),MCC=matthews_corrcoef(y,p),kappa=cohen_kappa_score(y,p),acc=accuracy_score(y,p)))
    P=precision_score(y,p,labels=LAB,average=None,zero_division=0);R=recall_score(y,p,labels=LAB,average=None);F=f1_score(y,p,labels=LAB,average=None)
    for i,l in enumerate(LAB): pc.append(dict(metodo=m,classe=l,precisao=P[i],revocacao=R[i],F1=F[i],n_ref=int((y==l).sum()),n_pred=int((p==l).sum())))
    print(f'\nconfusão {m} (linhas=padrão-ouro)'); print(pd.DataFrame(confusion_matrix(y,p,labels=LAB),index=LAB,columns=LAB))
R=pd.DataFrame(res).round(3);PC=pd.DataFrame(pc).round(3)
print('\n',R.to_string(index=False));print('\n',PC.to_string(index=False))
print('\nMcNemar exato')
for i,x in enumerate(metodos):
    for yv in metodos[i+1:]:
        s=df.dropna(subset=[x,yv]);a_=s[x]==s.ref;b_=s[yv]==s.ref;n01=int((a_&~b_).sum());n10=int((~a_&b_).sum())
        print(x,'x',yv,'só A acerta',n01,'só B acerta',n10,'p=%.4f'%binomtest(n01,n01+n10,.5).pvalue)
d=L.dif.reindex(df.index).fillna(False)
for m in metodos: print(m,'F1 macro difíceis (n=%d) %.3f | demais %.3f'%(d.sum(),mf(df.ref[d],df[m][d]),mf(df.ref[~d],df[m][~d])))
# corpus
sc=pd.read_csv('resultados/posts_scored.csv').set_index('id')
ids=[json.loads(l)['custom_id'] for l in open('llm/haiku-5-5/03_corpus.jsonl',encoding='utf-8')]
C=sc.reindex(ids)
print('\ncorpus n=',len(C)); print((pd.DataFrame({'VADER':C.vader_label.value_counts(normalize=True),'RoBERTa':C.rob_label.value_counts(normalize=True)})*100).round(1))
print('VADER x RoBERTa: concordância %.1f%% kappa %.3f spearman %.3f'%(100*(C.vader_label==C.rob_label).mean(),cohen_kappa_score(C.vader_label,C.rob_label),spearmanr(C.vader_compound,C.rob_score).correlation))
print(pd.crosstab(C.rob_label,C.vader_label,rownames=['RoBERTa'],colnames=['VADER']))
R.to_csv('avaliacao/metricas_gerais.csv',index=False);PC.to_csv('avaliacao/metricas_por_classe.csv',index=False)
