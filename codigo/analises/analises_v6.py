"""Análises da v6 do TCC (pedidas pelo orientador em 01/12/2026).

Rodar a partir da raiz do projeto:  python analises/analises_v6.py
Dependências: pip install pandas numpy scipy scikit-learn matplotlib wordcloud

Entradas (já existentes no projeto):
  llm/haiku-5-5/03_corpus.jsonl            texto de cada post do corpus (12.792)
  llm/haiku-5-5/saidas/03_corpus.jsonl     rótulos do Claude Haiku 5.5
  llm/sonnet-5-5/saidas/03_corpus_v1.jsonl rótulos do Claude Sonnet 5.5
  llm/*/saidas/02_avaliacao_300*.jsonl     rótulos dos LLMs no padrão-ouro
  resultados/posts_scored.csv              mês, flair, comentários, VADER e RoBERTa
  avaliacao/padrao_ouro.csv                padrão-ouro (300)

Saídas: analises/saida/*.csv, analises/saida/relatorio.txt e analises/figuras/*.png.
Nenhuma saída contém texto de publicação, autor ou identificador do Reddit.
"""
import json, re, os, math
from collections import Counter
import numpy as np, pandas as pd
from scipy.stats import chi2_contingency, spearmanr, kruskal, mannwhitneyu
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import NMF
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from wordcloud import WordCloud

OUT, FIG = "analises/saida", "analises/figuras"
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
LOG = open(f"{OUT}/relatorio.txt", "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.write(s + "\n")

LAB = ["negative", "neutral", "positive"]
LAB_PT = {"negative": "Negativa", "neutral": "Neutra", "positive": "Positiva"}
# Polaridade = paleta divergente (vermelho <-> azul, cinza no meio); métodos = categórica em ordem fixa
CL = {"negative": "#ec4647", "neutral": "#9c9c9c", "positive": "#257de0"}
METH = ["VADER", "RoBERTa", "Haiku 5.5", "Sonnet 5.5"]
MC = {"VADER": "#257de0", "RoBERTa": "#f47230", "Haiku 5.5": "#00b894", "Sonnet 5.5": "#f2a600"}
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": TXT2,
    "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "savefig.dpi": 300, "savefig.bbox": "tight"})

def jl(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
def flat(rows):
    out = []
    for r in rows:
        d = r.get("parsed", r) or {}; out.append({"id": r["custom_id"], **{k: d.get(k) for k in
            ["label", "difficult", "off_topic", "symptom_domains"]}})
    return pd.DataFrame(out)

# ---------------- carga ----------------
# Prefere as saídas baixadas direto da Batch API (llm/baixar_batch.py -> saidas/api_*.jsonl).
def escolhe(*cands):
    for c in cands:
        if os.path.exists(c): return c
    raise FileNotFoundError(cands)
F_HK = escolhe("llm/haiku-5-5/saidas/api_03_corpus_final.jsonl", "llm/haiku-5-5/saidas/api_03_corpus.jsonl", "llm/haiku-5-5/saidas/03_corpus.jsonl")
F_SN = escolhe("llm/sonnet-5-5/saidas/api_03_corpus.jsonl", "llm/sonnet-5-5/saidas/03_corpus_v1.jsonl")
F_HK300 = escolhe("llm/haiku-5-5/saidas/api_02_avaliacao_300.jsonl", "llm/haiku-5-5/saidas/02_avaliacao_300.jsonl")
F_SN300 = escolhe("llm/sonnet-5-5/saidas/api_02_avaliacao_300.jsonl", "llm/sonnet-5-5/saidas/02_avaliacao_300_v1.jsonl")
log("arquivos LLM:", F_HK, F_SN, F_HK300, F_SN300)
txt = pd.DataFrame(jl("llm/haiku-5-5/03_corpus.jsonl")).rename(columns={"custom_id": "id"})
hk = flat(jl(F_HK)).add_prefix("hk_").rename(columns={"hk_id": "id"})
sn = flat(jl(F_SN)).add_prefix("sn_").rename(columns={"sn_id": "id"})
sc = pd.read_csv("resultados/posts_scored.csv", usecols=["id", "month", "link_flair_text", "score",
     "num_comments", "n_words", "vader_label", "rob_label", "vader_compound", "rob_score"])
df = txt.merge(sc, on="id", how="left").merge(hk, on="id", how="left").merge(sn, on="id", how="left")
df["VADER"], df["RoBERTa"], df["Haiku 5.5"], df["Sonnet 5.5"] = df.vader_label, df.rob_label, df.hk_label, df.sn_label
log(f"corpus: {len(df)} posts; sem rótulo Haiku={df.hk_label.isna().sum()} Sonnet={df.sn_label.isna().sum()} "
    f"VADER/RoBERTa={df.vader_label.isna().sum()}")
log(f"fora do tema (Haiku): {int(df.hk_off_topic.fillna(False).sum())}; difíceis (Haiku): {int(df.hk_difficult.fillna(False).sum())}")

# ---------------- 1. distribuição por método ----------------
dist = pd.DataFrame({m: df[m].value_counts(normalize=True).reindex(LAB) for m in METH}).T
dist.to_csv(f"{OUT}/distribuicao_metodos.csv", float_format="%.4f")
log("\n[1] Distribuição por método (proporção):\n" + dist.round(3).to_string())
n = len(df)
for l in LAB:
    p = (df["Haiku 5.5"] == l).mean(); se = math.sqrt(p * (1 - p) / n)
    log(f"  Haiku {l}: {p:.3f} (IC95% {p-1.96*se:.3f}-{p+1.96*se:.3f})")

fig, ax = plt.subplots(figsize=(6.3, 2.4))
for i, m in enumerate(METH[::-1]):
    left = 0
    for l in LAB:
        w = dist.loc[m, l]
        ax.barh(i, w, left=left, color=CL[l], height=0.62, edgecolor="white", linewidth=1.5)
        if w > 0.06: ax.text(left + w / 2, i, f"{w*100:.0f}%", ha="center", va="center", color="white" if l != "neutral" else TXT, fontsize=8)
        left += w
ax.set_yticks(range(len(METH))); ax.set_yticklabels(METH[::-1]); ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); ax.grid(axis="y", visible=False)
ax.legend([plt.Rectangle((0, 0), 1, 1, color=CL[l]) for l in LAB], [LAB_PT[l] for l in LAB], ncol=3,
          loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
fig.savefig(f"{FIG}/fig_distribuicao_metodos.png"); plt.close(fig)

# ---------------- 2. concordância entre métodos no corpus ----------------
K = pd.DataFrame(index=METH, columns=METH, dtype=float)
for a in METH:
    for b in METH:
        m = df[a].notna() & df[b].notna(); K.loc[a, b] = cohen_kappa_score(df.loc[m, a], df.loc[m, b])
K.to_csv(f"{OUT}/kappa_metodos_corpus.csv", float_format="%.3f")
agree = {f"{a} x {b}": (df[a] == df[b]).mean() for i, a in enumerate(METH) for b in METH[i+1:]}
log("\n[2] Kappa entre métodos no corpus:\n" + K.round(2).to_string())
log("  concordância bruta: " + "; ".join(f"{k}={v:.3f}" for k, v in agree.items()))

# ---------------- 3. matrizes de confusão no padrão-ouro ----------------
gold = pd.read_csv("avaliacao/padrao_ouro.csv").rename(columns={"label": "gold"})
g = gold.merge(sc[["id", "vader_label", "rob_label"]], on="id", how="left")
g = g.merge(flat(jl(F_HK300))[["id", "label"]].rename(columns={"label": "hk"}), on="id", how="left")
g = g.merge(flat(jl(F_SN300))[["id", "label"]].rename(columns={"label": "sn"}), on="id", how="left")
cols = dict(zip(METH, ["vader_label", "rob_label", "hk", "sn"]))
log(f"\n[3] Padrão-ouro: n={len(g)}; faltantes: " + ", ".join(f"{m}={g[c].isna().sum()}" for m, c in cols.items()))
fig, axs = plt.subplots(1, 4, figsize=(10, 2.9))
for ax, m in zip(axs, METH):
    cm = confusion_matrix(g.gold, g[cols[m]], labels=LAB)
    ax.imshow(cm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#9dc8f7", "#1757ac"]), vmin=0, vmax=147)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9, color="white" if cm[i, j] > 80 else TXT)
    ax.set_title(m, fontsize=10, color=TXT); ax.grid(False)
    ax.set_xticks(range(3)); ax.set_xticklabels(["Neg", "Neu", "Pos"]); ax.set_yticks(range(3))
    ax.set_yticklabels(["Neg", "Neu", "Pos"] if m == METH[0] else []); ax.set_xlabel("Previsto")
    for s in ax.spines.values(): s.set_visible(False)
axs[0].set_ylabel("Padrão-ouro")
fig.savefig(f"{FIG}/fig_matrizes_confusao.png"); plt.close(fig)

# ---------------- 4. análise temporal (mensal) ----------------
ct = pd.crosstab(df.month, df["Haiku 5.5"]).reindex(columns=LAB)
pct = ct.div(ct.sum(1), axis=0)
chi2, p, dof, _ = chi2_contingency(ct)
cv = math.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
rho, prho = spearmanr(range(len(pct)), pct["negative"])
out = ct.add_prefix("n_").join(pct.add_prefix("pct_")); out["total"] = ct.sum(1)
negm = pd.DataFrame({m: df.groupby("month")[m].apply(lambda s: (s == "negative").mean()) for m in METH})
out = out.join(negm.add_prefix("pct_neg_")); out.to_csv(f"{OUT}/sentimento_mensal.csv", float_format="%.4f")
log("\n[4] Mensal (Haiku):\n" + out[["total", "pct_negative", "pct_neutral", "pct_positive"]].round(3).to_string())
log(f"  qui-quadrado mês x classe: chi2={chi2:.1f} gl={dof} p={p:.2g} V de Cramér={cv:.3f}")
log(f"  tendência %negativa (Spearman mês): rho={rho:.2f} p={prho:.3f}")
log(f"  amplitude %negativa: {pct.negative.min():.3f}-{pct.negative.max():.3f}; %positiva: {pct.positive.min():.3f}-{pct.positive.max():.3f}")

MES = {"01": "jan", "02": "fev", "03": "mar", "04": "abr", "05": "mai", "06": "jun", "07": "jul", "08": "ago", "09": "set", "10": "out", "11": "nov", "12": "dez"}
xl = [f"{MES[m[5:]]}/{m[2:4]}" for m in pct.index]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.3, 4.3), sharex=True, gridspec_kw={"height_ratios": [2.4, 1]})
for l in LAB:
    a1.plot(range(len(pct)), pct[l], color=CL[l], lw=2, marker="o", ms=4)
    a1.text(len(pct) - 0.7, pct[l].iloc[-1], LAB_PT[l], color=TXT, va="center", fontsize=8)
a1.set_ylim(0, 0.6); a1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); a1.set_ylabel("Publicações")
a2.bar(range(len(ct)), ct.sum(1), color="#84b9f3", width=0.7); a2.set_ylabel("Volume")
a2.set_xticks(range(len(xl))); a2.set_xticklabels(xl, rotation=45, ha="right"); a2.grid(axis="x", visible=False)
a1.set_xlim(-0.5, len(pct) + 0.6)
fig.savefig(f"{FIG}/fig_sentimento_mensal.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.3, 3))
for m in METH:
    ax.plot(range(len(negm)), negm[m], color=MC[m], lw=2, marker="o", ms=4, label=m)
ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
ax.set_xticks(range(len(xl))); ax.set_xticklabels(xl, rotation=45, ha="right"); ax.set_xlim(-0.5, len(negm) - 0.5)
ax.set_ylim(0, 0.8); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); ax.set_ylabel("Publicações negativas")
fig.savefig(f"{FIG}/fig_negativas_mensal_metodos.png"); plt.close(fig)

# ---------------- 5. sentimento por tema (dicionário) e por domínio MENQOL ----------------
THEMES = {
    "Fogachos/suores": r"hot flash|hot flush|night sweat|\bflashes\b|\bsweats\b",
    "Sono/insônia": r"\bsleep|insomnia",
    "Ansiedade/humor": r"anxiety|anxious|depress|\bmood|\brage\b|panic|irritab",
    "Névoa mental": r"brain fog|\bmemory\b|forgetful|concentrat",
    "Peso/corpo": r"\bweight\b|belly fat|bloat",
    "Dor articular/muscular": r"joint|frozen shoulder|muscle pain|\bstiff",
    "Sangramento/ciclo": r"\bperiods?\b|bleed|spotting|\bcycles?\b",
    "Terapia hormonal": r"\bhrt\b|\bmht\b|estrogen|estradiol|progesterone|testosterone|\bpatch(es)?\b|\bgel\b",
    "Médico/atendimento": r"doctor|\bgp\b|obgyn|\bgyno|appointment|dismiss",
    "Saúde urogenital": r"vaginal|dryness|\buti\b|bladder|\bgsm\b",
}
low = df.text.str.lower(); THEMES = {k: v.replace("(es)?", "(?:es)?") for k, v in THEMES.items()}; neg = df["Haiku 5.5"] == "negative"; rows = []
for th, pat in THEMES.items():
    mk = low.str.contains(pat, regex=True)
    t = pd.crosstab(mk, neg); c2, pv, _, _ = chi2_contingency(t)
    k, nn = int((mk & neg).sum()), int(mk.sum()); ph = k / nn; se = math.sqrt(ph * (1 - ph) / nn)
    rows.append(dict(tema=th, n=nn, pct_corpus=mk.mean(), pct_neg=ph, ic_inf=ph - 1.96 * se, ic_sup=ph + 1.96 * se,
                     pct_neg_resto=neg[~mk].mean(), pct_pos=(df.loc[mk, "Haiku 5.5"] == "positive").mean(), chi2=c2, p=pv))
T = pd.DataFrame(rows).sort_values("pct_neg", ascending=False)
o = np.argsort(T.p.values); adj = np.empty(len(T)); run = 0
for r, i in enumerate(o): run = max(run, min(1, T.p.values[i] * (len(T) - r))); adj[i] = run
T["p_holm"] = adj; T.to_csv(f"{OUT}/sentimento_por_tema.csv", index=False, float_format="%.4f")
log(f"\n[5] Sentimento por tema (Haiku). Base: {neg.mean():.3f} negativas\n" + T[["tema", "n", "pct_corpus", "pct_neg", "pct_neg_resto", "pct_pos", "p_holm"]].round(3).to_string(index=False))
dom = df.hk_symptom_domains.dropna().explode().value_counts()
drow = []
for d in ["vasomotor", "psychosocial", "physical", "sexual"]:
    mk = df.hk_symptom_domains.apply(lambda x: isinstance(x, list) and d in x)
    drow.append(dict(dominio=d, n=int(mk.sum()), pct_corpus=mk.mean(), pct_neg=neg[mk].mean(), pct_pos=(df.loc[mk, "Haiku 5.5"] == "positive").mean()))
D = pd.DataFrame(drow); D.to_csv(f"{OUT}/sentimento_por_dominio_menqol.csv", index=False, float_format="%.4f")
nodom = df.hk_symptom_domains.apply(lambda x: isinstance(x, list) and len(x) == 0)
log("  Domínios MENQOL (Haiku):\n" + D.round(3).to_string(index=False) + f"\n  sem domínio: n={int(nodom.sum())} %neg={neg[nodom].mean():.3f}")

fig, ax = plt.subplots(figsize=(6.3, 3.4)); TT = T.iloc[::-1]
ax.barh(range(len(TT)), TT.pct_neg, color=CL["negative"], height=0.6)
ax.errorbar(TT.pct_neg, range(len(TT)), xerr=[TT.pct_neg - TT.ic_inf, TT.ic_sup - TT.pct_neg], fmt="none", ecolor=TXT2, lw=1, capsize=2)
ax.axvline(neg.mean(), color=TXT, ls="--", lw=1); ax.text(neg.mean(), len(TT) - 0.3, f" corpus: {neg.mean()*100:.0f}%", fontsize=8, color=TXT)
ax.set_yticks(range(len(TT))); ax.set_yticklabels([f"{a} (n={b})" for a, b in zip(TT.tema, TT.n)])
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); ax.set_xlabel("Publicações negativas (Claude Haiku 5.5)"); ax.grid(axis="y", visible=False)
fig.savefig(f"{FIG}/fig_negativas_por_tema.png"); plt.close(fig)

# ---------------- 6. engajamento ----------------
eng = df.groupby("Haiku 5.5").num_comments.describe()[["count", "50%", "mean"]]
H, pk = kruskal(*[df.loc[df["Haiku 5.5"] == l, "num_comments"].dropna() for l in LAB])
U, pu = mannwhitneyu(df.loc[neg, "num_comments"].dropna(), df.loc[~neg, "num_comments"].dropna())
log(f"\n[6] Comentários por classe (Haiku):\n{eng.round(1).to_string()}\n  Kruskal-Wallis H={H:.1f} p={pk:.2g}; Mann-Whitney neg x resto p={pu:.2g}")

# ---------------- 7. dúvidas e anseios (modelagem de tópicos NMF) ----------------
STOP = list(ENGLISH_STOP_WORDS | {"menopause", "perimenopause", "peri", "meno", "just", "like", "im", "ive", "dont", "know",
    "really", "feel", "feeling", "got", "get", "getting", "going", "anyone", "else", "thanks", "thank", "advance", "help",
    "does", "did", "think", "want", "time", "year", "years", "months", "month", "day", "days", "week", "weeks", "ago",
    "also", "still", "even", "now", "back", "since", "much", "would", "could", "one", "lot", "things", "thing", "way",
    "make", "go", "said", "say", "tell", "told", "started", "start", "today", "anything", "something", "sure", "need",
    "post", "people", "women", "woman", "life", "good", "bad", "new", "old", "ll", "ve", "don", "didn", "doesn", "isn", "amp", "x200b"})
def topics(texts, k, tag):
    vec = TfidfVectorizer(stop_words=STOP, min_df=15, max_df=0.4, ngram_range=(1, 2), token_pattern=r"(?u)\b[a-z][a-z]+\b")
    X = vec.fit_transform(texts.str.lower()); nmf = NMF(n_components=k, random_state=0, init="nndsvd", max_iter=600)
    W = nmf.fit_transform(X); terms = np.array(vec.get_feature_names_out())
    top = [", ".join(terms[np.argsort(c)[::-1][:12]]) for c in nmf.components_]
    dom_ = W.argmax(1); share = np.bincount(dom_, minlength=k) / len(dom_)
    R = pd.DataFrame({"topico": range(1, k + 1), "pct_posts": share, "termos": top}).sort_values("pct_posts", ascending=False)
    R.to_csv(f"{OUT}/topicos_{tag}.csv", index=False, float_format="%.4f"); return R, dom_
q = df.text.str.contains(r"\?", regex=True)
log(f"\n[7] Publicações com pergunta ('?'): {q.mean():.3f} do corpus; por classe: " +
    "; ".join(f"{l}={q[df['Haiku 5.5']==l].mean():.3f}" for l in LAB))
Rq, _ = topics(df.loc[q, "text"], 10, "duvidas")
log("  Tópicos das dúvidas (posts com pergunta):\n" + Rq.to_string(index=False))
Rn, _ = topics(df.loc[neg, "text"], 10, "anseios")
log("  Tópicos dos anseios (posts negativos):\n" + Rn.to_string(index=False))
# perguntas mais frequentes: n-gramas iniciais das frases interrogativas
sent = df.loc[q, "text"].str.findall(r"[^.?!]*\?").explode().dropna().str.strip().str.lower()
starts = sent.str.extract(r"^((?:[a-z']+\s){2,3}[a-z']+)")[0].dropna().str.split().str[:3].str.join(" ")
log("  Inícios de pergunta mais comuns: " + "; ".join(f"{a} ({b})" for a, b in starts.value_counts().head(15).items()))
starts.value_counts().head(40).to_csv(f"{OUT}/inicios_pergunta.csv")

# ---------------- 8. palavras distintivas (log-odds com prior de Dirichlet, Monroe et al. 2008) ----------------
cv_ = CountVectorizer(stop_words=STOP, min_df=20, token_pattern=r"(?u)\b[a-z][a-z]+\b")
X = cv_.fit_transform(low); voc = np.array(cv_.get_feature_names_out())
def logodds(mask_a, mask_b):
    ya, yb = np.asarray(X[mask_a.values].sum(0)).ravel(), np.asarray(X[mask_b.values].sum(0)).ravel()
    a0 = ya + yb; a0 = a0 / a0.sum() * 1000 + 0.01  # prior informativo
    na, nb, A = ya.sum(), yb.sum(), a0.sum()
    d = np.log((ya + a0) / (na + A - ya - a0)) - np.log((yb + a0) / (nb + A - yb - a0))
    return d / np.sqrt(1 / (ya + a0) + 1 / (yb + a0))
z = logodds(neg, ~neg); zp = logodds(df["Haiku 5.5"] == "positive", df["Haiku 5.5"] != "positive")
L = pd.DataFrame({"palavra": voc, "z_negativa": z, "z_positiva": zp}); L.to_csv(f"{OUT}/palavras_distintivas.csv", index=False, float_format="%.2f")
log("\n[8] Mais associadas às negativas: " + ", ".join(L.nlargest(25, "z_negativa").palavra))
log("    Mais associadas às positivas: " + ", ".join(L.nlargest(25, "z_positiva").palavra))
fig, axs = plt.subplots(1, 2, figsize=(7.5, 4.2))
for ax, col, l in [(axs[0], "z_negativa", "negative"), (axs[1], "z_positiva", "positive")]:
    top = L.nlargest(15, col).iloc[::-1]
    ax.barh(range(15), top[col], color=CL[l], height=0.6); ax.set_yticks(range(15)); ax.set_yticklabels(top.palavra)
    ax.set_title(f"Mais associadas às {LAB_PT[l].lower()}s", fontsize=10, color=TXT); ax.set_xlabel("escore z (log-odds)"); ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_palavras_distintivas.png"); plt.close(fig)

# ---------------- 9. nuvens de palavras por classe ----------------
# Tamanho = escore z do log-odds da classe contra as demais (só palavras com z > 2), para mostrar o que
# caracteriza cada classe, e não as palavras comuns a todo o fórum (hrt, patch, estrogen...).
zn = logodds(df["Haiku 5.5"] == "neutral", df["Haiku 5.5"] != "neutral")
ZZ = {"negative": z, "neutral": zn, "positive": zp}
SOLID = {"negative": "#b3261e", "neutral": "#4d4d4d", "positive": "#1757ac"}
fig, axs = plt.subplots(1, 3, figsize=(10, 3.4))
for ax, l in zip(axs, LAB):
    m = (df["Haiku 5.5"] == l).values
    freq = {w: float(v) for w, v in zip(voc, ZZ[l]) if v > 2}
    wc = WordCloud(width=900, height=700, background_color="white", max_words=60, prefer_horizontal=0.95,
                   random_state=1, color_func=lambda *a, c=SOLID[l], **k: c).generate_from_frequencies(freq)
    ax.imshow(wc, interpolation="bilinear"); ax.axis("off"); ax.set_title(f"{LAB_PT[l]}s (n={m.sum()})", fontsize=10, color=TXT)
fig.savefig(f"{FIG}/fig_nuvens_por_classe.png"); plt.close(fig)
freq = dict(zip(voc, np.asarray(X.sum(0)).ravel()))
wc = WordCloud(width=1600, height=800, background_color="white", max_words=120, random_state=1,
               color_func=lambda *a, **k: "#1757ac").generate_from_frequencies(freq)
plt.figure(figsize=(8, 4)); plt.imshow(wc, interpolation="bilinear"); plt.axis("off"); plt.savefig(f"{FIG}/fig_nuvem_corpus.png"); plt.close()

# ---------------- 10. figura do fluxo do artefato ----------------
fig, ax = plt.subplots(figsize=(10, 2.6)); ax.axis("off"); ax.set_xlim(0, 10.45); ax.set_ylim(0, 2.6)
steps = [("Coleta", "Arctic Shift\nr/Menopause\nnov/25–out/26\n15.767 publicações"),
         ("Pré-processamento", "remoção de duplicatas,\nrobô, textos curtos\ne sem corpo;\npseudonimização\n12.792 publicações"),
         ("Classificação", "VADER (léxico)\nRoBERTa (transformer)\nClaude Haiku 5.5\nClaude Sonnet 5.5"),
         ("Avaliação", "padrão-ouro (300)\n2 anotadores\ne consenso\nF1 macro, AvgRec,\nMCC, kappa, McNemar"),
         ("Análises", "sentimento mensal\npor sintoma\ndúvidas e anseios\nconfronto\ncom o SWAN")]
w, gap = 1.8, 0.3
for i, (t, d) in enumerate(steps):
    x = 0.1 + i * (w + gap)
    ax.add_patch(matplotlib.patches.FancyBboxPatch((x, 0.15), w, 2.2, boxstyle="round,pad=0.02,rounding_size=0.08", fc="#f3f8fe", ec="#257de0", lw=1.2))
    ax.text(x + w / 2, 2.1, t, ha="center", va="center", fontsize=8.5, weight="bold", color=TXT)
    ax.text(x + w / 2, 1.05, d, ha="center", va="center", fontsize=8, color=TXT, linespacing=1.5)
    if i < len(steps) - 1:
        ax.annotate("", xy=(x + w + gap - 0.04, 1.25), xytext=(x + w + 0.04, 1.25), arrowprops=dict(arrowstyle="-|>", color=TXT2, lw=1.2))
fig.savefig(f"{FIG}/fig_fluxo_artefato.png"); plt.close(fig)
log("\nFiguras em", FIG); LOG.close()
