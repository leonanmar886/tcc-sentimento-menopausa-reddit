"""PoC - analise de sentimento em posts do r/Menopause.

Entrada : data/posts_raw.json (lista de posts da API Arctic Shift)
Saidas  : out/posts_scored.csv, out/metrics.json, out/*.png
Metodos : VADER (lexico, baseline) e cardiffnlp/twitter-roberta-base-sentiment-latest
          (RoBERTa treinado em ~124M tweets, versao ONNX quantizada int8).
"""
import json, re, hashlib, time, sys
import numpy as np, pandas as pd
import onnxruntime as ort
from tokenizers import Tokenizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.metrics import cohen_kappa_score, confusion_matrix

MAX_TOK = 256
LABELS = ["negative", "neutral", "positive"]

# ---------- 1. carga e limpeza ----------
raw = json.load(open("data/posts_raw.json"))
df = pd.DataFrame(raw).drop_duplicates("id")
n_raw = len(df)
df["selftext"] = df["selftext"].fillna("")
removed = df["selftext"].isin(["[removed]", "[deleted]"])
df.loc[removed, "selftext"] = ""
df["author_hash"] = df["author"].fillna("").map(lambda a: hashlib.sha256(a.encode()).hexdigest()[:12])
bots = df["author"].isin(["AutoModerator"])
df = df[~bots].drop(columns=["author"])

def clean(t):
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()

df["text"] = (df["title"].fillna("") + ". " + df["selftext"]).map(clean)
df["n_words"] = df["text"].str.split().str.len()
df = df[df["n_words"] >= 5].copy()
df["date"] = pd.to_datetime(df["created_utc"], unit="s", utc=True)
df["month"] = df["date"].dt.strftime("%Y-%m")
df["body_removed"] = removed.reindex(df.index).fillna(False)
print(f"posts brutos={n_raw}  apos limpeza={len(df)}  autores unicos={df.author_hash.nunique()}")

# ---------- 2. VADER ----------
sia = SentimentIntensityAnalyzer()
df["vader_compound"] = df["text"].map(lambda t: sia.polarity_scores(t)["compound"])
df["vader_label"] = np.select([df.vader_compound >= 0.05, df.vader_compound <= -0.05],
                              ["positive", "negative"], "neutral")

# ---------- 3. RoBERTa (ONNX) ----------
tok = Tokenizer.from_file("model/tokenizer.json")
tok.enable_truncation(MAX_TOK)
so = ort.SessionOptions(); so.intra_op_num_threads = 2
sess = ort.InferenceSession("model/model.onnx", so)
enc = tok.encode_batch(df["text"].tolist())
order = np.argsort([len(e.ids) for e in enc])
probs = np.zeros((len(enc), 3), dtype=np.float32)
t0 = time.time(); B = 32
for k in range(0, len(order), B):
    idx = order[k:k + B]
    L = max(len(enc[i].ids) for i in idx)
    ids = np.full((len(idx), L), 1, dtype=np.int64)  # pad id = 1 (RoBERTa)
    att = np.zeros((len(idx), L), dtype=np.int64)
    for r, i in enumerate(idx):
        n = len(enc[i].ids); ids[r, :n] = enc[i].ids; att[r, :n] = 1
    lo = sess.run(None, {"input_ids": ids, "attention_mask": att})[0]
    e = np.exp(lo - lo.max(1, keepdims=True)); probs[idx] = e / e.sum(1, keepdims=True)
    if k % (B * 40) == 0:
        print(f"  {k}/{len(order)}  {time.time()-t0:.0f}s", flush=True)
df[["p_neg", "p_neu", "p_pos"]] = probs
df["rob_label"] = [LABELS[i] for i in probs.argmax(1)]
df["rob_score"] = df["p_pos"] - df["p_neg"]  # polaridade continua [-1, 1]
df["truncated"] = [len(e.ids) >= MAX_TOK for e in enc]
print(f"RoBERTa: {time.time()-t0:.0f}s")

# ---------- 4. temas (dicionario de sintomas/assuntos) ----------
THEMES = {
    "Fogachos/suores": r"hot flash|hot flush|night sweat|flashes|sweats",
    "Sono/insonia": r"\bsleep|insomnia|wake up at|waking up",
    "Ansiedade/humor": r"anxiety|anxious|depress|mood|rage|panic|irritab",
    "Nevoa mental": r"brain fog|memory|forget|concentrat",
    "Peso/corpo": r"weight|belly|bloat",
    "Dor articular/muscular": r"joint|frozen shoulder|aches|muscle pain|stiff",
    "Sangramento/ciclo": r"period|bleed|spotting|cycle",
    "Terapia hormonal (HRT)": r"\bhrt\b|\bmht\b|estrogen|estradiol|progesterone|testosterone|patch|gel",
    "Medico/atendimento": r"doctor|\bgp\b|\bobgyn\b|gyno|appointment|dismiss",
    "Saude urogenital": r"vaginal|dryness|\buti\b|bladder|vaginal estrogen",
}
low = df["text"].str.lower()
for th, pat in THEMES.items():
    df["t_" + th] = low.str.contains(pat, regex=True)

# ---------- 5. metricas ----------
M = {"n_raw": int(n_raw), "n_clean": int(len(df)), "n_authors": int(df.author_hash.nunique()),
     "period": [str(df.date.min()), str(df.date.max())],
     "body_removed_pct": float(df.body_removed.mean()), "truncated_pct": float(df.truncated.mean()),
     "median_words": float(df.n_words.median())}
M["dist_vader"] = df.vader_label.value_counts(normalize=True).round(4).to_dict()
M["dist_roberta"] = df.rob_label.value_counts(normalize=True).round(4).to_dict()
M["agreement"] = float((df.vader_label == df.rob_label).mean())
M["kappa"] = float(cohen_kappa_score(df.vader_label, df.rob_label))
M["spearman_continuous"] = float(df[["vader_compound", "rob_score"]].corr("spearman").iloc[0, 1])
cm = confusion_matrix(df.rob_label, df.vader_label, labels=LABELS)
M["confusion_rob_rows_vader_cols"] = cm.tolist()
# divergencia por tamanho do texto
df["len_bin"] = pd.qcut(df.n_words, 4, labels=["Q1 curto", "Q2", "Q3", "Q4 longo"])
M["agreement_by_length"] = df.groupby("len_bin", observed=True).apply(
    lambda g: round(float((g.vader_label == g.rob_label).mean()), 4)).to_dict()

fl = df.link_flair_text.fillna("(sem flair)")
top_fl = fl.value_counts().head(12).index
M["by_flair"] = (df.assign(flair=fl)[fl.isin(top_fl)].groupby("flair")
                 .agg(n=("id", "size"), neg=("rob_label", lambda s: (s == "negative").mean()),
                      pos=("rob_label", lambda s: (s == "positive").mean()),
                      mean_score=("rob_score", "mean"))
                 .sort_values("mean_score").round(3).reset_index().to_dict("records"))
th_rows = []
for th in THEMES:
    g = df[df["t_" + th]]
    th_rows.append({"tema": th, "n": int(len(g)), "pct_posts": round(len(g) / len(df), 3),
                    "neg": round(float((g.rob_label == "negative").mean()), 3),
                    "pos": round(float((g.rob_label == "positive").mean()), 3),
                    "mean_score": round(float(g.rob_score.mean()), 3)})
M["by_theme"] = sorted(th_rows, key=lambda r: r["mean_score"])
M["baseline_mean_score"] = round(float(df.rob_score.mean()), 3)
M["by_month"] = (df.groupby("month").agg(n=("id", "size"), neg=("rob_label", lambda s: (s == "negative").mean()),
                                          mean_score=("rob_score", "mean")).round(3).reset_index().to_dict("records"))
# engajamento x sentimento
M["engagement"] = (df.groupby("rob_label").agg(median_score=("score", "median"),
                   median_comments=("num_comments", "median")).to_dict("index"))
# HRT vs nao-HRT (exploratorio)
h = df["t_Terapia hormonal (HRT)"]
M["hrt_vs_rest"] = {"hrt_mean": round(float(df[h].rob_score.mean()), 3),
                    "rest_mean": round(float(df[~h].rob_score.mean()), 3)}
from scipy.stats import mannwhitneyu
M["hrt_vs_rest"]["mannwhitney_p"] = float(mannwhitneyu(df[h].rob_score, df[~h].rob_score).pvalue)

json.dump(M, open("out/metrics.json", "w"), indent=2, ensure_ascii=False, default=str)
keep = ["id", "created_utc", "month", "link_flair_text", "score", "num_comments", "n_words", "truncated",
        "vader_compound", "vader_label", "p_neg", "p_neu", "p_pos", "rob_score", "rob_label"] + ["t_" + t for t in THEMES]
df[keep].to_csv("out/posts_scored.csv", index=False)
# amostra estratificada p/ anotacao humana (padrao-ouro), com texto, sem autor
amostra = (df.groupby("rob_label", group_keys=False).apply(lambda g: g.sample(min(len(g), 100), random_state=42)))
amostra = amostra.sample(frac=1, random_state=1)[["id", "text"]].assign(rotulo_anotador_1="", rotulo_anotador_2="")
amostra.to_csv("out/amostra_anotacao_300.csv", index=False)
df.to_pickle("out/df.pkl")
print(json.dumps({k: M[k] for k in ["n_clean", "dist_vader", "dist_roberta", "agreement", "kappa", "spearman_continuous"]}, indent=1))
