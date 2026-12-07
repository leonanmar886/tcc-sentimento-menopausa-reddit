import pandas as pd, json, numpy as np
df = pd.read_pickle("out/df.pkl")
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
low = df.text.str.lower(); rows=[]
for th,p in THEMES.items():
    m = low.str.contains(p, regex=True); g = df[m]
    rows.append(dict(tema=th, n=int(m.sum()), pct=round(m.mean(),3), neg=round((g.rob_label=="negative").mean(),3),
                     pos=round((g.rob_label=="positive").mean(),3), score=round(g.rob_score.mean(),3)))
T = pd.DataFrame(rows).sort_values("score"); print(T.to_string(index=False))
print("baseline", round(df.rob_score.mean(),3), "neg", round((df.rob_label=='negative').mean(),3))
T.to_csv("out/temas.csv", index=False)
# exemplos de divergencia (so para leitura interna; nao vai para o documento)
d = df[(df.vader_label=="positive")&(df.rob_label=="negative")].sample(6, random_state=3)
for t in d.text: print("---", t[:300])
d = df[(df.vader_label=="negative")&(df.rob_label=="neutral")].sample(4, random_state=3)
for t in d.text: print("===", t[:250])
# negativo vs comentários
print(df.groupby("rob_label").num_comments.describe()[["count","50%","mean"]])
from scipy.stats import mannwhitneyu
print("MW neg vs rest comments p=", mannwhitneyu(df[df.rob_label=='negative'].num_comments, df[df.rob_label!='negative'].num_comments).pvalue)
