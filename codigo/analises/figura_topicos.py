"""Figura dos tópicos de dúvidas e anseios (rótulos atribuídos pelo autor a partir dos termos de cada tópico NMF).
Rodar depois de analises_v6.py:  python analises/figura_topicos.py
Os rótulos valem para a execução de 02/12/2026 (NMF com random_state=0); se os tópicos mudarem, revise o dicionário.
"""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROT = {
    "duvidas": {1: "Sintomas gerais (ansiedade, névoa, sono, dor)", 9: "Início da TRH e risco de câncer de mama",
                4: "Progesterona (dose e via)", 3: "Estrogênio vaginal", 2: "Dose de estradiol (adesivo, gel)",
                6: "Sangramento e investigação", 8: "Testosterona e libido", 5: "Fogachos e suores",
                10: "Falta de adesivos e troca de marca", 7: "Queda de cabelo e pele"},
    "anseios": {1: "Impacto emocional, trabalho e relações", 2: "Efeitos e ajuste da terapia hormonal",
                9: "Falta de adesivos de estradiol", 4: "Sangramento e investigação", 6: "Saúde vaginal e sexual",
                5: "Fogachos e suores", 8: "Dores articulares e musculares", 3: "Insônia",
                10: "Névoa mental e fadiga", 7: "Queda de cabelo e pele"},
}
COR = {"duvidas": "#257de0", "anseios": "#ec4647"}
TIT = {"duvidas": "Dúvidas (publicações com pergunta, n = 10.298)", "anseios": "Anseios (publicações negativas, n = 6.332)"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True, "savefig.dpi": 300, "savefig.bbox": "tight",
                     "xtick.color": "#666666", "ytick.color": "#191919", "axes.edgecolor": "#666666"})
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, tag in zip(axs, ["duvidas", "anseios"]):
    T = pd.read_csv(f"analises/saida/topicos_{tag}.csv").sort_values("pct_posts")
    T["rotulo"] = T.topico.map(ROT[tag])
    ax.barh(T.rotulo, T.pct_posts, color=COR[tag], height=0.6)
    for y, v in enumerate(T.pct_posts):
        ax.text(v + 0.004, y, f"{v*100:.0f}%", va="center", fontsize=8, color="#191919")
    ax.set_title(TIT[tag], fontsize=10); ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)); ax.set_xlim(0, T.pct_posts.max() * 1.18)
fig.tight_layout(); fig.savefig("analises/figuras/fig_topicos_duvidas_anseios.png")
print("ok")
