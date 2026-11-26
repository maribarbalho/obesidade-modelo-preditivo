"""Obesidade em Dados · auditoria do modelo preditivo.

App em Streamlit: apresenta a auditoria do modelo do Tech Challenge (Fase 4) e
um simulador. Todos os números vêm de `reports/metrics.json`, gerado por
`python -m obesidade.train`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from obesidade.config import FEATURES, LEVEL_LABELS_PT, LEVELS, OBESITY_LEVELS, QUESTIONS_PT, TARGET  # noqa: E402
from obesidade.data import load_raw, prepare  # noqa: E402
from obesidade.model import build_pipeline  # noqa: E402
from obesidade.train import final_estimator  # noqa: E402

# ---------------------------------------------------------------- aparência
# Paleta validada (dataviz validate_palette, modo escuro, fundo #07111f).
C_REAL = "#3987e5"
C_SINT = "#d95926"
C_TERC = "#199e70"
INK = "#cbd5e1"
INK_MUTED = "#94a3b8"
GRID = "#1a2a42"
SEQ = [[0, "#0b1a2e"], [0.5, "#1f5fae"], [1, "#7fb3f5"]]
FONT = "Archivo, system-ui, sans-serif"
PLOTLY_CONFIG = {"displayModeBar": False, "locale": "pt-BR"}

st.set_page_config(
    page_title="Obesidade em Dados · Auditoria do modelo",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Archivo:wght@400;500;600;700&family=Instrument+Serif:ital@0;1&family=JetBrains+Mono:wght@400;500&display=swap');
      html, body, [class*="css"], .stMarkdown, .stText { font-family: 'Archivo', system-ui, sans-serif; }
      .block-container { padding-top: 3.2rem; max-width: 1200px; }
      .eyebrow { font-family: 'JetBrains Mono', monospace; font-size: .78rem; letter-spacing: .14em;
                 text-transform: uppercase; color: #a78bfa; margin-bottom: .4rem; }
      .hero { font-size: clamp(2rem, 4.2vw, 3.2rem); line-height: 1.05; font-weight: 600; color: #f1f5f9; margin: 0 0 .8rem; }
      .hero em { font-family: 'Instrument Serif', Georgia, serif; font-style: italic; font-weight: 400; color: #60a5fa; }
      .lead { font-size: 1.08rem; color: #cbd5e1; max-width: 62ch; }
      .kpi { border: 1px solid #1a2a42; border-radius: 14px; padding: 1.1rem 1.2rem; background: #07111f; height: 100%; }
      .kpi .v { font-size: 2.1rem; font-weight: 600; color: #f1f5f9; line-height: 1.1; }
      .kpi .l { color: #94a3b8; font-size: .9rem; margin-top: .35rem; }
      .kpi .t { font-family: 'JetBrains Mono', monospace; font-size: .72rem; color: #60a5fa; text-transform: uppercase; letter-spacing: .1em; }
      .note { border-left: 3px solid #8b5cf6; padding: .6rem 1rem; background: #0b1626; border-radius: 0 10px 10px 0; color: #cbd5e1; }
      .muted { color: #94a3b8; font-size: .9rem; }
      .stTabs [data-baseweb="tab"] { font-size: 1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def pct(x: float, nd: int = 1) -> str:
    return f"{x * 100:.{nd}f}%".replace(".", ",")


def num(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def style(fig: go.Figure, height: int = 380, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=INK, size=13),
        hoverlabel=dict(bgcolor="#0b1626", bordercolor=GRID, font=dict(family=FONT, color="#f1f5f9")),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
        bargap=0.28,
        bargroupgap=0.08,
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont=dict(color=INK_MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=INK_MUTED))
    return fig


# ---------------------------------------------------------------- dados
@st.cache_data
def load_metrics() -> dict:
    return json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))


@st.cache_resource
def load_model():
    """Treina o modelo final com toda a base (poucos segundos; evita versionar binários)."""
    df = prepare(load_raw())
    y = df[TARGET].map(LEVELS.index)
    return build_pipeline(final_estimator()).fit(df[FEATURES], y)


m = load_metrics()
labels = [LEVEL_LABELS_PT[lv] for lv in LEVELS]

# ---------------------------------------------------------------- abertura
st.markdown('<div class="eyebrow">Obesidade em Dados · Machine Learning</div>', unsafe_allow_html=True)
st.markdown(
    '<h1 class="hero">Um modelo com 83% de acurácia.<br><em>Ele se sustenta fora da base de treino?</em></h1>',
    unsafe_allow_html=True,
)
st.markdown(
    f"""<p class="lead">No Tech Challenge da FIAP, um Random Forest classificou sete níveis de obesidade
    com {pct(m['cv']['geral']['acuracia'])} de acurácia. Esta auditoria refaz o modelo com validação correta
    e separa os {m['base']['reais']} registros de questionário real dos {m['base']['sinteticos']}
    gerados artificialmente que compõem a base.</p>""",
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
kpis = [
    (k1, "Geral", pct(m["cv"]["geral"]["acuracia"]), "acurácia na validação cruzada (5 folds), como no estudo original"),
    (k2, "Registros reais", pct(m["cv"]["reais"]["acuracia"]), "acurácia só nas respostas reais do questionário"),
    (k3, "Referência", pct(m["somente_reais"]["acuracia_classe_majoritaria"]),
     "acerto de quem chuta sempre “peso normal” nos registros reais"),
    (k4, "Detector", num(m["detector_sintetico_auc"]),
     "AUC de um modelo que separa registro real de sintético pelas mesmas variáveis"),
]
for col, tag, val, lab in kpis:
    col.markdown(f'<div class="kpi"><div class="t">{tag}</div><div class="v">{val}</div><div class="l">{lab}</div></div>',
                 unsafe_allow_html=True)

st.write("")
tab1, tab2, tab3, tab4 = st.tabs(["O achado", "Por que acontece", "Simulador", "Método"])

# ---------------------------------------------------------------- 1. achado
with tab1:
    c1, c2 = st.columns([1.15, 1])
    with c1:
        st.subheader("Acerto por nível: real × sintético")
        rec = pd.DataFrame(m["recall_por_nivel"]).set_index("nivel").reindex(LEVELS)
        fig = go.Figure()
        for col, name, color in [("mean_real", "Registros reais", C_REAL), ("mean_sintetico", "Registros sintéticos", C_SINT)]:
            n_col = col.replace("mean", "size")
            fig.add_bar(
                x=labels, y=rec[col], name=name, marker=dict(color=color, cornerradius=4),
                customdata=rec[n_col].fillna(0).astype(int),
                hovertemplate="<b>%{x}</b><br>" + name + ": %{y:.1%}<br>n = %{customdata}<extra></extra>",
            )
        fig.update_yaxes(tickformat=".0%", range=[0, 1.05])
        st.plotly_chart(style(fig), width="stretch", config=PLOTLY_CONFIG)
        st.markdown(
            '<p class="muted">Recall de cada nível nas previsões fora da amostra (validação cruzada). '
            "“Peso normal” não tem nenhum registro sintético.</p>",
            unsafe_allow_html=True,
        )
    with c2:
        st.subheader("De onde vem cada nível")
        base = pd.DataFrame(m["base"]["por_nivel"]).T.reindex(LEVELS)
        fig = go.Figure()
        for col, name, color in [("reais", "Reais", C_REAL), ("sinteticos", "Sintéticos", C_SINT)]:
            fig.add_bar(
                y=labels, x=base[col], name=name, orientation="h",
                marker=dict(color=color, line=dict(color="#03070d", width=2)),
                hovertemplate="<b>%{y}</b><br>" + name + ": %{x}<extra></extra>",
            )
        fig.update_layout(barmode="stack", legend=dict(traceorder="normal"))
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(showgrid=True, gridcolor=GRID)
        st.plotly_chart(style(fig), width="stretch", config=PLOTLY_CONFIG)
        r3 = m["base"]["por_nivel"]["Obesity_Type_III"]
        st.markdown(
            f'<p class="muted">O equilíbrio entre as classes é produto da geração sintética: '
            f'“Obesidade III” tem {r3["reais"]} registros reais e {r3["sinteticos"]} sintéticos.</p>',
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""<div class="note"><b>Leitura.</b> Nos registros sintéticos o modelo acerta {pct(m['cv']['sinteticos']['acuracia'])};
        nos reais, {pct(m['cv']['reais']['acuracia'])}, pouco acima dos {pct(m['somente_reais']['acuracia_classe_majoritaria'])}
        de quem chuta sempre o nível mais comum. A acurácia de {pct(m['cv']['geral']['acuracia'])} mede, sobretudo,
        a capacidade de reproduzir o gerador sintético. Ainda assim, o modelo erra por no máximo um nível em
        {pct(m['cv']['reais']['acerto_ate_1_nivel'])} dos registros reais: ele capta a direção, não o nível exato.</div>""",
        unsafe_allow_html=True,
    )

    st.write("")
    st.subheader("A pergunta do desafio, em formato binário")
    b = m["binario"]
    bc = st.columns(4)
    for col, tag, val, lab in [
        (bc[0], "Geral", pct(b["geral"]["acuracia"]), "acurácia para “tem obesidade (I a III)?”"),
        (bc[1], "Reais", pct(b["reais"]["acuracia"]),
         f"contra {pct(b['reais']['acuracia_classe_majoritaria'])} de quem responde sempre “não”"),
        (bc[2], "Recall nos reais", pct(b["reais"]["recall"]),
         f"dos casos reais de obesidade identificados (prevalência {pct(b['reais']['prevalencia'])})"),
        (bc[3], "AUC nos reais", num(b["reais"]["roc_auc"]), "capacidade de ordenar risco, sem depender do corte"),
    ]:
        col.markdown(f'<div class="kpi"><div class="t">{tag}</div><div class="v">{val}</div><div class="l">{lab}</div></div>',
                     unsafe_allow_html=True)
    st.markdown(
        '<p class="muted" style="margin-top:.8rem">A AUC acima de 0,5 nos registros reais indica algum sinal para ordenar risco, '
        "mas com poucos casos reais de obesidade a estimativa é instável. Um uso clínico exigiria uma base real e maior.</p>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------- 2. por quê
with tab2:
    st.subheader("Padrões que só existem nos dados gerados")
    c1, c2 = st.columns(2)
    with c1:
        g = pd.DataFrame(m["artefatos"]["genero_por_nivel"]).T.reindex(LEVELS)
        share = g["Female"] / (g["Female"] + g["Male"])
        fig = go.Figure(go.Bar(
            y=labels, x=share, orientation="h", marker=dict(color=C_REAL, cornerradius=4),
            text=[pct(v, 0) for v in share], textposition="outside", textfont=dict(color=INK),
            customdata=(g["Female"] + g["Male"]),
            hovertemplate="<b>%{y}</b><br>Mulheres: %{x:.1%}<br>n = %{customdata}<extra></extra>",
        ))
        fig.update_xaxes(tickformat=".0%", range=[0, 1.12], showgrid=True, gridcolor=GRID)
        fig.update_yaxes(autorange="reversed", showgrid=False)
        st.markdown("**Participação de mulheres em cada nível**")
        st.plotly_chart(style(fig, legend=False), width="stretch", config=PLOTLY_CONFIG)
        st.markdown(
            f'<p class="muted">“Obesidade III” tem {g.loc["Obesity_Type_III","Female"]} mulheres e '
            f'{g.loc["Obesity_Type_III","Male"]} homem; “Obesidade II”, {g.loc["Obesity_Type_II","Male"]} homens e '
            f'{g.loc["Obesity_Type_II","Female"]} mulheres. Por isso o gênero aparece como a variável mais importante.</p>',
            unsafe_allow_html=True,
        )
    with c2:
        fc = m["artefatos"]["fcvc_sinteticos_obesidade_iii"]
        st.markdown(
            f"""<div class="kpi" style="margin-top:2.6rem"><div class="t">Consumo de vegetais</div>
            <div class="v">{sum(fc.values())} de {sum(fc.values())}</div>
            <div class="l">registros sintéticos de “Obesidade III” respondem que <b>sempre</b> comem vegetais.
            O modelo aprende que comer vegetais sempre indica obesidade grave: uma associação criada pelo gerador,
            não pelo comportamento das pessoas.</div></div>""",
            unsafe_allow_html=True,
        )
        st.write("")
        a, full = m["sem_genero_fcvc"], m["cv"]
        fig = go.Figure()
        for key, name, color in [("reais", "Registros reais", C_REAL), ("sinteticos", "Registros sintéticos", C_SINT)]:
            vals = [full[key]["acuracia"], a[key]["acuracia"]]
            fig.add_bar(
                x=["Modelo completo", "Sem gênero e vegetais"], y=vals, name=name,
                marker=dict(color=color, cornerradius=4), text=[pct(v) for v in vals],
                textposition="outside", textfont=dict(color=INK),
                hovertemplate="%{x}<br>" + name + ": %{y:.1%}<extra></extra>",
            )
        fig.update_yaxes(tickformat=".0%", range=[0, 1.18])
        st.markdown("**Tirar as duas variáveis afeta quase só os sintéticos**")
        st.plotly_chart(style(fig, height=340), width="stretch", config=PLOTLY_CONFIG)

    imp = pd.DataFrame(m["importancia"]).sort_values("queda_acuracia")
    fig = go.Figure(go.Bar(
        y=imp["rotulo"], x=imp["queda_acuracia"], orientation="h",
        marker=dict(color=C_REAL, cornerradius=4),
        error_x=dict(type="data", array=imp["dp"], color=INK_MUTED, thickness=1),
        hovertemplate="<b>%{y}</b><br>Queda de acurácia: %{x:.3f}<extra></extra>",
    ))
    fig.update_xaxes(showgrid=True, gridcolor=GRID)
    fig.update_yaxes(showgrid=False)
    st.markdown("**Importância por permutação** (queda de acurácia ao embaralhar cada variável, holdout de 20%)")
    st.plotly_chart(style(fig, height=470, legend=False), width="stretch", config=PLOTLY_CONFIG)

# ---------------------------------------------------------------- 3. simulador
OPT = {
    "Gender": {"Female": "Feminino", "Male": "Masculino"},
    "yesno": {"no": "Não", "yes": "Sim"},
    "freq": {"no": "Não", "Sometimes": "Às vezes", "Frequently": "Frequentemente", "Always": "Sempre"},
    "FCVC": {1: "Nunca", 2: "Às vezes", 3: "Sempre"},
    "NCP": {1: "1", 2: "2", 3: "3", 4: "4 ou mais"},
    "CH2O": {1: "Menos de 1 litro", 2: "Entre 1 e 2 litros", 3: "Mais de 2 litros"},
    "FAF": {0: "Nenhuma", 1: "1 a 2 dias", 2: "2 a 4 dias", 3: "4 a 5 dias"},
    "MTRANS": {"Public_Transportation": "Transporte público", "Automobile": "Automóvel",
               "Walking": "Caminhada", "Motorbike": "Moto", "Bike": "Bicicleta"},
}
FIELD_OPTS = {
    "Gender": OPT["Gender"], "family_history": OPT["yesno"], "FAVC": OPT["yesno"], "SMOKE": OPT["yesno"],
    "SCC": OPT["yesno"], "CAEC": OPT["freq"], "CALC": OPT["freq"], "FCVC": OPT["FCVC"], "NCP": OPT["NCP"],
    "CH2O": OPT["CH2O"], "FAF": OPT["FAF"], "MTRANS": OPT["MTRANS"],
}
HABITS = ["FAVC", "FCVC", "NCP", "CAEC", "SMOKE", "CH2O", "SCC", "FAF", "CALC", "MTRANS"]
DEFAULTS = {"Gender": "Female", "family_history": "yes", "FAVC": "yes", "SMOKE": "no", "SCC": "no",
            "CAEC": "Sometimes", "CALC": "Sometimes", "FCVC": 2, "NCP": 3, "CH2O": 2, "FAF": 1,
            "MTRANS": "Public_Transportation"}

with tab3:
    st.markdown(
        '<div class="note"><b>Demonstração, não diagnóstico.</b> O simulador mostra como o modelo reage às respostas, '
        "inclusive aos artefatos descritos na aba anterior. Não use para decisões de saúde.</div>",
        unsafe_allow_html=True,
    )
    st.write("")
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        with st.form("sim"):
            p = {}
            a1, a2, a3 = st.columns(3)
            p["Gender"] = a1.selectbox(QUESTIONS_PT["Gender"], list(OPT["Gender"]), format_func=OPT["Gender"].get)
            p["Age"] = a2.number_input(QUESTIONS_PT["Age"], 14, 61, 26)
            p["Height"] = a3.number_input(QUESTIONS_PT["Height"], 1.45, 1.98, 1.65, step=0.01, format="%.2f")
            for f in ["family_history", "FAVC", "FCVC", "NCP", "CAEC", "SMOKE", "CH2O", "SCC", "FAF", "CALC", "MTRANS"]:
                opts = FIELD_OPTS[f]
                keys = list(opts)
                p[f] = st.selectbox(QUESTIONS_PT[f], keys, index=keys.index(DEFAULTS[f]), format_func=opts.get)
            st.form_submit_button("Calcular", type="primary", width="stretch")

    model = load_model()
    row = pd.DataFrame([p])[FEATURES]
    probs = model.predict_proba(row)[0]
    ob_idx = [LEVELS.index(lv) for lv in OBESITY_LEVELS]
    p_ob = probs[ob_idx].sum()

    with right:
        top = int(probs.argmax())
        r1, r2 = st.columns(2)
        r1.markdown(f'<div class="kpi"><div class="t">Nível mais provável</div><div class="v">{labels[top]}</div>'
                    f'<div class="l">probabilidade estimada de {pct(probs[top], 0)}</div></div>', unsafe_allow_html=True)
        r2.markdown(f'<div class="kpi"><div class="t">Obesidade (I a III)</div><div class="v">{pct(p_ob, 0)}</div>'
                    f'<div class="l">soma das probabilidades dos três níveis de obesidade</div></div>', unsafe_allow_html=True)
        fig = go.Figure(go.Bar(
            x=labels, y=probs, marker=dict(color=[C_REAL if i == top else "#284a78" for i in range(len(LEVELS))], cornerradius=4),
            hovertemplate="<b>%{x}</b><br>%{y:.1%}<extra></extra>",
        ))
        fig.update_yaxes(tickformat=".0%", range=[0, 1])
        st.markdown("**Probabilidade por nível**")
        st.plotly_chart(style(fig, height=320, legend=False), width="stretch", config=PLOTLY_CONFIG)

        # Como o modelo reage se um hábito mudar (mantendo o resto).
        rows = []
        for f in HABITS:
            best = None
            for v in FIELD_OPTS[f]:
                if v == p[f]:
                    continue
                alt = row.copy()
                alt[f] = v
                d = model.predict_proba(alt)[0][ob_idx].sum() - p_ob
                if best is None or abs(d) > abs(best[1]):
                    best = (v, d)
            rows.append({"Hábito": QUESTIONS_PT[f], "Alternativa": FIELD_OPTS[f][best[0]],
                         "Δ p.p.": round(best[1] * 100, 1)})
        sens = pd.DataFrame(rows).sort_values("Δ p.p.", key=abs, ascending=False)
        st.markdown("**Como o modelo reage a cada hábito** (maior variação possível, mantendo o resto)")
        st.dataframe(sens, hide_index=True, width="stretch",
                     column_config={
                         "Hábito": st.column_config.TextColumn(width="medium"),
                         "Alternativa": st.column_config.TextColumn(width="small"),
                         "Δ p.p.": st.column_config.NumberColumn(format="%+.1f", width="small"),
                     })
        st.markdown('<p class="muted">Variação na probabilidade de obesidade, em pontos percentuais. '
                    "Mostra o que o modelo aprendeu, não relações de causa. Se comer vegetais “sempre” "
                    "aumentar a probabilidade de obesidade, é o artefato do gerador descrito na aba anterior.</p>", unsafe_allow_html=True)

# ---------------------------------------------------------------- 4. método
with tab4:
    st.subheader("Pipeline")
    steps = [
        ("Dados", "UCI · 2.111 registros", "77% gerados com SMOTE, segundo a UCI"),
        ("Validação", "Esquema e marcação", "registro real × sintético"),
        ("Preparo", "Escalas arredondadas", "respostas do questionário; sem peso (o alvo vem do IMC)"),
        ("Pipeline", "Pré-processamento", "ColumnTransformer: escala, ordinal, binária e one-hot"),
        ("Modelo", "Random Forest", "validação cruzada estratificada, 5 folds"),
        ("Auditoria", "Real × sintético", "detector, sensibilidade, versão binária"),
        ("Entrega", "metrics.json → app", "um comando reproduz tudo"),
    ]
    cards = "".join(
        f'<div class="step"><div class="t">{i:02d} · {tag}</div><div class="h">{h}</div><div class="d">{d}</div></div>'
        for i, (tag, h, d) in enumerate(steps, 1)
    )
    st.markdown(
        """<style>
        .flow { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px; margin:.4rem 0 1.4rem; }
        .step { border:1px solid #1a2a42; border-top:2px solid #3987e5; border-radius:12px; padding:.8rem .9rem; background:#07111f; }
        .step .t { font-family:'JetBrains Mono',monospace; font-size:.7rem; letter-spacing:.08em; text-transform:uppercase; color:#60a5fa; }
        .step .h { font-weight:600; color:#f1f5f9; margin:.3rem 0 .2rem; }
        .step .d { color:#94a3b8; font-size:.85rem; line-height:1.35; }
        </style>"""
        + f'<div class="flow">{cards}</div>',
        unsafe_allow_html=True,
    )
    st.subheader("O que mudou em relação ao estudo original")
    st.markdown(
        """
- **SMOTE dentro da validação cruzada.** No original, a base era balanceada antes do GridSearch, e os
  pontos sintéticos de um fold vazavam para os outros.
- **Cinco classes próprias viraram um `ColumnTransformer`** do scikit-learn: menos código e o mesmo resultado.
- **XGBoost com 7 classes.** O original declarava `num_class=6`.
- **Métricas além da acurácia:** acurácia balanceada, F1 macro, acerto em até um nível e a versão binária.
- **Recorte real × sintético**, o teste que muda a conclusão.
- **Reprodutível:** um comando gera todas as métricas; o app lê o resultado e treina o modelo ao abrir.
        """
    )
    st.subheader("Comparação de modelos (validação cruzada, 5 folds)")
    comp = pd.DataFrame(m["comparacao"])
    comp["SMOTE"] = comp["smote"].map({True: "Sim", False: "Não"})
    comp = comp.rename(columns={"modelo": "Modelo", "acuracia_media": "Acurácia", "acuracia_dp": "Desvio",
                                "acuracia_balanceada": "Acurácia balanceada", "f1_macro": "F1 macro"})
    st.dataframe(
        comp[["Modelo", "SMOTE", "Acurácia", "Desvio", "Acurácia balanceada", "F1 macro"]],
        hide_index=True, width="stretch",
        column_config={c: st.column_config.NumberColumn(format="percent")
                       for c in ["Acurácia", "Desvio", "Acurácia balanceada", "F1 macro"]},
    )
    st.markdown(
        f'<p class="muted">Referência de chute pela classe mais frequente: {pct(m["baseline_classe_majoritaria"])}. '
        "O SMOTE quase não muda o resultado porque a base já vem balanceada.</p>",
        unsafe_allow_html=True,
    )

st.divider()
st.markdown(
    '<p class="muted">Mariana Barbalho · '
    '<a href="https://maribarbalho.github.io/projetos/analise-obesidade">Case no portfólio</a> · '
    '<a href="https://github.com/maribarbalho/obesidade-modelo-preditivo">Código no GitHub</a> · '
    'Dados: <a href="https://archive.ics.uci.edu/dataset/544/">UCI Estimation of Obesity Levels</a> (CC BY 4.0)</p>',
    unsafe_allow_html=True,
)
