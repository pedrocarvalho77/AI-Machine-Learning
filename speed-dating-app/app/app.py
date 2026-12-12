from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn import tree
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------- variáveis
FEATURES_RED = ["id", "partner", "age", "age_o", "goal", "date", "go_out",
                "int_corr", "length", "met", "like", "prob"]
MINE_ABOUT_PARTNER = ["attractive_partner", "sincere_partner", "intelligence_partner",
                      "funny_partner", "ambition_partner", "shared_interests_partner"]
PARTNER_ABOUT_ME = ["attractive_o", "sincere_o", "intelligence_o",
                    "funny_o", "ambitious_o", "shared_interests_o"]
RATINGS = MINE_ABOUT_PARTNER + PARTNER_ABOUT_ME
# decision e decision_o ficam de fora de propósito: juntas dão o match (fuga de informação).
FEATURES_FULL = ["age", "age_o", "goal", "date", "go_out", "int_corr", "length", "met",
                 "like", "prob"] + RATINGS

DATASETS = {
    "Reduzido (o do trabalho)": {
        "file": "speedDating_trab.csv", "features": FEATURES_RED,
        "about": "12 colunas, as do trabalho de IA (inclui id e partner).",
    },
    "Original (completo)": {
        "file": "speedDating_completo.csv", "features": FEATURES_FULL,
        "about": "22 variáveis: as do trabalho mais as notas que deste ao parceiro e as que ele te deu. "
                 "Ficam de fora decision, decision_o, id e partner.",
    },
}

ATTRS = ["Atração", "Sinceridade", "Inteligência", "Humor", "Ambição", "Interesses em comum"]
LABELS = {
    "id": "O teu ID (no dataset)", "partner": "ID do parceiro (no dataset)",
    "age": "A tua idade", "age_o": "Idade do parceiro",
    "goal": "O teu objetivo no evento", "date": "Em geral, com que frequência vais a encontros?",
    "go_out": "Em geral, com que frequência sais?", "int_corr": "Quanto os vossos interesses coincidem",
    "length": "Os 4 minutos de conversa foram...", "met": "Já conhecias o parceiro?",
    "like": "Quanto gostaste do parceiro (0 a 10)",
    "prob": "Achas que ele gostou de ti? (0 a 10)",
}
FREQ = {1: "Várias vezes por semana", 2: "Cerca de 2 vezes por semana", 3: "Cerca de 1 vez por semana",
        4: "Cerca de 2 vezes por mês", 5: "Cerca de 1 vez por mês", 6: "Várias vezes por ano",
        7: "Quase nunca"}
# Campos que são códigos (não quantidades): mostrados como listas com texto.
CODES = {
    "goal": {1: "Passar uma noite divertida", 2: "Conhecer novas pessoas", 3: "Conseguir um encontro",
             4: "Procurar uma relação séria", 5: "Dizer que fui", 6: "Outro"},
    "date": FREQ,
    "go_out": FREQ,
    "length": {1: "Demasiado curto", 2: "Demasiado longo", 3: "Adequado"},
    "met": {0: "Não", 1: "Sim"},
}
# Palavras -> correlação real (percentis do dataset: 5% = -0,34, 25% = -0,02, 50% = 0,21, 75% = 0,43, 95% = 0,65)
INT_CORR = {-0.35: "Muito diferentes", 0.0: "Pouco parecidos", 0.2: "Parecidos",
            0.45: "Bastante parecidos", 0.65: "Muito parecidos"}
HELP = {
    "id": "O teu identificador no dataset.",
    "partner": "O identificador do parceiro no dataset.",
    "age": "A tua idade (18 a 55).",
    "age_o": "A idade do parceiro (18 a 55).",
    "goal": "O teu principal motivo para ir ao evento de speed dating.",
    "date": "Hábito teu na vida em geral, não sobre este parceiro: com que frequência vais a encontros.",
    "go_out": "Hábito teu na vida em geral: com que frequência sais, mesmo sem ser a encontros.",
    "int_corr": "No dataset é uma correlação entre -1 e 1. Aqui escolhes em palavras e a app usa os valores "
                "típicos dos dados reais (metade dos encontros fica entre -0,02 e 0,43).",
    "length": "O que achaste dos 4 minutos de conversa.",
    "met": "Já conhecias o parceiro antes do evento?",
    "like": "Quanto gostaste do parceiro: 0 = nada, 10 = muito.",
    "prob": "Quão provável achas que o parceiro gostou de ti: 0 = nada, 10 = muito.",
}
for cols_, lbl_, txt_ in ((MINE_ABOUT_PARTNER, ATTRS, "Nota que deste ao parceiro em {}"),
                          (PARTNER_ABOUT_ME, ATTRS, "Nota que o parceiro te deu em {}")):
    for c_, a_ in zip(cols_, lbl_):
        LABELS[c_] = a_
        HELP[c_] = txt_.format(a_.lower()) + " (0 a 10)."

# Passos do assistente: (nome curto, título, campos). Os passos sem campos no dataset escolhido saltam.
ROWS = [
    ("Sobre ti", "Sobre ti", ["id", "age", "goal", "date", "go_out"]),
    ("Parceiro", "Sobre o parceiro", ["partner", "age_o"]),
    ("Encontro", "Durante o encontro", ["like", "prob", "int_corr", "length", "met"]),
    ("As tuas notas", "As notas que deste ao parceiro (0 a 10)", MINE_ABOUT_PARTNER),
    ("Notas do parceiro", "As notas que o parceiro te deu (0 a 10)", PARTNER_ABOUT_ME),
]

st.set_page_config(page_title="Speed Dating: previsão de match", layout="wide")


# ---------------------------------------------------------------- dados e modelos
@st.cache_data
def load_data(ds):
    cfg = DATASETS[ds]
    df = pd.read_csv(ROOT / cfg["file"])
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    for c in cfg["features"] + ["match"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in RATINGS:  # no ficheiro original há alguns 10,5 e 11 numa escala de 0 a 10
        if c in df:
            df[c] = df[c].clip(0, 10)
    return df.dropna(subset=["match"])


KINDS = ["Árvore de Decisão (CART)", "Regressão logística", "Gradient boosting", "Naive Bayes (Gaussiano)"]


def build_model(kind, depth, balanced, calibrate=False):
    steps = [SimpleImputer(strategy="mean")]
    if kind == "Árvore de Decisão (CART)":
        est = tree.DecisionTreeClassifier(
            max_depth=depth or None,
            class_weight="balanced" if balanced else None,
            random_state=42)
    elif kind == "Regressão logística":
        steps.append(StandardScaler())  # a logística precisa de variáveis na mesma escala
        est = LogisticRegression(max_iter=1000)
    elif kind == "Gradient boosting":
        est = HistGradientBoostingClassifier(random_state=42)
    else:
        est = GaussianNB()
    pipe = make_pipeline(*steps, est)
    # Calibração isotónica com validação cruzada interna: faz com que "30%" signifique ~30% de matches.
    return CalibratedClassifierCV(pipe, method="isotonic", cv=3) if calibrate else pipe


@st.cache_resource(show_spinner="A treinar o modelo...")
def fit_model(ds, kind, depth, balanced, cols, calibrate):
    df = load_data(ds)
    m = build_model(kind, depth, balanced, calibrate)
    m.fit(df[list(cols)], df["match"].astype(int))
    return m


def metrics_row(y, pred):
    return {"Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred), "F1": f1_score(y, pred)}


@st.cache_data(show_spinner="A avaliar o modelo (hold-out e 5-fold)...")
def evaluate(ds, kind, depth, balanced, cols, calibrate):
    """Devolve as probabilidades previstas (classe match), não as classes: o corte aplica-se depois."""
    df = load_data(ds)
    X, y = df[list(cols)], df["match"].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    p_ho = build_model(kind, depth, balanced, calibrate).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    p_cv = cross_val_predict(build_model(kind, depth, balanced, calibrate), X, y, cv=kf,
                             method="predict_proba")[:, 1]
    return (y_te.to_numpy(), p_ho), (y.to_numpy(), p_cv)


def best_threshold(y, p):
    """Corte (entre 0,05 e 0,95) que maximiza o F1."""
    grid = np.linspace(0.05, 0.95, 91)
    return float(grid[int(np.argmax([f1_score(y, p >= t, zero_division=0) for t in grid]))])


def show_cm(y, pred):
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ConfusionMatrixDisplay(confusion_matrix(y, pred), display_labels=[0, 1]).plot(ax=ax, colorbar=False)
    st.pyplot(fig)
    plt.close(fig)


def show_calibration(y, p):
    frac, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfeita")
    ax.plot(mean_pred, frac, "o-", label="Modelo")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Probabilidade prevista")
    ax.set_ylabel("Fração real de matches")
    ax.legend(fontsize=7)
    st.pyplot(fig)
    plt.close(fig)


def default_for(c, df):
    """Valor inicial de um campo: a mediana do dataset, ajustada ao tipo de controlo."""
    col = df[c]
    med = float(col.median())
    if c in CODES:
        return int(med) if int(med) in CODES[c] else next(iter(CODES[c]))
    if c in RATINGS or c in ("like", "prob"):
        return int(round(med))
    if c == "int_corr":
        return min(INT_CORR, key=lambda v: abs(v - med))
    if c in ("age", "age_o"):
        return int(med)
    opts = sorted(int(v) for v in col.dropna().unique())  # id / partner
    return int(med) if int(med) in opts else opts[0]


def field(c, df):
    """Cria o widget de um campo, guarda a resposta e devolve-a.

    O Streamlit apaga o estado dos widgets que não são desenhados numa execução. Como o assistente
    só mostra um passo de cada vez, as respostas ficam em st.session_state["vals"] e o widget é
    repreenchido a partir daí quando voltas a um passo.
    """
    key = f"in_{c}"
    if key not in st.session_state:
        st.session_state[key] = st.session_state["vals"].get(c, default_for(c, df))
    col = df[c]
    if c in CODES:
        v = st.selectbox(LABELS[c], list(CODES[c]), help=HELP[c], key=key,
                         format_func=lambda x, c=c: CODES[c][x])
    elif c in RATINGS or c in ("like", "prob"):  # notas de 0 a 10: escolher, não escrever
        v = st.select_slider(LABELS[c], options=list(range(11)), help=HELP[c], key=key,
                             format_func=lambda x: {0: "0 (nada)", 10: "10 (muito)"}.get(x, str(x)))
    elif c == "int_corr":
        if st.session_state[key] not in INT_CORR:  # valor guardado por uma versão anterior do slider
            st.session_state[key] = min(INT_CORR, key=lambda x: abs(x - st.session_state[key]))
        v = st.select_slider(LABELS[c], options=list(INT_CORR), help=HELP[c], key=key,
                             format_func=lambda x: INT_CORR[x])
    elif c in ("age", "age_o"):
        v = st.slider(LABELS[c], int(col.min()), int(col.max()), step=1, help=HELP[c], key=key)
    else:  # id / partner: lista dos valores que existem no dataset
        v = st.selectbox(LABELS[c], sorted(int(x) for x in col.dropna().unique()), help=HELP[c], key=key)
    st.session_state["vals"][c] = v
    return v


def show_value(c, v):
    if c in CODES:
        return CODES[c][v]
    if c == "int_corr":
        return INT_CORR.get(v, f"{v:g}")
    return f"{v:g}"


# ---------------------------------------------------------------- barra lateral
with st.sidebar:
    st.header("Dados")
    ds = st.radio("Dataset", list(DATASETS), help="Escolhe com que dados o modelo é treinado.")
    st.caption(DATASETS[ds]["about"])

    st.header("Modelo")
    kind = st.radio("Algoritmo", KINDS)
    depth, balanced = 0, False
    if kind.startswith("Árvore"):
        depth = st.slider("Profundidade máxima (0 = sem limite)", 0, 15, 5)
        balanced = st.checkbox("Classes balanceadas", value=True)
    calibrate = st.checkbox("Calibrar probabilidades", value=True,
                            help="Ajusta as probabilidades para que 30% queira dizer cerca de 30% de matches "
                                 "nos casos parecidos. Sem isto, o CART balanceado dá valores inflacionados.")
    auto_thr = st.checkbox("Corte automático (maximiza o F1)", value=True,
                           help="O corte é a probabilidade a partir da qual a app diz «match».")
    manual_thr = 0.5
    if not auto_thr:
        manual_thr = st.slider("Corte de decisão", 0.05, 0.95, 0.5, step=0.01,
                               help="Prevê «match» quando a probabilidade for igual ou superior a este valor.")

    features = DATASETS[ds]["features"]
    if ds.startswith("Reduzido"):
        use_ids = st.checkbox("Usar id/partner como variáveis", value=False,
                              help="No trabalho original entram, mas identificam pessoas e não generalizam.")
        cols = tuple(features if use_ids else [f for f in features if f not in ("id", "partner")])
    else:
        cols = tuple(features)

df = load_data(ds)

st.title("Speed Dating: vai haver match?")
st.caption("Trabalho prático de IA (FCUP) transformado em app. "
           f"Dataset «{ds}»: {len(df)} encontros, só ~{df['match'].mean():.0%} resultaram em match.")

(y_ho, p_ho), (y_cv, p_cv) = evaluate(ds, kind, depth, balanced, cols, calibrate)
thr = best_threshold(y_cv, p_cv) if auto_thr else manual_thr

tab_pred, tab_eval, tab_tree, tab_data = st.tabs(["Previsão", "Avaliação", "Árvore", "Dados"])

with tab_pred:
    ss = st.session_state
    ss.setdefault("vals", {})
    active = [(short, title, [c for c in members if c in cols]) for short, title, members in ROWS]
    active = [a for a in active if a[2]]
    steps = [(f"{i + 1}. {short}", title, members) for i, (short, title, members) in enumerate(active)]
    steps.append((f"{len(steps) + 1}. Resultado", "Resultado", None))
    names = [s[0] for s in steps]
    if ss.get("step_ctl") not in names:  # primeira visita, ou o dataset mudou os passos
        ss["step_ctl"] = names[0]
    idx = names.index(ss["step_ctl"])
    last = len(steps) - 1

    def go(delta):
        ss["step_ctl"] = names[idx + delta]

    def restart():
        for k in [k for k in ss if k.startswith("in_")]:
            del ss[k]
        ss["vals"] = {}
        ss["step_ctl"] = names[0]

    st.radio("Passos", names, key="step_ctl", horizontal=True, label_visibility="collapsed")
    st.progress(idx / last, text=f"Passo {idx + 1} de {last + 1}")
    _, title, members = steps[idx]

    if members is not None:
        st.subheader(title)
        n = len(members)
        ncols = 1 if n <= 3 else 2 if n <= 5 else 3
        grid = st.columns(ncols)
        for j, c in enumerate(members):
            with grid[j % ncols]:
                field(c, df)
    else:
        vals = {c: ss["vals"].get(c, default_for(c, df)) for c in cols}
        row = pd.DataFrame([vals])[list(cols)]
        model = fit_model(ds, kind, depth, balanced, cols, calibrate)
        proba = model.predict_proba(row)[0][list(model.classes_).index(1)]
        st.metric("Probabilidade de match", f"{proba:.0%}")
        if proba >= thr:
            st.success("Previsão: match")
        else:
            st.info("Previsão: sem match")
        st.caption(f"Diz «match» a partir de {thr:.0%} ({'corte automático' if auto_thr else 'corte manual'}). "
                   "Demonstração educativa: o melhor F1 deste problema ronda 0,4 a 0,5.")
        with st.expander("Ver as tuas respostas"):
            st.dataframe(pd.DataFrame(
                [(t, LABELS[c], show_value(c, vals[c])) for _, t, ms in active for c in ms],
                columns=["Secção", "Campo", "Resposta"]), hide_index=True)

    b1, b2, _ = st.columns([2, 2, 3])
    b1.button("← Anterior", on_click=go, args=(-1,), disabled=idx == 0, key="prev",
              use_container_width=True)
    if idx == last:
        b2.button("Recomeçar", on_click=restart, key="restart", use_container_width=True)
    else:
        b2.button("Ver resultado →" if idx == last - 1 else "Seguinte →", on_click=go, args=(1,),
                  type="primary", key="next", use_container_width=True)

with tab_eval:
    st.dataframe(pd.DataFrame({"Hold-out 70/30": metrics_row(y_ho, p_ho >= thr),
                               "5-fold CV": metrics_row(y_cv, p_cv >= thr)}).T.style.format("{:.3f}"))
    st.caption(f"Corte de decisão: {thr:.2f} ({'automático' if auto_thr else 'manual'}). "
               + ("O corte automático foi escolhido nos mesmos dados do 5-fold, por isso os números "
                  "são um pouco otimistas." if auto_thr else ""))
    a, b, c = st.columns(3)
    with a:
        st.caption("Matriz de confusão (hold-out)")
        show_cm(y_ho, p_ho >= thr)
    with b:
        st.caption("Matriz de confusão (5-fold CV)")
        show_cm(y_cv, p_cv >= thr)
    with c:
        st.caption("Calibração (5-fold CV)" + (" — probabilidades calibradas" if calibrate else " — sem calibrar"))
        show_calibration(y_cv, p_cv)
    st.info("Com ~16% de matches, a accuracy engana: olha para Precision, Recall e F1. "
            "Na curva de calibração, quanto mais perto da linha tracejada, mais fiáveis são as percentagens.")

with tab_tree:
    if kind.startswith("Árvore"):
        model = fit_model(ds, kind, depth, balanced, cols, False)  # a árvore desenhada não é calibrada
        shown = st.slider("Níveis a mostrar", 1, 6, 3)
        fig, ax = plt.subplots(figsize=(18, 8))
        tree.plot_tree(model[-1], max_depth=shown, feature_names=list(cols),
                       class_names=["0", "1"], filled=True, rounded=True, fontsize=7, ax=ax)
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.write("A árvore só existe para o modelo CART. Escolhe-o na barra lateral.")

with tab_data:
    st.write("Distribuição das classes")
    st.bar_chart(df["match"].astype(int).value_counts().rename({0: "sem match", 1: "match"}))
    st.dataframe(df.head(200))
