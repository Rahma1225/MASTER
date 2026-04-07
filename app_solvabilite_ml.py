import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path

# ── NOUVEAU : imports ML ──────────────────────────────────────────────────────
from sklearn.ensemble         import RandomForestClassifier
from sklearn.linear_model     import LogisticRegression
from sklearn.model_selection  import train_test_split, cross_val_score
from sklearn.metrics          import (classification_report, confusion_matrix,
                                      accuracy_score, roc_auc_score, roc_curve)
from sklearn.preprocessing    import StandardScaler
from sklearn.pipeline         import Pipeline
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────
# CONFIG  (identique à l'ancien)
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Solvabilité Clients",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

SEUIL_TAUX  = 0.80
SEUIL_DELAI = 30

# Features utilisées par le modèle ML
FEATURES = ["TOTAL_FACTURE", "TOTAL_REGLE", "NB_FACTURES",
            "DELAI_MOYEN_PAIEMENT_J", "TAUX_REGLEMENT"]

# ─────────────────────────────────────────────
# CHARGEMENT  (identique à l'ancien)
# ─────────────────────────────────────────────
@st.cache_data
def load_data(path):
    xl      = pd.ExcelFile(path)
    df_fac  = pd.read_excel(xl, sheet_name="Factures_clean")
    df_reg  = pd.read_excel(xl, sheet_name="Reglements_clean")
    df_solv = pd.read_excel(xl, sheet_name="Features_Solvabilite")
    return df_fac, df_reg, df_solv


# ── NOUVEAU : entraînement des deux modèles ───────────────────────────────────
@st.cache_resource
def train_models(df_solv: pd.DataFrame):
    """
    Entraîne Random Forest ET Régression Logistique sur les features solvabilité.
    @st.cache_resource : le modèle n'est entraîné qu'une seule fois (pas à chaque clic).
    Retourne les deux pipelines entraînés + les données de test pour les métriques.
    """
    df = df_solv.dropna(subset=FEATURES + ["SOLVABLE"]).copy()
    X  = df[FEATURES]
    y  = df["SOLVABLE"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # Pipeline Régression Logistique (nécessite une normalisation)
    pipe_lr = Pipeline([
        ("scaler", StandardScaler()),
        ("model",  LogisticRegression(max_iter=1000, random_state=42,
                                      class_weight="balanced"))
    ])

    # Pipeline Random Forest (pas besoin de normalisation)
    pipe_rf = Pipeline([
        ("model", RandomForestClassifier(n_estimators=200, random_state=42,
                                         class_weight="balanced", n_jobs=-1))
    ])

    pipe_lr.fit(X_train, y_train)
    pipe_rf.fit(X_train, y_train)

    return pipe_lr, pipe_rf, X_train, X_test, y_train, y_test
# ─────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────
# SIDEBAR  (identique à l'ancien)
# ─────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/bank-cards.png", width=60)
    st.title("⚙️ Configuration")

    uploaded = st.file_uploader(
        "Charger Data_solvabilite_nettoyee.xlsx", type=["xlsx"]
    )

    st.divider()
    st.subheader("Seuils de décision")
    seuil_taux  = st.slider("Taux de règlement minimum (%)", 0, 100, int(SEUIL_TAUX * 100), 5) / 100
    seuil_delai = st.slider("Délai de paiement max (jours)", 0, 180, SEUIL_DELAI, 5)

    st.divider()
    st.caption("Projet Solvabilité Clients · NIS")

# ─────────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────────
if uploaded is None:
    default = Path(__file__).parent / "Data_solvabilite_nettoyee.xlsx"
    if default.exists():
        df_fac, df_reg, df_solv = load_data(str(default))
    else:
        st.warning("⬅️ Veuillez charger le fichier **Data_solvabilite_nettoyee.xlsx** dans la barre latérale.")
        st.stop()
else:
    df_fac, df_reg, df_solv = load_data(uploaded)

df_solv["SOLVABLE_CUSTOM"] = (
    (df_solv["TAUX_REGLEMENT"] >= seuil_taux) &
    (df_solv["DELAI_MOYEN_PAIEMENT_J"].fillna(9999) <= seuil_delai)
).astype(int)

# ── NOUVEAU : entraîner les modèles dès le chargement ────────────────────────
pipe_lr, pipe_rf, X_train, X_test, y_train, y_test = train_models(df_solv)
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────
# HEADER  (identique)
# ─────────────────────────────────────────────
st.title("💳 Tableau de bord — Solvabilité Clients")
st.markdown("Analyse et test de solvabilité basés sur les données factures & règlements.")
st.divider()

# ─────────────────────────────────────────────
# KPIs GLOBAUX  (identiques)
# ─────────────────────────────────────────────
n_solvable     = int(df_solv["SOLVABLE_CUSTOM"].sum())
n_total        = len(df_solv)
n_non_solvable = n_total - n_solvable
taux_global    = n_solvable / n_total * 100

col1, col2, col3, col4 = st.columns(4)
col1.metric("👥 Total clients",       f"{n_total:,}")
col2.metric("✅ Clients solvables",   f"{n_solvable:,}",     delta=f"{taux_global:.1f} %")
col3.metric("❌ Non solvables",       f"{n_non_solvable:,}", delta=f"{100-taux_global:.1f} %", delta_color="inverse")
col4.metric("📄 Total factures",      f"{len(df_fac):,}")

st.divider()

# ─────────────────────────────────────────────
# ONGLETS  — NOUVEAU : 4 onglets au lieu de 3
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Tester un client",
    "📊 Vue globale",
    "📋 Données",
    "🤖 Modèle ML",          # ← NOUVEAU
])

# ══════════════════════════════════════════════
# TAB 1 — TEST INDIVIDUEL  (identique à l'ancien)
# ══════════════════════════════════════════════
with tab1:
    st.subheader("🔍 Tester la solvabilité d'un client")

    mode = st.radio("Mode de recherche",
                    ["Sélectionner un client existant", "Saisir un nouveau client manuellement"],
                    horizontal=True)

    if mode == "Sélectionner un client existant":
        clients_sorted = sorted(df_solv["CODE_CLIENT"].dropna().unique())
        selected = st.selectbox("Code client", clients_sorted)

        row       = df_solv[df_solv["CODE_CLIENT"] == selected].iloc[0]
        total_fac = row["TOTAL_FACTURE"]
        total_reg = row["TOTAL_REGLE"]
        nb_fac    = int(row["NB_FACTURES"])
        delai     = row["DELAI_MOYEN_PAIEMENT_J"]
        taux      = row["TAUX_REGLEMENT"]
        solvable  = bool(row["SOLVABLE_CUSTOM"])
    else:
        col_a, col_b = st.columns(2)
        total_fac = col_a.number_input("Total facturé (TND)",           min_value=0.0,   value=10000.0, step=100.0)
        total_reg = col_b.number_input("Total réglé (TND)",             min_value=0.0,   value=8500.0,  step=100.0)
        nb_fac    = col_a.number_input("Nombre de factures",            min_value=1,     value=5,       step=1)
        delai     = col_b.number_input("Délai moyen de paiement (j)",   min_value=-365,  value=10,      step=1)

        taux     = (total_reg / total_fac) if total_fac > 0 else 0
        solvable = (taux >= seuil_taux) and (delai <= seuil_delai)
        selected = "Client saisi manuellement"
        row      = None

    st.divider()

    if solvable:
        st.success("## ✅ Client **SOLVABLE**")
        verdict_color = "#2ecc71"
    else:
        st.error("## ❌ Client **NON SOLVABLE**")
        verdict_color = "#e74c3c"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("💰 Total facturé",     f"{total_fac:,.2f} TND")
    c2.metric("💵 Total réglé",       f"{total_reg:,.2f} TND")
    c3.metric("📈 Taux de règlement", f"{taux*100:.1f} %",
              delta="✅ OK" if taux >= seuil_taux else "❌ Insuffisant",
              delta_color="normal" if taux >= seuil_taux else "inverse")
    c4.metric("⏱️ Délai moyen",       f"{delai:.0f} j",
              delta="✅ OK" if delai <= seuil_delai else "❌ Dépassé",
              delta_color="normal" if delai <= seuil_delai else "inverse")

    st.divider()
    col_g1, col_g2 = st.columns(2)

    with col_g1:
        fig_taux = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=round(taux * 100, 1),
            delta={"reference": seuil_taux * 100, "suffix": "%"},
            title={"text": "Taux de règlement (%)"},
            gauge={
                "axis": {"range": [0, 150]},
                "bar": {"color": verdict_color},
                "threshold": {"line": {"color": "black", "width": 3},
                              "thickness": 0.75, "value": seuil_taux * 100},
                "steps": [{"range": [0, seuil_taux * 100],  "color": "#fadbd8"},
                          {"range": [seuil_taux * 100, 150], "color": "#d5f5e3"}],
            },
            number={"suffix": "%"},
        ))
        fig_taux.update_layout(height=300, margin=dict(t=50, b=0, l=20, r=20))
        st.plotly_chart(fig_taux, use_container_width=True)

    with col_g2:
        max_d = max(seuil_delai * 2, abs(delai) + 10, 60)
        fig_delai = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=float(delai),
            delta={"reference": seuil_delai},
            title={"text": "Délai moyen de paiement (jours)"},
            gauge={
                "axis": {"range": [-30, max_d]},
                "bar": {"color": "#e67e22" if delai > seuil_delai else "#2ecc71"},
                "threshold": {"line": {"color": "black", "width": 3},
                              "thickness": 0.75, "value": seuil_delai},
                "steps": [{"range": [-30, seuil_delai], "color": "#d5f5e3"},
                          {"range": [seuil_delai, max_d], "color": "#fadbd8"}],
            },
            number={"suffix": " j"},
        ))
        fig_delai.update_layout(height=300, margin=dict(t=50, b=0, l=20, r=20))
        st.plotly_chart(fig_delai, use_container_width=True)

    if row is not None and mode == "Sélectionner un client existant":
        st.divider()
        st.subheader(f"📂 Historique du client `{selected}`")
        col_h1, col_h2 = st.columns(2)
        with col_h1:
            st.markdown("**Factures**")
            df_fac_client = df_fac[df_fac["CODE_CLIENT"] == selected][
                ["NUM_FACTURE", "DATE_FACTURE", "MONTANT_TTC", "TYPE_DOCUMENT", "TYPE_MONTANT"]
            ].sort_values("DATE_FACTURE", ascending=False)
            st.dataframe(df_fac_client, use_container_width=True, height=250)
        with col_h2:
            st.markdown("**Règlements**")
            df_reg_client = df_reg[df_reg["CODE_CLIENT"] == selected][
                ["REF_REG", "DATE", "MONTANT_REG", "MODE", "DELAI_PAIEMENT_J"]
            ].sort_values("DATE", ascending=False)
            st.dataframe(df_reg_client, use_container_width=True, height=250)

# ══════════════════════════════════════════════
# TAB 2 — VUE GLOBALE  (identique à l'ancien)
# ══════════════════════════════════════════════
with tab2:
    st.subheader("📊 Analyse globale du portefeuille clients")

    col_v1, col_v2 = st.columns(2)
    with col_v1:
        fig_donut = go.Figure(go.Pie(
            labels=["Solvable", "Non solvable"],
            values=[n_solvable, n_non_solvable],
            hole=0.55,
            marker_colors=["#2ecc71", "#e74c3c"],
        ))
        fig_donut.update_layout(title="Répartition Solvable / Non solvable",
                                height=350, legend=dict(orientation="h", yanchor="bottom", y=-0.2),
                                margin=dict(t=50, b=0))
        st.plotly_chart(fig_donut, use_container_width=True)

    with col_v2:
        fig_hist = px.histogram(df_solv, x="TAUX_REGLEMENT", color="SOLVABLE_CUSTOM",
                                color_discrete_map={1: "#2ecc71", 0: "#e74c3c"},
                                labels={"SOLVABLE_CUSTOM": "Solvable"},
                                nbins=40, title="Distribution du taux de règlement")
        fig_hist.add_vline(x=seuil_taux, line_dash="dash", line_color="black",
                           annotation_text=f"Seuil {seuil_taux*100:.0f}%")
        fig_hist.update_layout(height=350, margin=dict(t=50, b=0))
        st.plotly_chart(fig_hist, use_container_width=True)

    col_v3, col_v4 = st.columns(2)
    with col_v3:
        df_delai = df_solv.dropna(subset=["DELAI_MOYEN_PAIEMENT_J"])
        fig_delai2 = px.histogram(df_delai, x="DELAI_MOYEN_PAIEMENT_J", color="SOLVABLE_CUSTOM",
                                  color_discrete_map={1: "#2ecc71", 0: "#e74c3c"},
                                  nbins=50, title="Distribution du délai moyen de paiement")
        fig_delai2.add_vline(x=seuil_delai, line_dash="dash", line_color="black",
                             annotation_text=f"Seuil {seuil_delai} j")
        fig_delai2.update_layout(height=350, margin=dict(t=50, b=0))
        st.plotly_chart(fig_delai2, use_container_width=True)

    with col_v4:
        fig_scatter = px.scatter(
            df_solv.dropna(subset=["DELAI_MOYEN_PAIEMENT_J"]),
            x="TAUX_REGLEMENT", y="DELAI_MOYEN_PAIEMENT_J",
            color="SOLVABLE_CUSTOM", color_discrete_map={1: "#2ecc71", 0: "#e74c3c"},
            hover_data=["CODE_CLIENT", "NB_FACTURES"],
            title="Taux de règlement vs Délai de paiement", opacity=0.7,
        )
        fig_scatter.add_hline(y=seuil_delai, line_dash="dash", line_color="black")
        fig_scatter.add_vline(x=seuil_taux,  line_dash="dash", line_color="black")
        fig_scatter.update_layout(height=350, margin=dict(t=50, b=0))
        st.plotly_chart(fig_scatter, use_container_width=True)

    st.divider()
    st.subheader("⚠️ Top 10 clients non solvables (par montant facturé)")
    top_ns = (
        df_solv[df_solv["SOLVABLE_CUSTOM"] == 0]
        .sort_values("TOTAL_FACTURE", ascending=False)
        .head(10)[["CODE_CLIENT","TOTAL_FACTURE","TOTAL_REGLE","TAUX_REGLEMENT",
                   "DELAI_MOYEN_PAIEMENT_J","NB_FACTURES"]]
        .rename(columns={"CODE_CLIENT":"Client","TOTAL_FACTURE":"Total facturé (TND)",
                         "TOTAL_REGLE":"Total réglé (TND)","TAUX_REGLEMENT":"Taux règlement",
                         "DELAI_MOYEN_PAIEMENT_J":"Délai moyen (j)","NB_FACTURES":"Nb factures"})
    )
    top_ns["Taux règlement"] = (top_ns["Taux règlement"] * 100).round(1).astype(str) + " %"
    st.dataframe(top_ns, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════
# TAB 3 — DONNÉES BRUTES  (identique à l'ancien)
# ══════════════════════════════════════════════
with tab3:
    st.subheader("📋 Données détaillées")

    dataset = st.selectbox("Choisir le tableau", ["Features Solvabilité", "Factures", "Règlements"])

    if dataset == "Features Solvabilité":
        df_show = df_solv.copy()
        df_show["Verdict"] = df_show["SOLVABLE_CUSTOM"].map({1: "✅ Solvable", 0: "❌ Non solvable"})
    elif dataset == "Factures":
        df_show = df_fac.copy()
    else:
        df_show = df_reg.copy()

    search = st.text_input("🔎 Filtrer par code client")
    if search:
        df_show = df_show[df_show["CODE_CLIENT"].astype(str).str.contains(search, case=False)]

    st.dataframe(df_show, use_container_width=True, height=450)
    st.caption(f"{len(df_show):,} lignes affichées")

    csv = df_show.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Télécharger en CSV", csv, "export.csv", "text/csv")


# ══════════════════════════════════════════════
# TAB 4 — MODÈLE ML  ← 100 % NOUVEAU
# ══════════════════════════════════════════════
with tab4:
    st.subheader("🤖 Modèle de Machine Learning — Prédiction de solvabilité")
    st.markdown("Deux modèles sont entraînés et comparés : **Régression Logistique** (baseline) et **Random Forest** (modèle final).")
    st.divider()

    # ── Sélecteur de modèle ───────────────────────────────────────────────────
    model_choice = st.radio(
        "Choisir le modèle à analyser",
        ["🌲 Random Forest", "📉 Régression Logistique"],
        horizontal=True,
    )
    pipe_active = pipe_rf if "Random Forest" in model_choice else pipe_lr
    model_name  = "Random Forest" if "Random Forest" in model_choice else "Régression Logistique"

    # ── Métriques du modèle sélectionné ──────────────────────────────────────
    y_pred      = pipe_active.predict(X_test)
    y_proba     = pipe_active.predict_proba(X_test)[:, 1]
    acc         = accuracy_score(y_test, y_pred)
    auc         = roc_auc_score(y_test, y_proba)
    report_dict = classification_report(y_test, y_pred, output_dict=True)

    st.subheader(f"📊 Performance — {model_name}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("🎯 Accuracy",   f"{acc*100:.1f} %")
    m2.metric("📐 AUC-ROC",    f"{auc:.3f}")
    m3.metric("✅ Précision (solvable)",  f"{report_dict['1']['precision']*100:.1f} %")
    m4.metric("🔁 Rappel (solvable)",     f"{report_dict['1']['recall']*100:.1f} %")

    st.divider()

    col_ml1, col_ml2 = st.columns(2)

    # ── Matrice de confusion ──────────────────────────────────────────────────
    with col_ml1:
        cm = confusion_matrix(y_test, y_pred)
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            color_continuous_scale="Blues",
            labels={"x": "Prédit", "y": "Réel"},
            x=["Non solvable (0)", "Solvable (1)"],
            y=["Non solvable (0)", "Solvable (1)"],
            title="Matrice de confusion",
        )
        fig_cm.update_layout(height=380, margin=dict(t=50, b=0))
        st.plotly_chart(fig_cm, use_container_width=True)

    # ── Courbe ROC ────────────────────────────────────────────────────────────
    with col_ml2:
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(
            x=fpr, y=tpr, mode="lines",
            name=f"{model_name} (AUC = {auc:.3f})",
            line=dict(color="#2E75B6", width=2),
        ))
        fig_roc.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            name="Modèle aléatoire", line=dict(color="gray", dash="dash"),
        ))
        fig_roc.update_layout(
            title="Courbe ROC",
            xaxis_title="Taux de Faux Positifs",
            yaxis_title="Taux de Vrais Positifs",
            height=380, margin=dict(t=50, b=0),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    # ── Importance des features (Random Forest uniquement) ───────────────────
    st.divider()
    if "Random Forest" in model_choice:
        st.subheader("🌟 Importance des features — Random Forest")
        importances = pipe_rf.named_steps["model"].feature_importances_
        df_imp = pd.DataFrame({"Feature": FEATURES, "Importance": importances}) \
                   .sort_values("Importance", ascending=True)

        fig_imp = px.bar(
            df_imp, x="Importance", y="Feature", orientation="h",
            title="Contribution de chaque variable à la décision",
            color="Importance", color_continuous_scale="Blues",
        )
        fig_imp.update_layout(height=350, margin=dict(t=50, b=0), showlegend=False)
        st.plotly_chart(fig_imp, use_container_width=True)
        st.caption("Plus la barre est longue, plus la variable est déterminante dans la prédiction.")
    else:
        # Coefficients pour la régression logistique
        st.subheader("📊 Coefficients — Régression Logistique")
        coefs = pipe_lr.named_steps["model"].coef_[0]
        df_coef = pd.DataFrame({"Feature": FEATURES, "Coefficient": coefs}) \
                    .sort_values("Coefficient", ascending=True)

        fig_coef = px.bar(
            df_coef, x="Coefficient", y="Feature", orientation="h",
            title="Poids de chaque variable dans la décision",
            color="Coefficient", color_continuous_scale="RdBu",
        )
        fig_coef.update_layout(height=350, margin=dict(t=50, b=0), showlegend=False)
        st.plotly_chart(fig_coef, use_container_width=True)

    # ── Comparaison RF vs LR ──────────────────────────────────────────────────
    st.divider()
    st.subheader("⚖️ Comparaison des deux modèles")

    acc_rf  = accuracy_score(y_test, pipe_rf.predict(X_test))
    auc_rf  = roc_auc_score(y_test, pipe_rf.predict_proba(X_test)[:, 1])
    rep_rf  = classification_report(y_test, pipe_rf.predict(X_test), output_dict=True)

    acc_lr  = accuracy_score(y_test, pipe_lr.predict(X_test))
    auc_lr  = roc_auc_score(y_test, pipe_lr.predict_proba(X_test)[:, 1])
    rep_lr  = classification_report(y_test, pipe_lr.predict(X_test), output_dict=True)

    df_compare = pd.DataFrame({
        "Métrique":            ["Accuracy", "AUC-ROC", "Précision (solvable)", "Rappel (solvable)"],
        "🌲 Random Forest":    [f"{acc_rf*100:.1f}%", f"{auc_rf:.3f}",
                                f"{rep_rf['1']['precision']*100:.1f}%",
                                f"{rep_rf['1']['recall']*100:.1f}%"],
        "📉 Régression Log.":  [f"{acc_lr*100:.1f}%", f"{auc_lr:.3f}",
                                f"{rep_lr['1']['precision']*100:.1f}%",
                                f"{rep_lr['1']['recall']*100:.1f}%"],
    })
    st.dataframe(df_compare, use_container_width=True, hide_index=True)

    # ── Prédiction ML en temps réel ───────────────────────────────────────────
    st.divider()
    st.subheader("🔮 Prédire la solvabilité d'un nouveau client avec le ML")
    st.markdown("Saisir les données du client — le modèle ML prédit la probabilité de solvabilité.")

    p1, p2 = st.columns(2)
    p_total_fac = p1.number_input("Total facturé (TND)",         min_value=0.0,  value=10000.0, step=100.0, key="ml_fac")
    p_total_reg = p2.number_input("Total réglé (TND)",           min_value=0.0,  value=8500.0,  step=100.0, key="ml_reg")
    p_nb_fac    = p1.number_input("Nombre de factures",          min_value=1,    value=5,       step=1,     key="ml_nb")
    p_delai     = p2.number_input("Délai moyen de paiement (j)", min_value=-365, value=10,      step=1,     key="ml_del")
    p_taux      = (p_total_reg / p_total_fac) if p_total_fac > 0 else 0

    st.info(f"📈 Taux de règlement calculé automatiquement : **{p_taux*100:.1f} %**")

    if st.button("🚀 Lancer la prédiction ML", type="primary"):
        X_new = pd.DataFrame([[p_total_fac, p_total_reg, p_nb_fac, p_delai, p_taux]],
                             columns=FEATURES)

        proba_rf = pipe_rf.predict_proba(X_new)[0][1]
        proba_lr = pipe_lr.predict_proba(X_new)[0][1]
        pred_rf  = pipe_rf.predict(X_new)[0]
        pred_lr  = pipe_lr.predict(X_new)[0]

        r1, r2 = st.columns(2)

        with r1:
            verdict_rf = "✅ SOLVABLE" if pred_rf == 1 else "❌ NON SOLVABLE"
            color_rf   = "green" if pred_rf == 1 else "red"
            st.markdown(f"### 🌲 Random Forest")
            st.markdown(f"**Verdict : :{color_rf}[{verdict_rf}]**")
            fig_proba_rf = go.Figure(go.Indicator(
                mode="gauge+number",
                value=round(proba_rf * 100, 1),
                title={"text": "Probabilité de solvabilité"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar":  {"color": "#2ecc71" if pred_rf == 1 else "#e74c3c"},
                    "steps": [{"range": [0, 50],  "color": "#fadbd8"},
                               {"range": [50, 100], "color": "#d5f5e3"}],
                    "threshold": {"line": {"color": "black", "width": 3},
                                  "thickness": 0.75, "value": 50},
                },
                number={"suffix": "%"},
            ))
            fig_proba_rf.update_layout(height=280, margin=dict(t=50, b=0))
            st.plotly_chart(fig_proba_rf, use_container_width=True)

        with r2:
            verdict_lr = "✅ SOLVABLE" if pred_lr == 1 else "❌ NON SOLVABLE"
            color_lr   = "green" if pred_lr == 1 else "red"
            st.markdown(f"### 📉 Régression Logistique")
            st.markdown(f"**Verdict : :{color_lr}[{verdict_lr}]**")
            fig_proba_lr = go.Figure(go.Indicator(
                mode="gauge+number",
                value=round(proba_lr * 100, 1),
                title={"text": "Probabilité de solvabilité"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar":  {"color": "#2ecc71" if pred_lr == 1 else "#e74c3c"},
                    "steps": [{"range": [0, 50],  "color": "#fadbd8"},
                               {"range": [50, 100], "color": "#d5f5e3"}],
                    "threshold": {"line": {"color": "black", "width": 3},
                                  "thickness": 0.75, "value": 50},
                },
                number={"suffix": "%"},
            ))
            fig_proba_lr.update_layout(height=280, margin=dict(t=50, b=0))
            st.plotly_chart(fig_proba_lr, use_container_width=True)
