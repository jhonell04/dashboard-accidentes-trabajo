"""
==============================================================================
 DASHBOARD · Accidentes de Trabajo en el Perú (MTPE - Sistema SAT)
 Trabajo Final · Minería de Datos · UNMSM-FISI · 2026-I

 4 paneles:
   1. EDA + Clustering   (K-means, codo, silueta, DBSCAN)
   2. Predictivo         (5 modelos, matriz de confusión, SHAP)
   3. Pronóstico         (series temporales, MAPE y RMSE)
   4. CRUD de consultas  (crear, listar, editar, eliminar)

 Ejecutar:  streamlit run app.py
==============================================================================
"""
import os
import sqlite3
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ─────────────────────────────────────────────────────────────── CONFIGURACIÓN
st.set_page_config(page_title="Accidentes de Trabajo · MTPE",
                   page_icon="🏭", layout="wide")

GRANATE, DORADO, AZUL, VERDE, GRIS = "#7a1128", "#d4a72c", "#3b6ea5", "#2e7d5b", "#6b6b6b"
PALETA = [GRANATE, DORADO, AZUL, VERDE, GRIS, "#b5651d"]
TEMPLATE = "plotly_white"

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data set")
DB = os.path.join(BASE, "consultas.db")

st.markdown(f"""
<style>
  .main .block-container {{ padding-top: 2rem; }}
  h1, h2, h3 {{ color: {GRANATE}; }}
  [data-testid="stMetricValue"] {{ color: {GRANATE}; font-weight: 700; }}
</style>
""", unsafe_allow_html=True)


# ───────────────────────────────────────────────────────────────── CARGA DE DATOS
@st.cache_data
def cargar_datos():
    return pd.read_parquet(os.path.join(DATA, "datos.parquet"))


@st.cache_data
def cargar_clusters():
    ruta = os.path.join(DATA, "clusters_panel1.csv")
    return pd.read_csv(ruta) if os.path.exists(ruta) else None


@st.cache_data
def cargar_pronostico():
    p = os.path.join(DATA, "pronostico_panel3.csv")
    m = os.path.join(DATA, "metricas_panel3.csv")
    if not os.path.exists(p):
        return None, None
    pron = pd.read_csv(p, parse_dates=["PERIODO"])
    met = pd.read_csv(m, index_col=0) if os.path.exists(m) else None
    return pron, met


@st.cache_resource
def cargar_modelo():
    import joblib
    ruta = os.path.join(BASE, "models", "modelo_panel2.pkl")
    return joblib.load(ruta) if os.path.exists(ruta) else None


@st.cache_data
def tasas_riesgo(_df):
    """Tasas históricas aprendidas del periodo de entrenamiento (2018-2021)."""
    tr = _df[(_df["ANIOS"] >= 2018) & (_df["ANIOS"] <= 2021)]
    return {
        "global": tr["PERMANENTE"].mean(),
        "sector": tr.groupby("ACTIVIDAD_ECONOMICA", observed=True)["PERMANENTE"].mean().to_dict(),
        "region": tr.groupby("REGION", observed=True)["PERMANENTE"].mean().to_dict(),
        "forma":  tr.groupby("FORMA_DEL_ACCIDENTE_G", observed=True)["PERMANENTE"].mean().to_dict(),
    }


def predecir(paquete, datos_df, entrada):
    """Reconstruye las features EXACTAMENTE como en el entrenamiento y predice."""
    t = tasas_riesgo(datos_df)
    mes = int(entrada["mes"])

    def estacion(m):
        if m in (12, 1, 2, 3): return "VERANO"
        if m in (4, 5):        return "OTONO"
        if m in (6, 7, 8):     return "INVIERNO"
        return "PRIMAVERA"

    fila = {
        "MES_N": mes,
        "TRIMESTRE": (mes - 1) // 3 + 1,
        "ES_FIN_DE_ANIO": int(mes in (11, 12)),
        "TASA_SECTOR": t["sector"].get(entrada["sector"], t["global"]),
        "TASA_REGION": t["region"].get(entrada["region"], t["global"]),
        "TASA_FORMA":  t["forma"].get(entrada["forma"], t["global"]),
        "REGION": entrada["region"],
        "ACTIVIDAD_ECONOMICA": entrada["sector"],
        "SEXO": entrada["sexo"],
        "CATEGORIA_OCUPACIONAL": entrada["ocupacion"],
        "FORMA_DEL_ACCIDENTE_G": entrada["forma"],
        "AGENTE_CAUSANTE_G": entrada["agente"],
        "ESTACION": estacion(mes),
    }
    CAT = ["REGION", "ACTIVIDAD_ECONOMICA", "SEXO", "CATEGORIA_OCUPACIONAL",
           "FORMA_DEL_ACCIDENTE_G", "AGENTE_CAUSANTE_G", "ESTACION"]

    X = pd.get_dummies(pd.DataFrame([fila]), columns=CAT, drop_first=False, dtype=int)
    X = X.reindex(columns=paquete["columnas"], fill_value=0)     # misma estructura del train
    X[paquete["num_cols"]] = paquete["scaler"].transform(X[paquete["num_cols"]])
    return float(paquete["modelo"].predict_proba(X)[0, 1])


# ─────────────────────────────────────────────────────── BASE DE DATOS (PANEL 4)
def init_db():
    con = sqlite3.connect(DB)
    con.execute("""CREATE TABLE IF NOT EXISTS consultas (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        region TEXT, sector TEXT, sexo TEXT, ocupacion TEXT,
        forma TEXT, agente TEXT, mes INTEGER,
        prediccion TEXT, probabilidad REAL,
        timestamp TEXT)""")
    con.commit()
    con.close()


def crud_crear(d):
    con = sqlite3.connect(DB)
    con.execute("""INSERT INTO consultas
        (region,sector,sexo,ocupacion,forma,agente,mes,prediccion,probabilidad,timestamp)
        VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (d["region"], d["sector"], d["sexo"], d["ocupacion"], d["forma"], d["agente"],
         d["mes"], d["prediccion"], d["probabilidad"],
         datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    con.commit()
    con.close()


def crud_listar():
    con = sqlite3.connect(DB)
    df = pd.read_sql("SELECT * FROM consultas ORDER BY id DESC", con)
    con.close()
    return df


def crud_actualizar(cid, campos):
    con = sqlite3.connect(DB)
    con.execute("""UPDATE consultas SET region=?,sector=?,sexo=?,ocupacion=?,
                   forma=?,agente=?,mes=?,timestamp=? WHERE id=?""",
                (campos["region"], campos["sector"], campos["sexo"], campos["ocupacion"],
                 campos["forma"], campos["agente"], campos["mes"],
                 datetime.now().strftime("%Y-%m-%d %H:%M:%S"), cid))
    con.commit()
    con.close()


def crud_eliminar(cid):
    con = sqlite3.connect(DB)
    con.execute("DELETE FROM consultas WHERE id=?", (cid,))
    con.commit()
    con.close()


init_db()
df = cargar_datos()

# ─────────────────────────────────────────────────────────────────────── HEADER
st.title("🏭 Accidentes de Trabajo en el Perú")
st.caption("MTPE · Sistema SAT · 2012–2024  |  Minería de Datos · UNMSM-FISI · 2026-I")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Accidentes analizados", f"{len(df):,}")
c2.metric("Con secuela permanente", f"{df['PERMANENTE'].mean()*100:.1f}%")
c3.metric("Regiones", df["REGION"].nunique())
c4.metric("Sectores económicos", df["ACTIVIDAD_ECONOMICA"].nunique())

st.markdown("---")

TABS = st.tabs(["📊 Panel 1 · EDA + Clustering",
                "🤖 Panel 2 · Predictivo",
                "📈 Panel 3 · Pronóstico",
                "📋 Panel 4 · CRUD"])

# ══════════════════════════════════════════════════════ PANEL 1 · EDA + CLUSTERING
with TABS[0]:
    st.header("Panel 1 · Análisis Exploratorio y Clustering")

    dfp = df[(df["ANIOS"] >= 2018) & (df["ANIOS"] <= 2022)]

    # ---------- EDA ----------
    st.subheader("Análisis exploratorio")
    e1, e2 = st.columns(2)

    with e1:
        top = dfp["ACTIVIDAD_ECONOMICA"].value_counts().head(8)
        fig = px.bar(x=top.values, y=[t[:32] for t in top.index], orientation="h",
                     color=top.values, color_continuous_scale="Reds",
                     title="Sectores con más accidentes")
        fig.update_layout(template=TEMPLATE, height=340, showlegend=False,
                          coloraxis_showscale=False, xaxis_title="accidentes", yaxis_title="")
        st.plotly_chart(fig, use_container_width=True)

    with e2:
        tasa = (dfp.groupby("ACTIVIDAD_ECONOMICA", observed=True)["PERMANENTE"]
                   .agg(["mean", "size"]))
        tasa = tasa[tasa["size"] >= 500].sort_values("mean", ascending=False).head(8)
        fig = px.bar(x=tasa["mean"] * 100, y=[t[:32] for t in tasa.index], orientation="h",
                     color=tasa["mean"] * 100, color_continuous_scale="Reds",
                     title="% de secuelas PERMANENTES por sector")
        fig.add_vline(x=dfp["PERMANENTE"].mean() * 100, line_dash="dash", line_color=GRIS)
        fig.update_layout(template=TEMPLATE, height=340, showlegend=False,
                          coloraxis_showscale=False, xaxis_title="% permanentes", yaxis_title="")
        st.plotly_chart(fig, use_container_width=True)

    # ---------- Clustering ----------
    st.markdown("---")
    st.subheader("Clustering de unidades región × sector")
    st.caption("Cada punto es una combinación región×sector con ≥50 accidentes. "
               "Agrupamos por su *perfil de siniestralidad*.")

    # >>> Perilla para modificar EN VIVO durante la exposición <<<
    col_k, col_info = st.columns([1, 3])
    k = col_k.slider("Número de clusters (k)", 2, 8, 3,
                     help="Modifica k y observa cómo cambia la silueta")

    @st.cache_data
    def construir_perfil(dfp):
        g = dfp.groupby(["REGION", "ACTIVIDAD_ECONOMICA"], observed=True)
        p = pd.DataFrame({
            "n_accidentes": g.size(),
            "tasa_permanente": g["PERMANENTE"].mean() * 100,
            "prop_masculino": g["SEXO"].apply(lambda s: (s == "MASCULINO").mean() * 100),
            "concentracion_forma": g["FORMA_DEL_ACCIDENTE_G"].apply(
                lambda s: s.value_counts(normalize=True).iloc[0] * 100),
        }).reset_index()
        p = p[p["n_accidentes"] >= 50].reset_index(drop=True)
        p["unidad"] = p["ACTIVIDAD_ECONOMICA"].astype(str).str[:22] + " · " + p["REGION"].astype(str)
        return p

    perfil = construir_perfil(dfp)
    FEATURES = ["tasa_permanente", "prop_masculino", "concentracion_forma"]
    X = StandardScaler().fit_transform(perfil[FEATURES])

    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
    perfil["cluster"] = km.labels_
    sil = silhouette_score(X, km.labels_)

    m1, m2, m3 = col_info.columns(3)
    m1.metric("Coeficiente de silueta", f"{sil:.3f}",
              delta="cumple meta (≥0.5)" if sil >= 0.5 else "por debajo de 0.5")
    m2.metric("Inercia", f"{km.inertia_:.1f}")
    m3.metric("Unidades", len(perfil))

    g1, g2 = st.columns(2)

    with g1:  # codo + silueta
        ks = range(2, 11)
        iner, sils = [], []
        for kk in ks:
            m = KMeans(n_clusters=kk, random_state=42, n_init=10).fit(X)
            iner.append(m.inertia_)
            sils.append(silhouette_score(X, m.labels_))
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Método del codo", "Silueta"))
        fig.add_trace(go.Scatter(x=list(ks), y=iner, mode="lines+markers",
                                 line=dict(color=GRANATE, width=3)), row=1, col=1)
        fig.add_trace(go.Scatter(x=list(ks), y=sils, mode="lines+markers",
                                 line=dict(color=DORADO, width=3)), row=1, col=2)
        fig.add_vline(x=k, line_dash="dash", line_color=VERDE, row=1, col=1)
        fig.add_vline(x=k, line_dash="dash", line_color=VERDE, row=1, col=2)
        fig.update_layout(template=TEMPLATE, height=330, showlegend=False,
                          title="Selección de k (métricas de calidad)")
        st.plotly_chart(fig, use_container_width=True)

    with g2:  # PCA
        comp = PCA(n_components=2, random_state=42).fit_transform(X)
        perfil["PC1"], perfil["PC2"] = comp[:, 0], comp[:, 1]
        fig = px.scatter(perfil, x="PC1", y="PC2", color=perfil["cluster"].astype(str),
                         size="n_accidentes", hover_name="unidad",
                         hover_data={"tasa_permanente": ":.1f", "PC1": False, "PC2": False},
                         color_discrete_sequence=PALETA, labels={"color": "Cluster"},
                         title="Clusters en el espacio PCA")
        fig.update_layout(template=TEMPLATE, height=330)
        st.plotly_chart(fig, use_container_width=True)

    # ---------- Interpretación ----------
    st.subheader("¿Qué significa cada cluster?")
    resumen = perfil.groupby("cluster")[FEATURES + ["n_accidentes"]].mean().round(1)
    resumen["n_unidades"] = perfil["cluster"].value_counts().sort_index()
    st.dataframe(resumen.style.background_gradient(subset=["tasa_permanente"], cmap="Reds"),
                 use_container_width=True)

    peor = resumen["tasa_permanente"].idxmax()
    ejemplos = perfil[perfil["cluster"] == peor].nlargest(5, "n_accidentes")["unidad"].tolist()
    st.error(f"🔴 **Cluster {peor} — el más peligroso**: "
             f"{resumen.loc[peor, 'tasa_permanente']:.1f}% de secuelas permanentes "
             f"(vs {perfil['tasa_permanente'].mean():.1f}% promedio).  \n"
             f"Ejemplos: {', '.join(ejemplos[:3])}")

# ═══════════════════════════════════════════════════════════ PANEL 2 · PREDICTIVO
with TABS[1]:
    st.header("Panel 2 · Modelo predictivo de severidad")
    st.caption("¿Este accidente dejará al trabajador con una **secuela permanente**?")

    paquete = cargar_modelo()

    st.info("🛡️ **Anti-*data leakage*:** el modelo NO usa la naturaleza de la lesión ni la parte "
            "del cuerpo (son la *consecuencia*). Predice desde el **contexto laboral** → sirve para **PREVENIR**.")

    # ---------- Comparación de los 5 modelos ----------
    st.subheader("Comparación de los 5 algoritmos (test = 2022)")
    metricas = pd.DataFrame({
        "Modelo": ["Regresión Logística", "XGBoost", "Random Forest",
                   "Árbol de Decisión", "KNN"],
        "Accuracy": [0.781, 0.827, 0.835, 0.825, 0.774],
        "Precisión": [0.483, 0.550, 0.565, 0.547, 0.459],
        "Recall": [0.894, 0.874, 0.870, 0.861, 0.555],
        "F1": [0.627, 0.675, 0.685, 0.669, 0.503],
        "ROC-AUC": [0.889, 0.905, 0.907, 0.877, 0.788],
    }).set_index("Modelo")

    cc1, cc2 = st.columns([3, 2])
    with cc1:
        st.dataframe(metricas.style
                     .background_gradient(subset=["Recall", "F1", "ROC-AUC"], cmap="Greens")
                     .format("{:.3f}"), use_container_width=True)
        st.caption("⚠️ Un modelo que dijera *'nunca es permanente'* tendría **79% de accuracy** "
                   "y **recall = 0** → inútil. Por eso el criterio es **RECALL**.")
    with cc2:
        fig = go.Figure()
        for met in ["Precisión", "Recall", "F1", "ROC-AUC"]:
            fig.add_trace(go.Bar(name=met, x=metricas.index, y=metricas[met]))
        fig.update_layout(template=TEMPLATE, height=300, barmode="group",
                          yaxis_range=[0, 1], title="Métricas por modelo",
                          legend=dict(orientation="h", y=1.15))
        st.plotly_chart(fig, use_container_width=True)

    # ---------- Matriz de confusión ----------
    st.subheader("Matriz de confusión · modelo elegido")
    mc1, mc2 = st.columns([1, 2])
    with mc1:
        cm = np.array([[8570, 2242], [297, 2513]])   # del notebook (Regresión Logística)
        fig = px.imshow(cm, text_auto=True, color_continuous_scale="Reds",
                        x=["Pred: No perm.", "Pred: Permanente"],
                        y=["Real: No perm.", "Real: Permanente"])
        fig.update_layout(template=TEMPLATE, height=320, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
    with mc2:
        st.markdown("""
        **Justificación escrita del modelo elegido**

        Se elige el modelo de mayor **RECALL** en la clase *permanente*, porque el costo de los
        dos errores es radicalmente asimétrico:

        - **Falso positivo** → se fiscaliza una empresa de más. *Costo: horas de un inspector.*
        - **Falso negativo** → un accidente que dejará al trabajador **discapacitado de por vida**
          se clasifica como leve y **no se previene**. *Costo: humano e irreversible.*

        Con clases desbalanceadas (18/82), el **accuracy engaña**. Métricas de control: **F1** y **ROC-AUC**.

        **Validez:** *split* temporal (train 2018-21 / test 2022) · SMOTE solo en train ·
        variables de consecuencia excluidas.
        """)

    # ---------- SHAP ----------
    st.subheader("SHAP · ¿qué empuja a que un accidente sea permanente?")
    shap_img = os.path.join(BASE, "assets", "shap_summary.png")
    if os.path.exists(shap_img):
        st.image(shap_img, use_container_width=True)
    else:
        st.warning("Guarda el `summary_plot` del notebook 03 como `assets/shap_summary.png` "
                   "para mostrarlo aquí.")

    # ---------- Predictor en vivo ----------
    st.markdown("---")
    st.subheader("🔮 Predice un caso")

    if paquete is None:
        st.error("No se encontró `models/modelo_panel2.pkl`. Ejecuta el notebook 03 primero.")
    else:
        p1, p2, p3 = st.columns(3)
        v_region = p1.selectbox("Región", sorted(df["REGION"].astype(str).unique()), key="p2_reg")
        v_sector = p1.selectbox("Sector económico", sorted(df["ACTIVIDAD_ECONOMICA"].astype(str).unique()), key="p2_sec")
        v_sexo = p2.selectbox("Sexo", sorted(df["SEXO"].astype(str).unique()), key="p2_sex")
        v_ocup = p2.selectbox("Categoría ocupacional", sorted(df["CATEGORIA_OCUPACIONAL"].astype(str).unique()), key="p2_ocu")
        v_forma = p3.selectbox("Forma del accidente", sorted(df["FORMA_DEL_ACCIDENTE_G"].astype(str).unique()), key="p2_for")
        v_agente = p3.selectbox("Agente causante", sorted(df["AGENTE_CAUSANTE_G"].astype(str).unique()), key="p2_age")
        v_mes = st.slider("Mes", 1, 12, 6, key="p2_mes")

        umbral = st.slider("Umbral de decisión", 0.1, 0.9, 0.5, 0.05,
                           help="Bájalo para detectar más casos graves (↑recall, ↓precisión)")

        if st.button("Predecir", type="primary"):
            prob = predecir(paquete, df, dict(region=v_region, sector=v_sector, sexo=v_sexo,
                                              ocupacion=v_ocup, forma=v_forma,
                                              agente=v_agente, mes=v_mes))
            es_perm = prob >= umbral
            r1, r2 = st.columns([1, 2])
            r1.metric("Probabilidad de secuela permanente", f"{prob*100:.1f}%")
            if es_perm:
                r2.error(f"⚠️ **RIESGO ALTO** — se predice **secuela PERMANENTE** "
                         f"(probabilidad {prob*100:.1f}% ≥ umbral {umbral*100:.0f}%)")
            else:
                r2.success(f"✅ Riesgo bajo — no se predice secuela permanente "
                           f"(probabilidad {prob*100:.1f}% < umbral {umbral*100:.0f}%)")
            st.session_state["ultima_prediccion"] = {
                "region": v_region, "sector": v_sector, "sexo": v_sexo, "ocupacion": v_ocup,
                "forma": v_forma, "agente": v_agente, "mes": v_mes,
                "prediccion": "PERMANENTE" if es_perm else "NO PERMANENTE",
                "probabilidad": round(float(prob), 4),
            }
            st.info("💾 Ve al **Panel 4** para guardar esta consulta.")

# ═══════════════════════════════════════════════════════════ PANEL 3 · PRONÓSTICO
with TABS[2]:
    st.header("Panel 3 · Pronóstico de accidentes mensuales")

    pron, met = cargar_pronostico()
    if pron is None:
        st.error("Falta `data set/pronostico_panel3.csv`. Ejecuta el notebook 05 primero.")
    else:
        hist = pron.dropna(subset=["accidentes"])
        fut = pron.dropna(subset=["pronostico"])

        if met is not None:
            mejor = met.index[0]
            k1, k2, k3 = st.columns(3)
            k1.metric("Modelo elegido", mejor)
            k2.metric("MAPE", f"{met.loc[mejor, 'MAPE (%)']:.2f}%",
                      delta="cumple meta (≤10%)" if met.loc[mejor, "MAPE (%)"] <= 10 else None)
            k3.metric("RMSE", f"{met.loc[mejor, 'RMSE']:.0f} accidentes")

        # Serie + tendencia + pronóstico
        s = hist.set_index("PERIODO")["accidentes"]
        tend = s.rolling(12, center=True).mean()

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=s.index, y=s.values, name="Histórico",
                                 line=dict(color=GRANATE, width=1.6)))
        fig.add_trace(go.Scatter(x=tend.index, y=tend.values, name="Tendencia (MM-12)",
                                 line=dict(color=DORADO, width=3)))
        fig.add_trace(go.Scatter(x=fut["PERIODO"], y=fut["pronostico"], name="Pronóstico",
                                 mode="lines+markers",
                                 line=dict(color=VERDE, width=3, dash="dash"),
                                 marker=dict(size=9)))
        fig.add_vline(x=s.index[-1], line_dash="dot", line_color=GRIS)
        fig.update_layout(template=TEMPLATE, height=440,
                          title="Accidentes por mes: histórico, tendencia y pronóstico",
                          yaxis_title="accidentes / mes",
                          legend=dict(orientation="h", y=1.02, x=0))
        st.plotly_chart(fig, use_container_width=True)

        c1, c2 = st.columns([2, 3])
        with c1:
            st.subheader(f"Pronóstico · {len(fut)} meses")
            tabla_f = fut[["PERIODO", "pronostico"]].copy()
            tabla_f["PERIODO"] = tabla_f["PERIODO"].dt.strftime("%Y-%m")
            tabla_f.columns = ["Mes", "Accidentes esperados"]
            st.dataframe(tabla_f.round(0), use_container_width=True, hide_index=True)
        with c2:
            if met is not None:
                st.subheader("Comparación de modelos")
                st.dataframe(met.style.background_gradient(cmap="RdYlGn_r")
                             .format("{:.2f}"), use_container_width=True)
                st.caption("🔎 **Hallazgo:** el *baseline* de media móvil gana. Tras el COVID la serie "
                           "se estabilizó en un nivel casi plano; sin tendencia fuerte que explotar, "
                           "la media reciente es difícil de batir. **Navaja de Occam** → se elige el "
                           "modelo más simple.")

# ═════════════════════════════════════════════════════════════════ PANEL 4 · CRUD
with TABS[3]:
    st.header("Panel 4 · Consultas guardadas (CRUD)")
    st.caption("Guarda una consulta con sus datos de entrada + la predicción devuelta. "
               "Timestamp automático.")

    ult = st.session_state.get("ultima_prediccion")

    # ---------- CREATE ----------
    st.subheader("➕ Guardar consulta")
    if ult is None:
        st.warning("Primero realiza una predicción en el **Panel 2**.")
    else:
        cc = st.columns(4)
        cc[0].write(f"**Región:** {ult['region']}")
        cc[1].write(f"**Sector:** {ult['sector'][:24]}")
        cc[2].write(f"**Predicción:** {ult['prediccion']}")
        cc[3].write(f"**Probabilidad:** {ult['probabilidad']*100:.1f}%")
        if st.button("💾 Guardar esta consulta", type="primary"):
            crud_crear(ult)
            st.success("Consulta guardada ✓")
            st.rerun()

    # ---------- READ ----------
    st.markdown("---")
    st.subheader("📄 Consultas guardadas")
    consultas = crud_listar()

    if consultas.empty:
        st.info("Aún no hay consultas guardadas.")
    else:
        vista = consultas.copy()
        vista["probabilidad"] = (vista["probabilidad"] * 100).round(1).astype(str) + "%"
        st.dataframe(vista, use_container_width=True, hide_index=True)

        st.markdown("---")
        u1, u2 = st.columns(2)

        # ---------- UPDATE ----------
        with u1:
            st.subheader("✏️ Editar")
            cid = st.selectbox("Consulta a editar", consultas["id"].tolist(), key="edit_id")
            fila = consultas[consultas["id"] == cid].iloc[0]
            n_region = st.selectbox("Región", sorted(df["REGION"].astype(str).unique()),
                                    index=sorted(df["REGION"].astype(str).unique()).index(fila["region"])
                                    if fila["region"] in df["REGION"].astype(str).values else 0,
                                    key="edit_reg")
            n_mes = st.slider("Mes", 1, 12, int(fila["mes"]), key="edit_mes")
            if st.button("Actualizar"):
                crud_actualizar(cid, {"region": n_region, "sector": fila["sector"],
                                      "sexo": fila["sexo"], "ocupacion": fila["ocupacion"],
                                      "forma": fila["forma"], "agente": fila["agente"],
                                      "mes": n_mes})
                st.success(f"Consulta #{cid} actualizada ✓")
                st.rerun()

        # ---------- DELETE ----------
        with u2:
            st.subheader("🗑️ Eliminar")
            did = st.selectbox("Consulta a eliminar", consultas["id"].tolist(), key="del_id")
            st.warning("Esta acción no se puede deshacer.")
            if st.button("Eliminar", type="secondary"):
                crud_eliminar(did)
                st.success(f"Consulta #{did} eliminada ✓")
                st.rerun()

# ─────────────────────────────────────────────────────────────────────── FOOTER
st.markdown("---")
st.caption("Datos: MTPE · Sistema SAT (datosabiertos.gob.pe) · "
           "CRISP-DM · UNMSM-FISI · Minería de Datos 2026-I")
