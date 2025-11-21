import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path
import io

# ============================================================
# CONFIG
# ============================================================
st.set_page_config(
    page_title="Qualité de l’air – Saint-Germain-des-Prés",
    page_icon="🌫️",
    layout="wide",
)

# Seuils (indicatifs) OMS / UE pour PM10
OMS_24H = 45   # guide OMS ~45 µg/m³ (moyenne 24h)
UE_24H = 50    # limite UE 50 µg/m³

# ============================================================
# CHARGEMENT + PREP
# ============================================================
@st.cache_data
def load_data_from_path(path: str) -> pd.DataFrame:
    """Charge un CSV local séparé par ;"""
    df = pd.read_csv(path, sep=";")
    return df

@st.cache_data
def load_data_from_upload(uploaded_file) -> pd.DataFrame:
    """Charge un CSV uploadé séparé par ;"""
    df = pd.read_csv(uploaded_file, sep=";")
    return df

def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Nettoyage adapté à ton CSV :
    colonnes attendues: DATE/HEURE, PM10, TEMP, HUMI
    - parse date timezone-safe
    - conversion virgule -> point
    - variables dérivées
    """
    df = df.copy()
    df.columns = [c.strip().upper() for c in df.columns]

    # Renommer
    if "DATE/HEURE" not in df.columns:
        st.error("Colonne 'DATE/HEURE' introuvable dans le CSV.")
        st.stop()
    df = df.rename(columns={"DATE/HEURE": "date_heure"})

    # Parse date robuste
    df["date_heure"] = pd.to_datetime(df["date_heure"], utc=True, errors="coerce")
    df["date_heure"] = df["date_heure"].dt.tz_convert("Europe/Paris")

    # Convertir numériques (virgules)
    for col in ["PM10", "TEMP", "HUMI"]:
        if col in df.columns:
            df[col] = (
                df[col].astype(str)
                .str.replace(",", ".", regex=False)
            )
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop NA critiques
    df = df.dropna(subset=["date_heure", "PM10"])

    # Variables dérivées
    df["date"] = df["date_heure"].dt.date
    df["heure"] = df["date_heure"].dt.hour
    df["jour_semaine"] = df["date_heure"].dt.day_name()
    df["semaine"] = df["date_heure"].dt.to_period("W").astype(str)
    df["mois"] = df["date_heure"].dt.to_period("M").astype(str)

    return df

def aggregate(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Agrège selon freq: Heure / Jour / Semaine"""
    if freq == "Heure":
        out = df.set_index("date_heure").resample("H").mean(numeric_only=True).reset_index()
    elif freq == "Jour":
        out = df.set_index("date_heure").resample("D").mean(numeric_only=True).reset_index()
    else:
        out = df.set_index("date_heure").resample("W").mean(numeric_only=True).reset_index()
    return out.rename(columns={"date_heure": "periode"})

def pm10_status(value: float) -> str:
    """Retourne un statut simple selon seuils OMS/UE"""
    if value < OMS_24H:
        return "✅ OK (sous seuil OMS)"
    elif value < UE_24H:
        return "⚠️ Alerte (au-dessus OMS)"
    else:
        return "🚨 Danger (au-dessus UE)"

# ============================================================
# GRAPHIQUES
# ============================================================
def plot_pm10_timeseries(df_agg: pd.DataFrame, rolling_window: int):
    df_agg = df_agg.sort_values("periode").copy()
    if rolling_window > 1:
        df_agg["PM10_MA"] = df_agg["PM10"].rolling(rolling_window).mean()
        fig = px.line(
            df_agg,
            x="periode",
            y=["PM10", "PM10_MA"],
            title=f"📈 PM10 dans le temps (moyenne mobile {rolling_window})",
            labels={"value": "PM10 (µg/m³)", "periode": "Date"}
        )
    else:
        fig = px.line(
            df_agg, x="periode", y="PM10",
            title="📈 PM10 dans le temps",
            labels={"PM10": "PM10 (µg/m³)", "periode": "Date"}
        )

    # Ajouter seuils
    fig.add_hline(y=OMS_24H, line_dash="dot", annotation_text="Seuil OMS 45", annotation_position="top left")
    fig.add_hline(y=UE_24H, line_dash="dash", annotation_text="Seuil UE 50", annotation_position="top left")
    return fig

def plot_pm10_vs_meteo(df_f: pd.DataFrame):
    cols_dispo = [c for c in ["TEMP", "HUMI"] if c in df_f.columns]
    if not cols_dispo:
        return None
    xcol = "TEMP" if "TEMP" in cols_dispo else "HUMI"
    fig = px.scatter(
        df_f,
        x=xcol, y="PM10",
        color="heure",
        title="🌡️ / 💧 Influence météo vs PM10",
        labels={"PM10": "PM10 (µg/m³)", xcol: xcol}
    )
    return fig

def plot_heatmap(df_f: pd.DataFrame):
    pivot = df_f.pivot_table(
        index="jour_semaine",
        columns="heure",
        values="PM10",
        aggfunc="mean"
    )
    order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    pivot = pivot.reindex(order)

    fig = px.imshow(
        pivot,
        aspect="auto",
        title="🕒 Heatmap PM10 : jour de semaine × heure",
        labels=dict(x="Heure", y="Jour", color="PM10 (µg/m³)")
    )
    return fig

# ============================================================
# UI
# ============================================================
st.title("🌫️ Qualité de l’air – Station Saint-Germain-des-Prés")
st.subheader("Dashboard Streamlit à partir de ton CSV (2024 → aujourd’hui)")

with st.expander("📌 Aide rapide"):
    st.markdown("""
- Tu peux **uploader ton CSV** ou indiquer un chemin local.
- Le CSV doit contenir : **DATE/HEURE, PM10, TEMP, HUMI**.
- Les filtres sont à gauche.
""")

# Sidebar
st.sidebar.header("⚙️ Paramètres")

uploaded_file = st.sidebar.file_uploader("Uploader le CSV", type=["csv"])
source_path = st.sidebar.text_input(
    "Ou chemin CSV local",
    value=r"Z:\DataViz\dashbord streamlit\qualite-de-lair-mesuree-dans-la-station-saint-germain-des-pres-de-2024-a-nos-jours-.csv"
)

freq = st.sidebar.selectbox("Granularité", ["Heure", "Jour", "Semaine"], index=0)
rolling_window = st.sidebar.slider("Moyenne mobile (points)", 1, 48, 6)
debug = st.sidebar.checkbox("Mode debug", value=False)

# Charger
if uploaded_file is not None:
    df_raw = load_data_from_upload(uploaded_file)
else:
    if not Path(source_path).exists():
        st.error("Chemin local invalide et aucun fichier uploadé.")
        st.stop()
    df_raw = load_data_from_path(source_path)

df = prepare_data(df_raw)

if debug:
    st.write("Colonnes :", df.columns.tolist())
    st.write(df.head())
    st.write("Nb lignes :", len(df))

# Filtres dates
min_dt, max_dt = df["date_heure"].min(), df["date_heure"].max()
date_range = st.sidebar.date_input(
    "Période",
    value=(min_dt.date(), max_dt.date()),
    min_value=min_dt.date(),
    max_value=max_dt.date()
)

start_dt = pd.to_datetime(date_range[0]).tz_localize("Europe/Paris")
end_dt = (pd.to_datetime(date_range[1]) + pd.Timedelta(days=1)).tz_localize("Europe/Paris")

df_f = df[df["date_heure"].between(start_dt, end_dt)].copy()
if df_f.empty:
    st.warning("Aucune donnée sur cette période.")
    st.stop()

df_agg = aggregate(df_f, freq)

# ============================================================
# KPI
# ============================================================
st.markdown("### 📌 Indicateurs clés")
c1, c2, c3, c4, c5 = st.columns(5)

mean_pm10 = df_f["PM10"].mean()
max_pm10 = df_f["PM10"].max()
p90_pm10 = df_f["PM10"].quantile(0.9)
temp_mean = df_f["TEMP"].mean() if "TEMP" in df_f.columns else np.nan
status = pm10_status(mean_pm10)

c1.metric("PM10 moyen", f"{mean_pm10:.1f} µg/m³")
c2.metric("PM10 max", f"{max_pm10:.1f} µg/m³")
c3.metric("PM10 p90", f"{p90_pm10:.1f} µg/m³")
c4.metric("Temp moyenne", f"{temp_mean:.1f} °C" if not np.isnan(temp_mean) else "-")
c5.metric("Statut OMS / UE", status)

st.divider()

# ============================================================
# TABS + VIZ
# ============================================================
tab1, tab2, tab3 = st.tabs(["📈 PM10 dans le temps", "🌡️ PM10 vs météo", "🕒 Heatmap"])

with tab1:
    st.plotly_chart(plot_pm10_timeseries(df_agg, rolling_window), use_container_width=True)

with tab2:
    fig2 = plot_pm10_vs_meteo(df_f)
    if fig2 is None:
        st.info("TEMP/HUMI non disponibles dans ce dataset.")
    else:
        st.plotly_chart(fig2, use_container_width=True)

with tab3:
    st.plotly_chart(plot_heatmap(df_f), use_container_width=True)

st.divider()

# ============================================================
# TABLEAU + EXPORT
# ============================================================
st.subheader("📋 Données filtrées")
st.dataframe(
    df_f.sort_values("date_heure"),
    use_container_width=True,
    height=420
)

csv_bytes = df_f.to_csv(index=False).encode("utf-8")
st.download_button(
    "⬇️ Télécharger les données filtrées (CSV)",
    data=csv_bytes,
    file_name="air_qualite_filtre.csv",
    mime="text/csv"
)

# ============================================================
# SYNTHÈSE PROF
# ============================================================
with st.expander("📝 Synthèse – Visualisations & enseignements"):
    st.markdown(f"""
**Choix des visualisations**
1) **Courbe temporelle des PM10 + moyenne mobile :**  
   permet de suivre l’évolution de la pollution au fil du temps, d’identifier les pics
   et de comparer visuellement avec les seuils OMS (45) et UE (50).

2) **Scatter PM10 vs météo (TEMP/HUMI) :**  
   utile pour explorer une relation possible entre la pollution et les conditions
   météorologiques, et repérer des tendances globales.

3) **Heatmap jour × heure :**  
   met en évidence les plages horaires/jours où les PM10 sont en moyenne les plus élevés,
   ce qui aide à cibler des moments critiques.

**Principaux enseignements (période sélectionnée)**
- La concentration moyenne de PM10 est d’environ **{mean_pm10:.1f} µg/m³** → {status}.  
- On observe des **pics très marqués** (max ≈ {max_pm10:.1f} µg/m³), suggérant des événements ponctuels
  (travaux, affluence, ventilation, météo).  
- Les niveaux varient selon l’heure et le jour, indiquant des périodes plus sensibles
  visibles dans la heatmap.
""")
