import os
from pathlib import Path
import pandas as pd
import streamlit as st

# Read RetaSy metadata from Hugging Face without touching audio column
from huggingface_hub import list_repo_files, hf_hub_download

# Kaggle CSV
import kagglehub

st.set_page_config(page_title="🎧 Quran Datasets Browser", layout="wide")
st.title("🎧 Quran Datasets Browser")

AUDIO_EXTS = {".wav", ".mp3", ".ogg", ".m4a", ".flac"}

tabs = st.tabs([
    "EveryAyah",
    "QuranicCrowd",
    "Tarteel",
    "KaggleQuran",
])

# ---------- Helpers ----------
def list_local_audio(dir_path: Path):
    if not dir_path.exists():
        return []
    return sorted([p for p in dir_path.iterdir() if p.suffix.lower() in AUDIO_EXTS])

@st.cache_data(show_spinner=False)
def load_retasy_meta(max_rows: int = 200) -> pd.DataFrame:
    """Fetch RetaSy metadata from Parquet files (no audio)."""
    repo_id = "RetaSy/quranic_audio_dataset"
    files = list_repo_files(repo_id=repo_id, repo_type="dataset")
    parquet_files = [f for f in files if f.endswith(".parquet") and "train" in f.lower()]
    if not parquet_files:
        parquet_files = [f for f in files if f.endswith(".parquet")]
    if not parquet_files:
        return pd.DataFrame()

    dfs, rows_needed = [], max_rows
    for pf in parquet_files:
        local_path = hf_hub_download(repo_id=repo_id, filename=pf, repo_type="dataset")
        part_df = pd.read_parquet(local_path)
        if "audio" in part_df.columns:
            part_df = part_df.drop(columns=["audio"])
        dfs.append(part_df)
        rows_needed -= len(part_df)
        if rows_needed <= 0:
            break

    if not dfs:
        return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True).head(max_rows)

# ===================== EveryAyah =====================
with tabs[0]:
    st.subheader("EveryAyah")
    audio_dir = Path("audio_samples") / "EveryAyah"
    files = list_local_audio(audio_dir)
    if not files:
        st.warning("Folder audio_samples/EveryAyah not found or empty.")
    else:
        for f in files:
            st.write(f"▶ {f.name}")
            st.audio(str(f))

# ===================== QuranicCrowd (RetaSy table + local audio) =====================
with tabs[1]:
    st.subheader("QuranicCrowd")

    # Table (RetaSy metadata)
    with st.spinner("Loading metadata from Hugging Face..."):
        try:
            df_r = load_retasy_meta(max_rows=200)
        except Exception as e:
            df_r = pd.DataFrame()
            st.error(f"Error loading RetaSy: {e}")

    if df_r.empty:
        st.warning("No metadata found.")
    else:
        pref = [c for c in ["text","surah","ayah_range","tajweed_level","fluency","errors","reciter","duration"] if c in df_r.columns]
        if not pref:
            pref = df_r.columns.tolist()

        st.markdown("*Dataset preview (metadata only):*")
        max_rows = len(df_r)
        rows_to_show = st.slider("Rows to show (RetaSy)", 1, max_rows, min(50, max_rows))
        st.dataframe(
            df_r[pref].head(rows_to_show),
            use_container_width=True,
            height=420,  # vertical scroll
        )

    # Local audio (no slider — play all files present)
    st.markdown("---")
    audio_dir = Path("audio_samples") / "QuranicCrowd"
    files = list_local_audio(audio_dir)
    if not files:
        st.info("No local audio files found in audio_samples/QuranicCrowd.")
    else:
        for f in files:
            st.write(f"▶ {f.name}")
            st.audio(str(f))

# ===================== Tarteel =====================
with tabs[2]:
    st.subheader("Tarteel")
    audio_dir = Path("audio_samples") / "Tarteel"
    files = list_local_audio(audio_dir)
    if not files:
        st.warning("Folder audio_samples/Tarteel not found or empty.")
    else:
        for f in files:
            st.write(f"▶ {f.name}")
            st.audio(str(f))

# ===================== KaggleQuran (CSV + local audio) =====================
with tabs[3]:
    st.subheader("KaggleQuran")
    try:
        with st.spinner("Loading CSV from Kaggle..."):
            kg_path = kagglehub.dataset_download("annealdahi/quran-recitation")
        csv_path = Path(kg_path) / "QDAT_Quran Recitation.csv"
        if not csv_path.exists():
            st.error("CSV not found in Kaggle dataset.")
        else:
            df_k = pd.read_csv(csv_path)

            st.markdown("*Dataset preview (CSV):*")
            max_rows_k = len(df_k)
            rows_to_show_k = st.slider("Rows to show (KaggleQuran)", 1, max_rows_k, min(50, max_rows_k))
            st.dataframe(
                df_k.head(rows_to_show_k),
                use_container_width=True,
                height=420,  # vertical scroll
            )
    except Exception as e:
        st.error(f"Error accessing Kaggle: {e}")

    st.markdown("---")
    audio_dir = Path("audio_samples") / "KaggleQuran"
    files = list_local_audio(audio_dir)
    if not files:
        st.info("No local audio files found in audio_samples/KaggleQuran.")
    else:
        for f in files:
            st.write(f"▶ {f.name}")
            st.audio(str(f))