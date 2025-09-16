import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import glob
import plotly.express as px
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import io

# ===================================================================
# KONFIGURASI HALAMAN UTAMA
# ===================================================================
st.set_page_config(
    page_title="Prediksi Radiasi Surya Pulau Jawa",
    page_icon="☀️",
    layout="wide",
)

# ===================================================================
# KONSTANTA DAN DICTIONARY
# ===================================================================
MODEL_FOLDER_MAP = {
    'XGBoost': 'model_per_wilayah_xgboost',
    'Bagging Base Model Decision Tree': 'model_per_wilayah_bagging',
    'Gabungan (XGBoost + Bagging)': 'model_per_wilayah_gabungan'
}
MONTH_MAP = {
    "Januari": 1, "Februari": 2, "Maret": 3, "April": 4, "Mei": 5, "Juni": 6,
    "Juli": 7, "Agustus": 8, "September": 9, "Oktober": 10, "November": 11, "Desember": 12
}

# ===================================================================
# FUNGSI-FUNGSI HELPER
# ===================================================================

@st.cache_data
def get_prediction_data(model_type: str, target_year: int, target_month: int) -> pd.DataFrame:
    """Memuat model dan melakukan prediksi bulanan secara auto-regresif."""
    scan_folder = MODEL_FOLDER_MAP.get(model_type, MODEL_FOLDER_MAP['Gabungan (XGBoost + Bagging)'])
    model_files = glob.glob(os.path.join(scan_folder, "*.pkl"))
    if not model_files:
        st.error(f"Tidak ada file model (*.pkl) di folder `{scan_folder}`.")
        return pd.DataFrame()

    results = []
    progress_bar = st.progress(0, text="Memulai prediksi bulanan...")
    total_files = len(model_files)

    for i, path in enumerate(model_files):
        filename = os.path.basename(path)
        progress_bar.progress((i + 1) / total_files, text=f"Memproses lokasi {i+1}/{total_files}...")
        
        try:
            parts = filename.replace('.pkl', '').split('_')
            lat, lon = float(parts[2]), float(parts[4])
        except (IndexError, ValueError):
            st.warning(f"Gagal mem-parsing nama file: `{filename}`. Format harus 'nama_lat_angka_lon_angka.pkl'.", icon="⚠️")
            continue

        hist_data_path = os.path.join('output_per_wilayah', f"data_lat_{lat}_lon_{lon}.csv")
        if not os.path.exists(hist_data_path): continue

        df_hist = pd.read_csv(hist_data_path).sort_values(by=['YEAR', 'MONTH'])
        if len(df_hist) < 3: continue

        # Inisialisasi fitur lag dari data historis
        last_hist_year = df_hist['YEAR'].iloc[-1]
        last_hist_month = df_hist['MONTH'].iloc[-1]
        last_vals = df_hist.tail(3)['SOLAR_RADIATION'].tolist()
        lag1, lag2 = last_vals[-1], last_vals[-2]
        # Inisialisasi rolling mean pertama kali dari 3 data historis terakhir
        roll3_val = np.mean(last_vals)
        
        current_year = last_hist_year
        current_month = last_hist_month
        
        # OPTIMISASI: Muat model satu kali per lokasi
        try:
            if model_type == 'Gabungan (XGBoost + Bagging)':
                path_xgb = os.path.join(MODEL_FOLDER_MAP['XGBoost'], filename)
                path_bag = os.path.join(MODEL_FOLDER_MAP['Bagging Base Model Decision Tree'], filename)
                model_xgb = joblib.load(path_xgb)
                model_bag = joblib.load(path_bag)
            else:
                model = joblib.load(path)
        except Exception as e:
            st.warning(f"Gagal memuat model untuk {filename}: {e}", icon="⚠️")
            continue

        final_prediction = np.nan
        # Loop untuk prediksi berantai sampai target bulan dan tahun tercapai
        while (current_year < target_year) or (current_year == target_year and current_month < target_month):
            current_month += 1
            if current_month > 12:
                current_month = 1
                current_year += 1

            month_sin = np.sin(2 * np.pi * current_month / 12)
            month_cos = np.cos(2 * np.pi * current_month / 12)
            input_features = np.array([[current_year, current_month, month_sin, month_cos, lag1, lag2, roll3_val]])

            if model_type == 'Gabungan (XGBoost + Bagging)':
                pred_xgb = model_xgb.predict(input_features)[0]
                pred_bag = model_bag.predict(input_features)[0]
                # Gabungkan prediksi dengan bobot: 90% dari XGBoost (kinerja utama), 10% dari Bagging (untuk stabilitas)
                pred = (0.9 * pred_xgb) + (0.1 * pred_bag)
            else:
                pred = model.predict(input_features)[0]
            
            # --- PERBAIKAN LOGIKA ROLLING MEAN ---
            # Simpan nilai lag2 lama untuk perhitungan rolling mean yang akurat
            previous_lag2 = lag2
            
            # Update lag untuk iterasi berikutnya
            lag2 = lag1
            lag1 = pred
            
            # Hitung rolling mean dari 3 nilai terakhir (prediksi baru, lag1 lama, lag2 lama)
            roll3_val = (pred + lag2 + previous_lag2) / 3
            
            final_prediction = pred
        
        if not np.isnan(final_prediction):
            results.append({'LAT': lat, 'LON': lon, 'PREDICTION': round(final_prediction, 2)})

    progress_bar.empty()
    return pd.DataFrame(results)

@st.cache_data
def get_yearly_predictions(model_type: str, start_year: int, end_year: int) -> pd.DataFrame:
    """Melakukan prediksi auto-regresif untuk rentang tahun yang ditentukan."""
    scan_folder = MODEL_FOLDER_MAP.get(model_type, MODEL_FOLDER_MAP['Gabungan (XGBoost + Bagging)'])
    model_files = glob.glob(os.path.join(scan_folder, "*.pkl"))
    if not model_files:
        st.error(f"Tidak ada file model (*.pkl) di folder `{scan_folder}`.")
        return pd.DataFrame()

    all_preds_yearly = []
    progress_bar = st.progress(0, text="Memulai prediksi tahunan...")
    total_files = len(model_files)

    for i, path in enumerate(model_files):
        filename = os.path.basename(path)
        progress_bar.progress((i + 1) / total_files, text=f"Memprediksi rentang tahun untuk lokasi {i+1}/{total_files}...")
        try:
            parts = filename.replace('.pkl', '').split('_')
            lat, lon = float(parts[2]), float(parts[4])
        except (IndexError, ValueError):
            st.warning(f"Gagal mem-parsing nama file: `{filename}`. Format harus 'nama_lat_angka_lon_angka.pkl'.", icon="⚠️")
            continue

        hist_data_path = os.path.join('output_per_wilayah', f"data_lat_{lat}_lon_{lon}.csv")
        if not os.path.exists(hist_data_path): continue

        df_hist = pd.read_csv(hist_data_path).sort_values(by=['YEAR', 'MONTH'])
        if len(df_hist) < 3: continue

        # Inisialisasi fitur lag dari data historis
        last_vals = df_hist.tail(3)['SOLAR_RADIATION'].tolist()
        lag1, lag2 = last_vals[-1], last_vals[-2]
        roll3_val = np.mean(last_vals)

        # OPTIMISASI KUNCI: MUAT MODEL SATU KALI DI SINI
        try:
            if model_type == 'Gabungan (XGBoost + Bagging)':
                path_xgb = os.path.join(MODEL_FOLDER_MAP['XGBoost'], filename)
                path_bag = os.path.join(MODEL_FOLDER_MAP['Bagging Base Model Decision Tree'], filename)
                model_xgb = joblib.load(path_xgb)
                model_bag = joblib.load(path_bag)
            else:
                model = joblib.load(path)
        except Exception as e:
            st.warning(f"Gagal memuat model untuk {filename}: {e}", icon="⚠️")
            continue
        
        preds_for_loc = []
        for year in range(start_year, end_year + 1):
            monthly_preds_sum = 0
            for month in range(1, 13):
                month_sin = np.sin(2 * np.pi * month / 12)
                month_cos = np.cos(2 * np.pi * month / 12)
                input_features = np.array([[year, month, month_sin, month_cos, lag1, lag2, roll3_val]])

                # GUNAKAN MODEL YANG SUDAH DIMUAT
                if model_type == 'Gabungan (XGBoost + Bagging)':
                    pred_xgb = model_xgb.predict(input_features)[0]
                    pred_bag = model_bag.predict(input_features)[0]
                    pred = (0.9 * pred_xgb) + (0.1 * pred_bag)
                else:
                    pred = model.predict(input_features)[0]

                if not np.isnan(pred):
                    monthly_preds_sum += pred
                    
                    # --- PERBAIKAN LOGIKA ROLLING MEAN ---
                    previous_lag2 = lag2
                    lag2 = lag1
                    lag1 = pred
                    roll3_val = (pred + lag2 + previous_lag2) / 3

            yearly_avg = monthly_preds_sum / 12 if monthly_preds_sum > 0 else np.nan
            preds_for_loc.append({'YEAR': year, 'LAT': lat, 'LON': lon, 'PREDICTION': yearly_avg})

        all_preds_yearly.extend(preds_for_loc)
    
    progress_bar.empty()
    return pd.DataFrame(all_preds_yearly)

def dataframe_to_image(df: pd.DataFrame, model_type: str, year: int, month_name: str) -> io.BytesIO:
    """Membuat gambar tabel yang rapi dari DataFrame untuk diunduh."""
    df_str = df.copy()
    # Format agar tidak ada angka desimal yang tidak perlu
    df_str['LAT'] = df_str['LAT'].apply(lambda x: f"{float(x):g}")
    df_str['LON'] = df_str['LON'].apply(lambda x: f"{float(x):g}")
    df_str['PREDICTION'] = df_str['PREDICTION'].apply(lambda x: f"{float(x):.2f}")

    fig = plt.figure(figsize=(8, len(df_str) * 0.3 + 1.5), dpi=200) # Ukuran dinamis
    gs = gridspec.GridSpec(2, 1, height_ratios=[1, 10])

    ax_title = plt.subplot(gs[0])
    ax_title.axis('off')
    ax_title.text(0.5, 0.7, f"Hasil Prediksi Radiasi Surya - {month_name} {year}", ha='center', va='center', fontsize=16, weight='bold')
    ax_title.text(0.5, 0.3, f"Model: {model_type}", ha='center', va='center', fontsize=12, style='italic')

    ax_table = plt.subplot(gs[1])
    ax_table.axis('off')

    table = ax_table.table(cellText=df_str.values, colLabels=df_str.columns, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.scale(1.2, 1.2)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor('#40465a')
            cell.set_text_props(weight='bold', color='white')
            cell.set_fontsize(10)
        else:
            cell.set_fontsize(9)
        cell.set_edgecolor('lightgrey')

    img_buffer = io.BytesIO()
    plt.savefig(img_buffer, format='png', bbox_inches='tight', pad_inches=0.2)
    img_buffer.seek(0)
    plt.close(fig)
    return img_buffer

# ===================================================================
# ANTARMUKA STREAMLIT (UI)
# ===================================================================

st.title("☀️ Sistem Prediksi Radiasi Surya di Pulau Jawa")

with st.sidebar:
    st.header("⚙️ Panel Kontrol")
    model_type = st.selectbox("Pilih Model Prediksi:", options=list(MODEL_FOLDER_MAP.keys()), index=2)
    st.divider()
    st.subheader("Prediksi per Bulan")
    year = st.number_input("Pilih Tahun", min_value=2025, max_value=2040, value=2025)
    month_name = st.selectbox("Pilih Bulan", options=list(MONTH_MAP.keys()), index=7) # Default ke Agustus
    submit_monthly = st.button("🚀 Tampilkan Peta & Tabel Bulanan", type="primary", use_container_width=True)
    st.divider()
    st.subheader("Prediksi per Tahun")
    start_year_graph = st.number_input("Tahun Awal Grafik", min_value=2025, max_value=2039, value=2025)
    end_year_graph = st.number_input("Tahun Akhir Grafik", min_value=start_year_graph + 1, max_value=2040, value=2030)
    submit_yearly = st.button("📊 Buat Grafik Tahunan", use_container_width=True)

# Inisialisasi session state jika belum ada
if 'prediction_df' not in st.session_state:
    st.session_state.prediction_df = pd.DataFrame()
if 'last_monthly_run' not in st.session_state:
    st.session_state.last_monthly_run = None

# Logika saat tombol prediksi bulanan ditekan
if submit_monthly:
    month_number = MONTH_MAP[month_name]
    with st.spinner(f"⏳ Menghitung prediksi untuk {month_name} {year}... Ini mungkin memakan waktu beberapa saat."):
        st.session_state.prediction_df = get_prediction_data(model_type, year, month_number)
    st.session_state.last_monthly_run = (model_type, year, month_name)

# Tampilkan hasil prediksi bulanan jika ada di session state
if not st.session_state.prediction_df.empty:
    df_pred = st.session_state.prediction_df
    current_run_info = st.session_state.last_monthly_run
    
    st.header(f"📈 Hasil Prediksi Bulanan: {current_run_info[2]} {current_run_info[1]}", divider='rainbow')
    st.info(f"Prediksi bulanan ditampilkan menggunakan model **{current_run_info[0]}**.", icon="🤖")

    with st.container(border=True):
        st.subheader(f"🗺️ Peta Sebaran Prediksi Radiasi Surya")
        fig_map = px.scatter_mapbox(df_pred.astype({'PREDICTION': float}), lat="LAT", lon="LON", color="PREDICTION", size="PREDICTION", size_max=15, opacity=0.7, color_continuous_scale="YlOrRd", mapbox_style="carto-positron", zoom=5.5, center={"lat": -7.25, "lon": 110.0}, height=500, hover_name="PREDICTION", hover_data={"LAT": True, "LON": True, "PREDICTION": True}, labels={"PREDICTION": "Radiasi (kWh/m²/hari)"})
        fig_map.update_layout(margin={"r": 0, "t": 0, "l": 0, "b": 0})
        st.plotly_chart(fig_map, use_container_width=True)

    with st.expander("📄 Klik untuk melihat dan mengunduh data detail per lokasi"):
        df_display = df_pred.sort_values(by=['LAT', 'LON'], ascending=[False, True]).reset_index(drop=True)
        st.dataframe(df_display, use_container_width=True, height=300)
        col1_dl, col2_dl = st.columns(2)
        with col1_dl:
            csv = df_display.to_csv(index=False).encode('utf-8')
            st.download_button(label="📥 Unduh Data (CSV)", data=csv, file_name=f"prediksi_{current_run_info[1]}_{current_run_info[2]}.csv", mime="text/csv", use_container_width=True)
        with col2_dl:
            img_table = dataframe_to_image(df_display, current_run_info[0], current_run_info[1], current_run_info[2])
            st.download_button(label="🖼️ Unduh Tabel (PNG)", data=img_table, file_name=f"tabel_prediksi_{current_run_info[1]}_{current_run_info[2]}.png", mime="image/png", use_container_width=True)
else:
    # Tampilkan pesan selamat datang hanya jika tidak ada aksi yang baru saja dilakukan
    if not submit_yearly and st.session_state.last_monthly_run is None:
        st.info("💡 Selamat Datang! Pilih parameter pada **Panel Kontrol** di sebelah kiri untuk memulai prediksi.")
        st.image("https://storage.googleapis.com/generativeai-assets/images/coastline_and_fields.png", caption="Menunggu input untuk menjalankan prediksi...")

st.divider()
st.header("📊 Grafik Prediksi Tahunan Jangka Panjang", divider='orange')

# Logika saat tombol prediksi tahunan ditekan
if submit_yearly:
    with st.spinner(f"⏳ Menghitung prediksi tahunan dari {start_year_graph} sampai {end_year_graph}..."):
        yearly_df = get_yearly_predictions(model_type, start_year_graph, end_year_graph)

    if not yearly_df.empty:
        yearly_avg = yearly_df.groupby('YEAR')['PREDICTION'].mean().reset_index().round(3)
        fig_yearly = px.line(yearly_avg, x='YEAR', y='PREDICTION', title=f"Prediksi Rata-rata Tahunan ({model_type})", markers=True, line_shape='spline', labels={"PREDICTION": "Rata-rata Radiasi (kWh/m²/hari)", "YEAR": "Tahun"})
        fig_yearly.update_traces(line=dict(width=3))
        fig_yearly.update_layout(xaxis=dict(dtick=1))
        st.plotly_chart(fig_yearly, use_container_width=True)

        with st.expander("📄 Lihat Data Tahunan (Rata-rata Semua Lokasi)"):
            st.dataframe(yearly_avg, use_container_width=True)
            csv_yearly = yearly_avg.to_csv(index=False).encode('utf-8')
            st.download_button(label="📥 Unduh Data Grafik Tahunan (CSV)", data=csv_yearly, file_name=f"prediksi_tahunan_{start_year_graph}_{end_year_graph}.csv", mime="text/csv")
    else:
        st.warning("Gagal menghasilkan data untuk prediksi tahunan. Periksa kembali folder model dan data historis.")