
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error


# =====================================================
# KONFIGURASI HALAMAN
# =====================================================

st.set_page_config(
    page_title="Forecast Business",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# CUSTOM CSS - NAVY & TURQUOISE
# =====================================================

st.markdown("""
<style>

/* Background utama */
.stApp {
    background-color: #F3F7FA;
    color: #172B46;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #101D35 0%,
        #172D49 100%
    );
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

/* Judul utama */
.main-title {
    font-size: 32px;
    font-weight: 800;
    color: #14243D;
    margin-bottom: 3px;
}

.main-subtitle {
    color: #718096;
    font-size: 14px;
    margin-bottom: 25px;
}

/* Header section */
.section-title {
    color: #14243D;
    font-size: 23px;
    font-weight: 750;
    margin-top: 12px;
    margin-bottom: 15px;
}

/* Kartu metrik */
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E4EBF2;
    border-left: 5px solid #16B8B0;
    border-radius: 13px;
    padding: 19px;
    box-shadow: 0 3px 12px rgba(16, 29, 53, 0.05);
}

div[data-testid="stMetricLabel"] {
    color: #718096;
    font-weight: 600;
}

div[data-testid="stMetricValue"] {
    color: #14243D;
    font-weight: 800;
}

/* Tombol */
.stButton > button {
    background: #16B8B0;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 22px;
    font-weight: 700;
    transition: 0.2s;
}

.stButton > button:hover {
    background: #109A94;
    color: white;
    border: none;
}

/* Download */
.stDownloadButton > button {
    background: #14243D;
    color: white;
    border-radius: 9px;
    border: none;
    font-weight: 600;
}

.stDownloadButton > button:hover {
    background: #203C5E;
    color: white;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border: 1px solid #E1E8EF;
    border-radius: 10px;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #BDE0FE;
    border-radius: 10px;
    padding: 8px;
}

/* Info */
div[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Divider */
hr {
    border-color: #DFE7EF;
}

/* Radio */
[data-testid="stRadio"] label {
    font-weight: 600;
}

/* Footer */
.footer {
    text-align: center;
    color: #8290A3;
    font-size: 12px;
    padding: 25px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# HEADER APLIKASI
# =====================================================

st.markdown("""
<div class="main-title">
    📈 FORECAST BUSINESS
</div>

<div class="main-subtitle">
    SISTEM PERAMALAN KUNJUNGAN WISATAWAN
    <br>
    Powered by Facebook Prophet
</div>
""", unsafe_allow_html=True)


# =====================================================
# SIDEBAR NAVIGASI
# =====================================================

st.sidebar.markdown("""
<div style="padding: 12px 0 20px 0;">
    <div style="font-size:30px; font-weight:800;">
        📈 FORECAST
    </div>
    <div style="font-size:12px; color:#AFC2D9;">
        BUSINESS ANALYTICS
    </div>
</div>
""", unsafe_allow_html=True)

st.sidebar.divider()

st.sidebar.markdown("### MENU UTAMA")

menu = st.sidebar.radio(
    "Navigasi",
    [
        "Dashboard",
        "Data Historis",
        "Peramalan",
        "Evaluasi Model"
    ],
    label_visibility="collapsed"
)

st.sidebar.divider()

st.sidebar.markdown("### DATASET")

file = st.sidebar.file_uploader(
    "Upload Dataset Excel",
    type=["xlsx", "xls"],
    help="Upload file Excel yang berisi tanggal dan jumlah kunjungan."
)

st.sidebar.divider()

st.sidebar.markdown("""
<div style="font-size:12px; color:#AFC2D9;">
    FORECAST BUSINESS<br>
    Metode: Prophet<br>
    Forecast: 12 Bulan
</div>
""", unsafe_allow_html=True)


# =====================================================
# FUNGSI FORMAT ANGKA
# =====================================================

def format_angka(nilai):
    return f"{nilai:,.0f}".replace(",", ".")


# =====================================================
# FUNGSI PEMBERSIHAN ANGKA
# SAMA SEPERTI GOOGLE COLAB
# =====================================================

def ubah_angka(nilai):

    if pd.isna(nilai):
        return np.nan

    if isinstance(
        nilai,
        (int, float, np.integer, np.floating)
    ):
        return float(nilai)

    nilai = str(nilai).strip()

    if nilai == "":
        return np.nan

    nilai = nilai.replace(".", "").replace(",", ".")

    return pd.to_numeric(
        nilai,
        errors="coerce"
    )


# =====================================================
# FUNGSI PERSIAPAN DATA
# SAMA SEPERTI GOOGLE COLAB
# =====================================================

def persiapan_data(file):

    # Membaca Excel dengan header baris ke-3
    df = pd.read_excel(
        file,
        header=2
    )

    if df.empty:
        raise ValueError("Dataset Excel kosong.")

    if len(df.columns) < 2:
        raise ValueError(
            "Dataset harus memiliki minimal dua kolom."
        )

    # Mengambil dua kolom pertama
    data = df.iloc[:, :2].copy()

    data.columns = ["ds", "y"]

    # Konversi tanggal
    data["ds"] = pd.to_datetime(
        data["ds"],
        errors="coerce",
        dayfirst=True
    )

    # Konversi jumlah kunjungan
    data["y"] = data["y"].apply(ubah_angka)

    # Menghapus data kosong
    data = data.dropna(
        subset=["ds", "y"]
    )

    # Mengubah tanggal menjadi awal bulan
    data["ds"] = (
        data["ds"]
        .dt.to_period("M")
        .dt.to_timestamp()
    )

    # Menggabungkan data berdasarkan bulan
    data = (
        data.groupby(
            "ds",
            as_index=False
        )["y"]
        .sum()
        .sort_values("ds")
        .reset_index(drop=True)
    )

    if len(data) < 3:
        raise ValueError(
            "Data harus memiliki minimal 3 observasi bulanan."
        )

    if (data["y"] < 0).any():
        raise ValueError(
            "Jumlah kunjungan tidak boleh bernilai negatif."
        )

    return data


# =====================================================
# FUNGSI MODEL FORECAST
# SAMA SEPERTI GOOGLE COLAB
# =====================================================

def buat_model_forecast():

    return Prophet(
        yearly_seasonality="auto",
        weekly_seasonality=False,
        daily_seasonality=False,
        interval_width=0.95
    )


# =====================================================
# FUNGSI MODEL EVALUASI
# SAMA SEPERTI GOOGLE COLAB
# =====================================================

def buat_model_evaluasi():

    return Prophet(
        yearly_seasonality="auto",
        weekly_seasonality=False,
        daily_seasonality=False
    )


# =====================================================
# FUNGSI EVALUASI MODEL
# =====================================================

def evaluasi_model(data):

    if len(data) < 24:
        raise ValueError(
            "Evaluasi membutuhkan minimal 24 observasi bulanan."
        )

    # Pembagian data training dan testing
    train = data.iloc[:-12].copy()

    test = data.iloc[-12:].copy()

    # Membuat model evaluasi
    model_eval = buat_model_evaluasi()

    # Melatih model
    model_eval.fit(train)

    # Membuat future dataframe
    future_test = model_eval.make_future_dataframe(
        periods=12,
        freq="MS"
    )

    # Melakukan prediksi
    forecast_test = model_eval.predict(
        future_test
    )

    # Mengambil prediksi pada tanggal testing
    pred_test = forecast_test[
        forecast_test["ds"].isin(test["ds"])
    ][["ds", "yhat"]]

    # Menggabungkan data aktual dan prediksi
    hasil = pd.merge(
        test,
        pred_test,
        on="ds",
        how="inner"
    )

    if len(hasil) != len(test):
        raise ValueError(
            "Jumlah prediksi tidak sama dengan data testing."
        )

    aktual = hasil["y"].values

    prediksi = hasil["yhat"].values

    # Menghitung MAE
    mae = mean_absolute_error(
        aktual,
        prediksi
    )

    # Menghitung MSE
    mse = mean_squared_error(
        aktual,
        prediksi
    )

    # Menghitung RMSE
    rmse = np.sqrt(mse)

    # Menghitung MAPE
    mask = aktual != 0

    if mask.sum() > 0:

        mape = np.mean(
            np.abs(
                (
                    aktual[mask] - prediksi[mask]
                ) / aktual[mask]
            )
        ) * 100

    else:

        mape = np.nan

    return {
        "train": train,
        "test": test,
        "hasil": hasil,
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "mape": mape
    }


# =====================================================
# PROSES DATA
# =====================================================

if file is None:

    st.markdown(
        '<div class="section-title">Selamat Datang!</div>',
        unsafe_allow_html=True
    )

    st.info(
        "Silakan upload dataset Excel melalui sidebar "
        "untuk mulai menggunakan Forecast Business."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Metode Peramalan", "Prophet")

    with col2:
        st.metric("Periode Forecast", "12 Bulan")

    with col3:
        st.metric("Evaluasi", "4 Metrik")

    st.markdown("""
    ### Petunjuk Penggunaan

    1. Upload dataset Excel melalui sidebar.
    2. Pastikan dua kolom pertama berisi tanggal dan jumlah kunjungan.
    3. Pilih menu Dashboard, Data Historis, Peramalan,
       atau Evaluasi Model.
    """)

    st.stop()


try:

    # Membaca dan memproses data
    data = persiapan_data(file)

    st.sidebar.success("Dataset berhasil dibaca!")

    st.sidebar.success(
        f"{len(data)} data siap digunakan."
    )

    st.sidebar.caption(
        f"Periode: {data['ds'].min():%Y} - "
        f"{data['ds'].max():%Y}"
    )

    # Pemeriksaan data untuk memastikan sama dengan Colab
    with st.expander("Pemeriksaan Data untuk Pemodelan"):

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Jumlah Observasi",
                len(data)
            )

        with col2:
            st.metric(
                "Periode Awal",
                data["ds"].min().strftime("%b %Y")
            )

        with col3:
            st.metric(
                "Periode Akhir",
                data["ds"].max().strftime("%b %Y")
            )

        st.write("Data yang digunakan oleh Prophet:")

        st.dataframe(
            data,
            use_container_width=True,
            hide_index=True
        )


    # =================================================
    # DASHBOARD
    # =================================================

    if menu == "Dashboard":

        st.markdown(
            '<div class="section-title">Dashboard</div>',
            unsafe_allow_html=True
        )

        st.write(
            "Ringkasan data historis kunjungan wisatawan."
        )

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Jumlah Data",
                format_angka(len(data))
            )

        with col2:
            st.metric(
                "Total Kunjungan",
                format_angka(data["y"].sum())
            )

        with col3:
            st.metric(
                "Rata-rata Kunjungan",
                format_angka(data["y"].mean())
            )

        with col4:
            st.metric(
                "Data Terakhir",
                data["ds"].max().strftime("%b %Y")
            )

        st.divider()

        st.markdown(
            '<div class="section-title">'
            'Tren Kunjungan Wisatawan'
            '</div>',
            unsafe_allow_html=True
        )

        fig = px.line(
            data,
            x="ds",
            y="y",
            markers=True,
            labels={
                "ds": "Tanggal",
                "y": "Jumlah Kunjungan"
            }
        )

        fig.update_traces(
            line=dict(color="#16B8B0", width=3),
            marker=dict(size=7)
        )

        fig.update_layout(
            template="plotly_white",
            height=430,
            hovermode="x unified",
            margin=dict(l=20, r=20, t=30, b=20),
            xaxis_title="Periode",
            yaxis_title="Jumlah Kunjungan"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.divider()

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("### Informasi Dataset")

            st.write(
                "**Tanggal Awal:**",
                data["ds"].min().strftime("%d-%m-%Y")
            )

            st.write(
                "**Tanggal Akhir:**",
                data["ds"].max().strftime("%d-%m-%Y")
            )

            st.write(
                "**Jumlah Observasi:**",
                len(data)
            )

        with col2:

            st.markdown("### Statistik Kunjungan")

            st.write(
                "**Kunjungan Tertinggi:**",
                format_angka(data["y"].max())
            )

            st.write(
                "**Kunjungan Terendah:**",
                format_angka(data["y"].min())
            )

            st.write(
                "**Standar Deviasi:**",
                f"{data['y'].std():,.2f}"
                if len(data) > 1 else "N/A"
            )


    # =================================================
    # DATA HISTORIS
    # =================================================

    elif menu == "Data Historis":

        st.markdown(
            '<div class="section-title">Data Historis</div>',
            unsafe_allow_html=True
        )

        st.write(
            "Data historis kunjungan wisatawan "
            "yang digunakan dalam pemodelan Prophet."
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Jumlah Observasi",
                format_angka(len(data))
            )

        with col2:
            st.metric(
                "Total Kunjungan",
                format_angka(data["y"].sum())
            )

        with col3:
            st.metric(
                "Rata-rata",
                format_angka(data["y"].mean())
            )

        st.divider()

        st.markdown("### Tabel Data Historis")

        display_data = data.copy()

        display_data["ds"] = (
            display_data["ds"].dt.strftime("%Y-%m-%d")
        )

        display_data.columns = [
            "Tanggal",
            "Jumlah Kunjungan"
        ]

        st.dataframe(
            display_data,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            label="⬇ Download Data Historis",
            data=display_data.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="data_historis.csv",
            mime="text/csv"
        )


    # =================================================
    # PERAMALAN
    # =================================================

    elif menu == "Peramalan":

        st.markdown(
            '<div class="section-title">'
            'Peramalan Kunjungan Wisatawan'
            '</div>',
            unsafe_allow_html=True
        )

        st.write(
            "Peramalan jumlah kunjungan wisatawan "
            "menggunakan metode Facebook Prophet."
        )

        periode = 12

        st.info(
            "Periode peramalan ditetapkan selama "
            "12 bulan ke depan."
        )

        st.markdown("### Pengaturan Peramalan")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Data Training",
                format_angka(len(data))
            )

        with col2:
            st.metric(
                "Periode Forecast",
                "12 Bulan"
            )

        if st.button(
            "🚀 Mulai Peramalan",
            use_container_width=True
        ):

            if len(data) < 3:

                st.error(
                    "Data tidak mencukupi untuk peramalan."
                )

            else:

                with st.spinner(
                    "Sedang menghitung peramalan Prophet..."
                ):

                    # Model sama seperti Google Colab
                    model = buat_model_forecast()

                    model.fit(
                        data[["ds", "y"]]
                    )

                    future = model.make_future_dataframe(
                        periods=periode,
                        freq="MS"
                    )

                    forecast = model.predict(future)

                    hasil = forecast[
                        forecast["ds"] > data["ds"].max()
                    ][
                        ["ds", "yhat", "yhat_lower", "yhat_upper"]
                    ].copy()

                    hasil.columns = [
                        "Tanggal",
                        "Hasil Peramalan",
                        "Batas Bawah",
                        "Batas Atas"
                    ]

                st.success(
                    "Peramalan berhasil dilakukan!"
                )

                st.divider()

                st.markdown(
                    "### Grafik Hasil Peramalan"
                )

                fig_forecast = go.Figure()

                fig_forecast.add_trace(
                    go.Scatter(
                        x=data["ds"],
                        y=data["y"],
                        mode="lines+markers",
                        name="Data Aktual",
                        line=dict(
                            color="#14243D",
                            width=2.5
                        )
                    )
                )

                fig_forecast.add_trace(
                    go.Scatter(
                        x=forecast["ds"],
                        y=forecast["yhat"],
                        mode="lines",
                        name="Hasil Peramalan",
                        line=dict(
                            color="#16B8B0",
                            width=3
                        )
                    )
                )

                fig_forecast.add_trace(
                    go.Scatter(
                        x=forecast["ds"],
                        y=forecast["yhat_upper"],
                        mode="lines",
                        line=dict(width=0),
                        showlegend=False,
                        name="Batas Atas"
                    )
                )

                fig_forecast.add_trace(
                    go.Scatter(
                        x=forecast["ds"],
                        y=forecast["yhat_lower"],
                        mode="lines",
                        fill="tonexty",
                        fillcolor="rgba(22,184,176,0.15)",
                        line=dict(width=0),
                        name="Interval Ketidakpastian"
                    )
                )

                fig_forecast.update_layout(
                    template="plotly_white",
                    height=470,
                    hovermode="x unified",
                    xaxis_title="Tanggal",
                    yaxis_title="Jumlah Kunjungan",
                    margin=dict(
                        l=20,
                        r=20,
                        t=30,
                        b=20
                    )
                )

                st.plotly_chart(
                    fig_forecast,
                    use_container_width=True
                )

                st.divider()

                st.markdown(
                    "### Tabel Hasil Peramalan"
                )

                hasil_display = hasil.copy()

                hasil_display["Tanggal"] = (
                    hasil_display["Tanggal"]
                    .dt.strftime("%Y-%m-%d")
                )

                st.dataframe(
                    hasil_display.round(0),
                    use_container_width=True,
                    hide_index=True
                )

                st.download_button(
                    label="⬇ Download Hasil Peramalan",
                    data=hasil_display.to_csv(
                        index=False
                    ).encode("utf-8"),
                    file_name="hasil_peramalan_prophet.csv",
                    mime="text/csv"
                )


    # =================================================
    # EVALUASI MODEL
    # =================================================

    elif menu == "Evaluasi Model":

        st.markdown(
            '<div class="section-title">'
            'Evaluasi Model Prophet'
            '</div>',
            unsafe_allow_html=True
        )

        st.write(
            "Evaluasi dilakukan dengan membagi "
            "12 bulan terakhir sebagai data testing "
            "dan seluruh data sebelumnya sebagai training."
        )

        jumlah_data = len(data)

        jumlah_train = jumlah_data - 12
        jumlah_test = 12

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Total Data",
                format_angka(jumlah_data)
            )

        with col2:
            st.metric(
                "Data Training",
                format_angka(max(jumlah_train, 0))
            )

        with col3:
            st.metric(
                "Data Testing",
                format_angka(jumlah_test)
            )

        st.divider()

        if jumlah_data < 24:

            st.error(
                "Evaluasi model membutuhkan minimal "
                "24 observasi bulanan."
            )

        else:

            st.markdown("### Pembagian Data")

            col1, col2 = st.columns(2)

            with col1:

                st.info(
                    f"TRAINING: {jumlah_train} observasi\n\n"
                    f"Periode: "
                    f"{data.iloc[0]['ds']:%Y-%m} sampai "
                    f"{data.iloc[-13]['ds']:%Y-%m}"
                )

            with col2:

                st.warning(
                    f"TESTING: {jumlah_test} observasi\n\n"
                    f"Periode: "
                    f"{data.iloc[-12]['ds']:%Y-%m} sampai "
                    f"{data.iloc[-1]['ds']:%Y-%m}"
                )

            if st.button(
                "📊 Mulai Evaluasi Model",
                use_container_width=True
            ):

                with st.spinner(
                    "Sedang menghitung evaluasi model..."
                ):

                    evaluasi = evaluasi_model(data)

                    st.session_state["hasil_eval"] = (
                        evaluasi["hasil"]
                    )

                    st.session_state["mae"] = evaluasi["mae"]
                    st.session_state["mse"] = evaluasi["mse"]
                    st.session_state["rmse"] = evaluasi["rmse"]
                    st.session_state["mape"] = evaluasi["mape"]

                st.success(
                    "Evaluasi model berhasil dilakukan!"
                )

            if "hasil_eval" in st.session_state:

                hasil_eval = st.session_state["hasil_eval"]

                mae = st.session_state["mae"]
                mse = st.session_state["mse"]
                rmse = st.session_state["rmse"]
                mape = st.session_state["mape"]

                st.divider()

                st.markdown(
                    "### Hasil Evaluasi Model"
                )

                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.metric(
                        "MAE",
                        f"{mae:,.2f}"
                    )

                with col2:
                    st.metric(
                        "MSE",
                        f"{mse:,.2f}"
                    )

                with col3:
                    st.metric(
                        "RMSE",
                        f"{rmse:,.2f}"
                    )

                with col4:
                    st.metric(
                        "MAPE",
                        f"{mape:.2f}%"
                        if np.isfinite(mape)
                        else "N/A"
                    )

                st.divider()

                st.markdown(
                    "### Perbandingan Aktual dan Prediksi"
                )

                hasil_eval_display = hasil_eval.copy()

                hasil_eval_display = hasil_eval_display.rename(
                    columns={
                        "ds": "Tanggal",
                        "y": "Aktual",
                        "yhat": "Prediksi"
                    }
                )

                hasil_eval_display["Tanggal"] = (
                    hasil_eval_display["Tanggal"]
                    .dt.strftime("%Y-%m-%d")
                )

                st.dataframe(
                    hasil_eval_display.round(2),
                    use_container_width=True,
                    hide_index=True
                )

                st.divider()

                st.markdown(
                    "### Grafik Evaluasi Model"
                )

                fig_eval = go.Figure()

                fig_eval.add_trace(
                    go.Scatter(
                        x=hasil_eval["ds"],
                        y=hasil_eval["y"],
                        mode="lines+markers",
                        name="Data Aktual",
                        line=dict(
                            color="#14243D",
                            width=3
                        )
                    )
                )

                fig_eval.add_trace(
                    go.Scatter(
                        x=hasil_eval["ds"],
                        y=hasil_eval["yhat"],
                        mode="lines+markers",
                        name="Hasil Prediksi",
                        line=dict(
                            color="#16B8B0",
                            width=3,
                            dash="dash"
                        )
                    )
                )

                fig_eval.update_layout(
                    template="plotly_white",
                    height=430,
                    hovermode="x unified",
                    xaxis_title="Tanggal",
                    yaxis_title="Jumlah Kunjungan",
                    margin=dict(
                        l=20,
                        r=20,
                        t=30,
                        b=20
                    )
                )

                st.plotly_chart(
                    fig_eval,
                    use_container_width=True
                )

                st.download_button(
                    label="⬇ Download Hasil Evaluasi",
                    data=hasil_eval_display.to_csv(
                        index=False
                    ).encode("utf-8"),
                    file_name="hasil_evaluasi_prophet.csv",
                    mime="text/csv"
                )


except Exception as e:

    st.error(
        f"Terjadi kesalahan saat memproses aplikasi: {e}"
    )


# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    FORECAST BUSINESS | FACEBOOK PROPHET
    <br>
    Sistem Peramalan Kunjungan Wisatawan
</div>
""", unsafe_allow_html=True)
