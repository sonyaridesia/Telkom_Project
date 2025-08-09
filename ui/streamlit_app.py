import streamlit as st
import requests
import pandas as pd

# --- Konfigurasi Halaman ---
st.set_page_config(page_title="Job Matching - Telkom", layout="wide")

# --- Kustomisasi CSS (Dengan Perbaikan) ---
st.markdown("""
<style>
    /* Menghilangkan padding atas dari kontainer utama Streamlit */
    .block-container {
        padding-top: 2rem !important; /* Anda bisa sesuaikan nilai ini */
        padding-bottom: 1rem;
    }

    /* Menargetkan div spesifik Streamlit untuk header agar lebih presisi */
    [data-testid="stHorizontalBlock"] {
        align-items: center; /* Membuat semua item di header (logo, judul, tombol) sejajar di tengah */
    }

    .header-title {
        text-align: left;
        color: #333;
        margin: 0;
        padding-left: 20px;
        border-left: 2px solid #d71920;
        font-weight: 500;
        font-size: 1.5em;
    }
</style>
""", unsafe_allow_html=True)


# --- HEADER / NAVBAR ---
col1, col2, col3 = st.columns([0.25, 0.45, 0.3])
with col1:
    st.image("logo.png", width=150)
with col2:
    st.markdown("<h2 class='header-title'>Job Recommendation</h2>", unsafe_allow_html=True)
with col3:
    sub_col1, sub_col2 = st.columns(2)
    with sub_col1:
        st.button("Register")
    with sub_col2:
        st.button("Log In", type="primary")

st.markdown("---") # Garis pemisah



# --- FORM JOB MATCHING (Langsung ke Inti Aplikasi) ---
st.markdown("""
    <h1 style='text-align: center; color:#d71920;'>🔍 Job Matching Recommendation</h1>
    <p style='text-align: center;'>Masukkan deskripsi kebutuhan posisi dan sistem akan merekomendasikan 5 mentee terbaik.</p>
""", unsafe_allow_html=True)

with st.form("job_matching_form"):
    col1, col2 = st.columns(2)
    with col1:
        job_position = st.text_input("Job Position", placeholder="Contoh: Data Scientist")
        required_tools = st.text_area("Required Tools (Pisahkan dengan koma)", placeholder="Contoh: Python, SQL, Power BI")
    with col2:
        required_role_title = st.text_input("Role Title", placeholder="Contoh: Data Analyst Intern")
        required_skills = st.text_area("Required Skills (Pisahkan dengan koma)", placeholder="Contoh: Machine Learning, Data Analysis")

    _, col_submit, _ = st.columns([2, 1, 2])
    with col_submit:
        submitted = st.form_submit_button("🔎 Cari Rekomendasi", use_container_width=True)

# --- Submit Request ---
if submitted:
    if not all([job_position, required_tools, required_skills, required_role_title]):
        st.warning("Mohon lengkapi semua field.")
    else:
        try:
            with st.spinner("Mengirim data ke sistem..."):
                # Endpoint backend
                url = "http://api:8000/recommend"
                headers = {
                    "x-api-key": "internship2025"
                }
                payload = {
                    "job_position": job_position,
                    "required_tools": required_tools,
                    "required_skills": required_skills,
                    "required_role_title": required_role_title
                }

                response = requests.post(url, json=payload, headers=headers)

            # --- Tampilkan Hasil ---
            if response.status_code == 200:
                data = response.json()
                st.success(f"✅ {len(data['top_recommendations'])} Rekomendasi ditemukan dalam {data['elapsed_time_seconds']} detik")
                
                # Buat tabel dari hasil
                df = pd.DataFrame(data["top_recommendations"])
                df = df.rename(columns={
                    "rank": "Ranking",
                    "mentee_name": "Nama",
                    "mentee_title": "Judul",
                    "mentee_skill": "Skill",
                    "mentee_tools": "Tools",
                    "mentee_position": "Posisi",
                    "score": "Skor"
                })
                st.dataframe(df.style.highlight_max(axis=0, subset=["Skor"], color="#d71920"))
            else:
                st.error(f"Terjadi kesalahan: {response.text}")
        except Exception as e:
            st.error(f"Gagal menghubungi backend: {e}")