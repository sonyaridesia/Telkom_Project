from fastapi import FastAPI, Request, HTTPException, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security.api_key import APIKeyHeader
import joblib
import pandas as pd
from pydantic import BaseModel
import time
from loguru import logger
from tabulate import tabulate
import difflib


# (Opsional) Simpan log ke file log/debug.log
logger.add("log/debug.log", rotation="500 KB", level="DEBUG", backtrace=True, diagnose=True)

# Load model dan vectorizer
RandomForestClassifier = joblib.load("model/matching-model.pkl")
vectorizer = joblib.load("model/tf-idfvectorizer.pkl")

# Load data mentee untuk scoring
mentee_data = pd.read_csv("data/new_mentee.csv")
mentee_data.fillna('', inplace=True)

# Kolom yang akan digabung untuk vectorizer input
text_cols = ['job_position', 'required_tools', 'required_skills', 'required_role_title',
             'mentee_name', 'mentee_title', 'mentee_skill', 'mentee_tools', 'mentee_position']

# FastAPI setup
app = FastAPI()

# Middleware CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API Key valid
API_KEY = "internship2025"
api_key_header = APIKeyHeader(name="x-api-key", auto_error=False)

# Request body schema
class RoleRequest(BaseModel):
    job_position: str
    required_tools: str
    required_skills: str
    required_role_title: str

@app.post("/recommend")
async def recommend_mentees(
    request: Request,
    role: RoleRequest,
    api_key: str = Security(api_key_header)
):
    start_time = time.time()

    if api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")

    logger.debug("API key validated successfully.")
    logger.debug(f"Incoming role request: {role.dict()}")

    df = mentee_data.copy()

    # Normalisasi input
    required_title = role.required_role_title.strip().lower()
    required_tools = [tool.strip() for tool in role.required_tools.lower().split(",")]
    required_skills = [skill.strip() for skill in role.required_skills.lower().split(",")]
    job_position = role.job_position.strip().lower()

    logger.debug(f"Required tools input: {required_tools}")
    logger.debug(f"Required skills input: {required_skills}")

    # Normalisasi kolom mentee
    df['mentee_title'] = df['mentee_title'].astype(str).str.strip().str.lower()
    df['mentee_tools'] = df['mentee_tools'].astype(str).str.strip().str.lower()
    df['mentee_skill'] = df['mentee_skill'].astype(str).str.strip().str.lower()
    df['mentee_position'] = df['mentee_position'].astype(str).str.strip().str.lower()

    # LEVEL 1: exact title match
    filtered_df = df[df['mentee_title'].str.contains(required_title, na=False)]

    # LEVEL 2: title similarity jika exact kosong
    if filtered_df.empty:
        logger.warning("Tidak ada mentee dengan title sesuai required_role_title. Mencoba mencari title yang mirip...")

        # Cari title yang mirip
        all_titles = df['mentee_title'].dropna().unique().tolist()
        similar_titles = difflib.get_close_matches(required_title, all_titles, n=3, cutoff=0.6)
        logger.debug(f"Similar titles found: {similar_titles}")

        if similar_titles:
            filtered_df = df[df['mentee_title'].isin(similar_titles)]

            # Gabungkan dengan filter skill/tools
            filtered_df = filtered_df[
                filtered_df['mentee_tools'].apply(lambda x: any(tool in x for tool in required_tools)) |
                filtered_df['mentee_skill'].apply(lambda x: any(skill in x for skill in required_skills))
            ]
            logger.debug("Hasil pencarian dari title mirip dan skill/tools cocok.")

    # LEVEL 3: fallback skill/tools saja
    if filtered_df.empty:
        logger.warning("Tidak ada mentee yang cocok dari title maupun mirip. Fallback ke skill/tools saja.")
        logger.debug(f"Contoh mentee_skill: {df['mentee_skill'].dropna().sample(min(3, len(df))).tolist()}")
        logger.debug(f"Contoh mentee_tools: {df['mentee_tools'].dropna().sample(min(3, len(df))).tolist()}")

        filtered_df = df[
            df['mentee_tools'].apply(lambda x: any(tool in x for tool in required_tools)) |
            df['mentee_skill'].apply(lambda x: any(skill in x for skill in required_skills))
        ]

    # Jika tetap kosong
    if filtered_df.empty:
        logger.warning("Tidak ada mentee yang cocok setelah semua fallback.")
        return {
            "status": "no_match",
            "message": "Tidak ada mentee yang cocok berdasarkan role title maupun skill/tools.",
            "top_recommendations": []
        }

    # Tambahkan input ke dataframe untuk kombinasi teks
    filtered_df = filtered_df.copy()
    filtered_df['job_position'] = role.job_position
    filtered_df['required_tools'] = role.required_tools
    filtered_df['required_skills'] = role.required_skills
    filtered_df['required_role_title'] = role.required_role_title

    # Gabungkan kolom teks untuk vektorisasi
    filtered_df['combined_text'] = filtered_df[text_cols].agg(' '.join, axis=1)

    # Vektorisasi
    X_input = vectorizer.transform(filtered_df['combined_text'])

    # Prediksi skor
    if hasattr(RandomForestClassifier, "predict_proba"):
        proba = RandomForestClassifier.predict_proba(X_input)[:, 1]
    else:
        proba = RandomForestClassifier.predict(X_input)

    filtered_df['recommendation_score'] = proba

    # Urutkan dan ambil top 5
    top_n = filtered_df.sort_values(by='recommendation_score', ascending=False).head(5).reset_index(drop=True)

    logger.debug("Top-N Recommendations:\n" + tabulate(
        top_n[['mentee_name', 'mentee_title', 'mentee_skill', 'mentee_tools', 'mentee_position', 'recommendation_score']],
        headers="keys", tablefmt="grid", showindex=False
    ))

    # Format response
    recommendations = []
    for i, row in top_n.iterrows():
        recommendations.append({
            "rank": i + 1,
            "mentee_name": row['mentee_name'],
            "mentee_title": row['mentee_title'],
            "mentee_skill": row['mentee_skill'],
            "mentee_tools": row['mentee_tools'],
            "mentee_position": row['mentee_position'],
            "score": round(row['recommendation_score'], 4)
        })

    elapsed_time = round(time.time() - start_time, 3)
    logger.debug(f"Elapsed time: {elapsed_time}s")
    logger.debug(f"Final response: {recommendations}")

    return {
        "status": "success",
        "elapsed_time_seconds": elapsed_time,
        "top_recommendations": recommendations
    }




@app.get("/", include_in_schema=False)
async def root():
    return {"message": "Job Matching API is running"}
