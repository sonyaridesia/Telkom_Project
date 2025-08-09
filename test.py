from fastapi import FastAPI, Request, HTTPException, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security.api_key import APIKeyHeader
import joblib
import pandas as pd
from pydantic import BaseModel
import time
from loguru import logger
from tabulate import tabulate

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

    # Validasi API Key
    if api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")

    logger.debug("API key validated successfully.")
    logger.debug(f"Incoming role request: {role.dict()}")

    # Salin data mentee
    df = mentee_data.copy()

    # FILTER mentee yang sesuai role
    filtered_df = df[df['mentee_title'].str.lower().str.contains(role.required_role_title.lower())]

    if filtered_df.empty:
        logger.warning("Tidak ada mentee dengan title sesuai required_role_title.")
        return {
            "status": "no_match",
            "message": f"Tidak ada mentee dengan title yang cocok untuk '{role.required_role_title}'.",
            "top_recommendations": []
        }

    # Tambahkan data dari input ke semua baris untuk keperluan kombinasi text
    filtered_df['job_position'] = role.job_position
    filtered_df['required_tools'] = role.required_tools
    filtered_df['required_skills'] = role.required_skills
    filtered_df['required_role_title'] = role.required_role_title

    filtered_df['combined_text'] = filtered_df[text_cols].agg(' '.join, axis=1)

    # Vectorizer
    X_input = vectorizer.transform(filtered_df['combined_text'])

    # Prediksi probabilitas
    if hasattr(RandomForestClassifier, "predict_proba"):
        proba = RandomForestClassifier.predict_proba(X_input)[:, 1]
    else:
        proba = RandomForestClassifier.predict(X_input)

    logger.debug(f"Predicted probabilities: {proba[:10]}")

    filtered_df['recommendation_score'] = proba
    top_n = filtered_df.sort_values(by='recommendation_score', ascending=False).head(5)

    # Tampilkan log tabel
    logger.debug("Top-N Recommendations:\n" + tabulate(
        top_n[['mentee_name', 'mentee_title', 'mentee_skill', 'mentee_tools', 'mentee_position', 'recommendation_score']],
        headers="keys", tablefmt="grid", showindex=False
    ))

    # Buat response
    recommendations = []
    for idx, row in top_n.iterrows():
        recommendations.append({
            "rank": idx + 1,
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
