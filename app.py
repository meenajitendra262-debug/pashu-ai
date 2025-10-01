from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
import httpx
from typing import Optional, Dict, Any
from cachetools import TTLCache, cached
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_API_MODEL = os.getenv("OPENAI_API_MODEL", "gpt-5-thinking-mini")
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
AGMARKNET_API_KEY = os.getenv("AGMARKNET_API_KEY")  # optional

if not OPENAI_API_KEY:
    raise RuntimeError("Please set OPENAI_API_KEY in environment")

app = FastAPI(title="Pashu.ai Backend")

# --- CORS so the frontend (pashu.ai) can call this API from the browser ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://pashu.ai", "https://www.pashu.ai", "http://localhost:8000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# small in-memory caches
chat_cache = TTLCache(maxsize=1000, ttl=60*5)  # 5 min cache
mandi_cache = TTLCache(maxsize=2000, ttl=60*10)  # 10 min

class ChatRequest(BaseModel):
    user_id: Optional[str] = None
    message: str
    language: Optional[str] = "hi"  # "hi" for Hindi, "en" for English

async def call_openai_chat(user_message: str, language: str, user_id: Optional[str]=None) -> str:
    system_prompt = (
        "You are Pashu.ai — a helpful, concise agricultural & livestock assistant for Indian farmers. "
        "Answer in the user's language (Hindi for 'hi', English for 'en'). "
        "Give practical steps, local units (kg/acre/ha), and mention government schemes if relevant. "
        "Always keep tone friendly and simple. If you don't know exact market prices, say so and suggest how to fetch them. "
        "At the end, the assistant should not include long signatures; keep replies short."
    )

    messages = [
        {"role":"system", "content": system_prompt},
        {"role":"user", "content": user_message}
    ]

    headers = {"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"}
    payload = {"model": OPENAI_API_MODEL, "messages": messages, "max_tokens": 600, "temperature": 0.2}

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post("https://api.openai.com/v1/chat/completions", json=payload, headers=headers)
        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail=f"OpenAI API error: {resp.status_code} {resp.text}")
        data = resp.json()
        try:
            content = data["choices"][0]["message"]["content"].strip()
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Bad OpenAI response: {e}")
    return content

@app.post("/api/chat")
async def chat(req: ChatRequest):
    key = f"chat:{req.user_id}:{hash(req.message)}"
    if key in chat_cache:
        return {"from_cache": True, "reply": chat_cache[key]}
    reply = await call_openai_chat(req.message, req.language, req.user_id)
    # Add a short white-label signature (keeps original reply intact)
    signature = "\n\n—\nPashu.ai"
    final_reply = reply + signature
    chat_cache[key] = final_reply
    return {"from_cache": False, "reply": final_reply}

# --- Mandi rates endpoint (sample) ---
@cached(mandi_cache)
def get_sample_mandi_response(crop: str, state: str) -> Dict[str, Any]:
    sample = {
        "crop": crop or "wheat",
        "state": state or "Rajasthan",
        "date": "2025-09-30",
        "mandis": [
            {"name":"Jaipur Mandi", "price_min": 2100, "price_max": 2350, "unit":"₹/quintal"},
            {"name":"Kota Mandi", "price_min": 2050, "price_max": 2300, "unit":"₹/quintal"},
        ],
        "source": "sample-data"
    }
    return sample

@app.get("/api/mandi")
async def mandi(crop: Optional[str] = Query(None), state: Optional[str] = Query(None)):
    try:
        data = get_sample_mandi_response(crop or "wheat", state or "Rajasthan")
        return data
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# --- Weather (OpenWeatherMap) ---
@app.get("/api/weather")
async def weather(lat: float = Query(...), lon: float = Query(...)):
    if not OPENWEATHER_API_KEY:
        raise HTTPException(status_code=400, detail="OPENWEATHER_API_KEY not configured")
    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {"lat": lat, "lon": lon, "appid": OPENWEATHER_API_KEY, "units":"metric", "lang":"en"}
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(url, params=params)
        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail=f"Weather API error: {resp.status_code}")
        payload = resp.json()
    return {
        "location": payload.get("name"),
        "weather": payload.get("weather", [{}])[0].get("description"),
        "temp_c": payload.get("main", {}).get("temp"),
        "humidity": payload.get("main", {}).get("humidity"),
        "wind_m_s": payload.get("wind", {}).get("speed"),
    }

SCHEMES_DB = [
    {"name":"PM-KISAN", "short":"Income support for small farmers", "link":"https://pmkisan.gov.in", "eligibility":"Small & marginal farmers"},
    {"name":"Fasal Bima Yojana", "short":"Crop insurance scheme", "link":"https://pmfby.gov.in", "eligibility":"All farmers opting in"},
]

@app.get("/api/schemes")
async def schemes(query: Optional[str] = Query(None)):
    if not query:
        return {"schemes": SCHEMES_DB}
    q = query.lower()
    matches = [s for s in SCHEMES_DB if q in s["name"].lower() or q in s["short"].lower()]
    return {"schemes": matches}

@app.get("/health")
def health():
    return {"status":"ok", "service":"Pashu.ai", "openai_model": OPENAI_API_MODEL}