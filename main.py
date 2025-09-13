from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# ------------------------------
# Configs
# ------------------------------
MODEL_NAME = "facebook/nllb-200-distilled-600M"

LANG_MAP = {
    "hindi": "hin_Deva",
    "bengali": "ben_Beng",
    "telugu": "tel_Telu",
    "odia": "ory_Orya",
    "marathi": "mar_Deva",
    "kannada": "kan_Knda"
}

# ------------------------------
# Load model & tokenizer 
# ------------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

# ------------------------------
# Request Schema
# ------------------------------
class TranslationRequest(BaseModel):
    lang: Literal["hindi", "bengali", "telugu", "odia", "marathi", "kannada"] = Field(
        ..., description="Target language name"
    )
    text: str = Field(..., description="English text to be translated")

# ------------------------------
# FastAPI App
# ------------------------------
app = FastAPI(title="NLLB Translation Microservice", version="1.0")

@app.post("/translate")
def translate(req: TranslationRequest):
    target_lang = LANG_MAP.get(req.lang.lower())
    if not target_lang:
        raise HTTPException(status_code=400, detail="Unsupported language")

    tokenizer.src_lang = "eng_Latn"
    tokenizer.tgt_lang = target_lang

    inputs = tokenizer(req.text, return_tensors="pt")

    with torch.no_grad():
        generated_tokens = model.generate(
            **inputs,
            forced_bos_token_id=tokenizer.convert_tokens_to_ids(target_lang),
            max_length=512
        )

    translation = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
    return {"translated_text": translation}

@app.get("/languages")
def get_languages():
    return {"available_languages": list(LANG_MAP.keys())}
