from PyPDF2 import PdfReader
from pdf2image import convert_from_path
import io
import fitz  # PyMuPDF
import requests
import tempfile
import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import base64
import json
import aiofiles
from PIL import Image
import uvicorn

app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ✅ Single model for both vision and text — lighter and faster than gemma3:12b
MODEL_NAME = "llava-phi3"

OLLAMA_URL = "http://localhost:11434/api/generate"

CATEGORIES: List[str] = [
    'Passport',
    'Driving License',
    'Bills or Receipts',
    'Insurance Document',
    'Receipts',
    'Bank Statement',
    'Birth certificate',
    'Earning Statement',
    'Letter',
    'Forms',
    'Meeting Minutes',
    'Official Letter',
    'Demand Notice',
    'Chat/Message Conversation',
    'Mobile Phone Screenshot',
]


###### Utility Methods

def encode_image_to_base64(image_path: str) -> str:
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


def extract_json_from_response(raw: str) -> dict:
    """Pull first JSON object from model response string."""
    start = raw.find('{')
    end = raw.rfind('}') + 1
    if start == -1 or end == 0:
        raise ValueError(f"No JSON found in response: {raw[:300]}")
    json_str = raw[start:end]
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        # Strip markdown fences and retry
        json_str = json_str.replace('```json', '').replace('```', '').strip()
        return json.loads(json_str)


###### LLM Calls

def query_llava_with_image(base64_image: str) -> str:
    """
    Step 1: Send image to llava-phi3 for OCR / text extraction.
    Returns extracted text string.
    """
    print(f"[Vision] Calling {MODEL_NAME} for image extraction...")
    prompt = (
        "Extract all readable text from this image and format it as structured Markdown. "
        "Look across the entire image and retrieve all visible text."
    )
    response = requests.post(
        OLLAMA_URL,
        json={
            'model': MODEL_NAME,
            'prompt': prompt,
            'images': [base64_image],
            'stream': False,
            'options': {
                'temperature': 0.01,
                'top_p': 0.4,
                'top_k': 50,
                'num_predict': 1000,
            }
        },
        timeout=300
    )
    response.raise_for_status()
    extracted = response.json().get('response', '')
    print(f"[Vision] Extracted {len(extracted)} characters.")
    return extracted


def classify_with_llava(extracted_text: str, categories: List[str]) -> dict:
    """
    Step 2: Send extracted text to llava-phi3 for classification.
    Returns parsed classification dict.
    """
    print(f"[Classify] Calling {MODEL_NAME} for classification...")

    is_minimal = len(extracted_text.strip()) < 100
    categories_str = ', '.join(categories)

    if is_minimal:
        prompt = f"""The following text appears minimal, likely from a plain image with little text:

"{extracted_text}"

Return ONLY a valid JSON object, no extra text, no markdown fences:
{{
  "Category": "Image",
  "Confidence": 0.9,
  "Reasoning": "Minimal text detected, likely a plain image or photo.",
  "Sentiment": "N/A",
  "KeyInformation": []
}}"""
    else:
        prompt = f"""Classify the following document text into one of these categories: {categories_str}

TEXT:
"{extracted_text}"

Return ONLY a valid JSON object, no extra text, no markdown fences:
{{
  "Category": "<one of the listed categories>",
  "Confidence": <0.0 to 1.0>,
  "Reasoning": "<brief explanation>",
  "Sentiment": "<brief sentiment or context>",
  "KeyInformation": [
    {{"key": "<label>", "value": "<extracted value>"}},
    {{"key": "<label>", "value": "<extracted value>"}}
  ]
}}"""

    response = requests.post(
        OLLAMA_URL,
        json={
            'model': MODEL_NAME,
            'prompt': prompt,
            'stream': False,
            'options': {
                'temperature': 0.01,
                'top_p': 0.4,
                'top_k': 50,
                'num_predict': 1000,
            }
        },
        timeout=300
    )
    response.raise_for_status()
    raw = response.json().get('response', '{}')
    print(f"[Classify] Raw response snippet: {raw[:200]}")

    try:
        return extract_json_from_response(raw)
    except Exception as e:
        print(f"[Classify] JSON parse failed: {e}")
        return {
            "Category": "Unknown",
            "Confidence": 0.0,
            "Reasoning": f"Parse error: {str(e)}",
            "Sentiment": "N/A",
            "KeyInformation": []
        }


def normalise_key_info(key_info) -> list:
    """Normalise KeyInformation to always be a list of {key, value} dicts."""
    if not key_info:
        return []
    if isinstance(key_info, dict):
        return [{"key": k, "value": v} for k, v in key_info.items()]
    if isinstance(key_info, list):
        result = []
        for item in key_info:
            if isinstance(item, dict):
                if "key" in item and "value" in item:
                    result.append(item)
                else:
                    for k, v in item.items():
                        result.append({"key": k, "value": str(v)})
            elif isinstance(item, str):
                result.append({"key": "Info", "value": item})
        return result
    return []


###### Endpoint

@app.post("/classify-document/")
async def classify_document_endpoint(
    file: UploadFile = File(...),
    categories: List[str] = CATEGORIES
):
    os.makedirs("temp", exist_ok=True)
    temp_path = f"temp/temp_{file.filename}"

    try:
        # Save uploaded file
        async with aiofiles.open(temp_path, 'wb') as out_file:
            content = await file.read()
            await out_file.write(content)

        pages_base64: List[str] = []

        if file.filename.lower().endswith(".pdf"):
            print(f"[Upload] PDF detected: {file.filename}")
            doc = fitz.open(temp_path)
            for page_num, page in enumerate(doc):
                print(f"[PDF] Rendering page {page_num + 1}")
                pix = page.get_pixmap()
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                pages_base64.append(base64.b64encode(buf.getvalue()).decode('utf-8'))
            doc.close()
        else:
            print(f"[Upload] Image detected: {file.filename}")
            try:
                img = Image.open(temp_path)
                img.verify()
            except Exception:
                raise HTTPException(status_code=400, detail="Invalid or unsupported image file.")
            pages_base64.append(encode_image_to_base64(temp_path))

        print(f"[Upload] Pages to process: {len(pages_base64)}")

        classification_results = []

        for page_num, b64_image in enumerate(pages_base64, start=1):
            print(f"\n[Page {page_num}] ── Starting ──────────────────")

            # Step 1: Vision — extract text from image
            try:
                extracted_text = query_llava_with_image(b64_image)
            except Exception as e:
                raise HTTPException(
                    status_code=500,
                    detail=f"Vision model error on page {page_num}: {str(e)}"
                )

            print(f"[Page {page_num}] Extracted text (first 200 chars): {extracted_text[:200]}")

            # Step 2: Text — classify extracted text
            classification = classify_with_llava(extracted_text, categories)

            # Normalise KeyInformation shape
            classification['KeyInformation'] = normalise_key_info(
                classification.get('KeyInformation', [])
            )

            classification_results.append({
                "PageNumber":     page_num,
                "Category":       classification.get("Category", "Unknown"),
                "Confidence":     classification.get("Confidence", 0.0),
                "Reasoning":      classification.get("Reasoning", ""),
                "Sentiment":      classification.get("Sentiment", "N/A"),
                "KeyInformation": classification['KeyInformation'],
                "Relevant":       "No" if classification.get("Category") in ("Image", "Unknown") else "Yes"
            })

            print(f"[Page {page_num}] Category: {classification.get('Category')} | Confidence: {classification.get('Confidence')}")

        # ✅ Return dict directly — no json.dumps needed
        return {
            "fileName": file.filename,
            "classifyresults": classification_results
        }

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
