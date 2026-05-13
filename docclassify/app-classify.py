"""
CMS Document Classifier API
----------------------------
Runs on g4dn.xlarge (1× T4 16 GB VRAM, 4 vCPU, 16 GB RAM).

Model: minicpm-v (MiniCPM-V 2.6, 8B params, ~6 GB VRAM at Q4)
       Install: ollama pull minicpm-v

Key change from original: single LLM call per page (vision + classify)
instead of two (OCR then classify). Halves latency and VRAM pressure.
"""

import base64
import io
import json
import os
import tempfile
from typing import List, Optional

import aiofiles
import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import fitz  # PyMuPDF
import uvicorn

app = FastAPI(title="CMS Document Classifier", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Configuration ────────────────────────────────────────────────────────────

# minicpm-v: best OCR + document understanding model that fits a T4 (16 GB).
# ~6 GB VRAM at Q4 quantisation, leaving headroom for KV cache.
# Alternatives if you need speed over accuracy:
#   - "gemma3:4b"    (~3 GB, decent OCR, faster)
#   - "qwen2.5vl:7b" (~5.5 GB, strong OCR, similar speed)
MODEL_NAME = os.getenv("OLLAMA_MODEL", "gemma3:12b")

OLLAMA_BASE = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_GENERATE = f"{OLLAMA_BASE}/api/generate"
OLLAMA_CHAT = f"{OLLAMA_BASE}/api/chat"

# Timeout for a single LLM call (seconds)
LLM_TIMEOUT = 300.0

CATEGORIES: List[str] = [
    "Passport",
    "Driving License",
    "Bills or Receipts",
    "Insurance Document",
    "Receipts",
    "Bank Statement",
    "Birth certificate",
    "Earning Statement",
    "Letter",
    "Forms",
    "Meeting Minutes",
    "Official Letter",
    "Demand Notice",
    "Chat/Message Conversation",
    "Mobile Phone Screenshot",
]

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTENSIONS = {".pdf", ".jpg", ".jpeg", ".png", ".tiff", ".tif"}

# Reusable async HTTP client (connection pooling)
http_client = httpx.AsyncClient(timeout=httpx.Timeout(LLM_TIMEOUT, connect=10.0))


# ── Utilities ────────────────────────────────────────────────────────────────

def encode_image_to_base64(image_bytes: bytes) -> str:
    return base64.b64encode(image_bytes).decode("utf-8")


def extract_json_from_response(raw: str) -> dict:
    """Pull first JSON object from model response, handling fences and truncation."""
    # Strip markdown fences BEFORE looking for braces
    cleaned = raw.replace('```json', '').replace('```', '').strip()

    start = cleaned.find('{')
    end = cleaned.rfind('}') + 1

    if start == -1:
        raise ValueError(f"No JSON found in response: {raw[:300]}")

    if end == 0 or end <= start:
        # Response was truncated — try to close the JSON
        json_str = cleaned[start:]
        # Close any open strings and arrays
        open_brackets = json_str.count('[') - json_str.count(']')
        open_braces = json_str.count('{') - json_str.count('}')
        # Trim to last complete key-value pair
        last_comma = json_str.rfind(',')
        if last_comma > 0:
            json_str = json_str[:last_comma]
        json_str += ']' * open_brackets + '}' * open_braces
    else:
        json_str = cleaned[start:end]

    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        # Last resort: try to salvage what we can
        raise ValueError(f"Malformed JSON: {json_str[:300]}")

def extract_json_from_responsess(raw: str) -> dict:
    """Pull the first JSON object from a model response string."""
    start = raw.find("{")
    end = raw.rfind("}") + 1
    if start == -1 or end == 0:
        raise ValueError(f"No JSON found in response: {raw[:300]}")
    json_str = raw[start:end]
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        json_str = json_str.replace("```json", "").replace("```", "").strip()
        return json.loads(json_str)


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


def validate_file(filename: str, content_length: int) -> None:
    """Raise HTTPException if file is invalid."""
    ext = os.path.splitext(filename.lower())[1]
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}",
        )
    if content_length > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"File too large ({content_length / 1024 / 1024:.1f} MB). Maximum is 10 MB.",
        )


def pdf_to_images(pdf_path: str) -> List[bytes]:
    """Render each PDF page to a PNG byte buffer."""
    doc = fitz.open(pdf_path)
    pages = []
    for page in doc:
        pix = page.get_pixmap(dpi=150)  # 150 DPI balances quality vs token cost
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        pages.append(buf.getvalue())
    doc.close()
    return pages


def compress_image(image_bytes, max_pixels=1024*1024):
    img = Image.open(io.BytesIO(image_bytes))
    w, h = img.size
    if w * h > max_pixels:
        scale = (max_pixels / (w * h)) ** 0.5
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


# ── Single-call vision + classification ──────────────────────────────────────

async def classify_page(b64_image: str, categories: List[str]) -> dict:
    """
    ONE call to the vision model: extract text AND classify in a single pass.
    This is the key optimisation — the original code made two sequential calls.
    """
    categories_str = ", ".join(categories)

    prompt = f"""You are a document classification assistant. Analyse the image carefully.

1. Extract ALL readable text from the document image.
2. Based on the text and visual layout, classify the document into one of these categories: {categories_str}
3. If the image contains minimal text (fewer than 20 words), classify it as "Image".

Return ONLY a valid JSON object with no additional text or markdown:
{{
  "Category": "<one of the listed categories or Image>",
  "Confidence": <0.0 to 1.0>,
  "Reasoning": "<brief explanation of why this category was chosen>",
  "Sentiment": "<brief sentiment or context>",
  "ExtractedText": "<first 500 characters of extracted text>",
  "KeyInformation": [
    {{"key": "<label>", "value": "<extracted value>"}},
    {{"key": "<label>", "value": "<extracted value>"}}
  ]
}}"""

    try:
        response = await http_client.post(
            OLLAMA_GENERATE,
            json={
                "model": MODEL_NAME,
                "prompt": prompt,
                "images": [b64_image],
                "stream": False,
                "options": {
                    "temperature": 0.01,
                    "top_p": 0.1,
                    "top_k": 50,
                    "num_predict": 2048,
		    "num_ctx": 4096,
                },
            },
        )
        response.raise_for_status()
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Model timed out — try a smaller file.")
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=502, detail=f"Ollama error: {e.response.status_code}")

    raw = response.json().get("response", "{}")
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
            "ExtractedText": "",
            "KeyInformation": [],
        }


# ── Endpoint ─────────────────────────────────────────────────────────────────

@app.post("/classify-document/")
async def classify_document_endpoint(
    file: UploadFile = File(...),
    categories: Optional[List[str]] = None,
):
    if categories is None:
        categories = CATEGORIES

    content = await file.read()
    validate_file(file.filename, len(content))

    # Write to a proper temp file (auto-cleaned)
    suffix = os.path.splitext(file.filename)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        temp_path = tmp.name

    try:
        # Convert to page images
        if file.filename.lower().endswith(".pdf"):
            print(f"[Upload] PDF detected: {file.filename}")
            page_images = pdf_to_images(temp_path)
        else:
            print(f"[Upload] Image detected: {file.filename}")
            try:
                img = Image.open(temp_path)
                img.verify()
            except Exception:
                raise HTTPException(status_code=400, detail="Invalid or unsupported image file.")
            page_images = [content]

        print(f"[Upload] Pages to process: {len(page_images)}")

        classification_results = []

        for page_num, img_bytes in enumerate(page_images, start=1):
            print(f"\n[Page {page_num}] ── Processing ──────────────────")

            b64 = encode_image_to_base64(img_bytes)

            # SINGLE call: vision + classification combined
            classification = await classify_page(b64, categories)

            classification["KeyInformation"] = normalise_key_info(
                classification.get("KeyInformation", [])
            )

            classification_results.append({
                "PageNumber": page_num,
                "Category": classification.get("Category", "Unknown"),
                "Confidence": classification.get("Confidence", 0.0),
                "Reasoning": classification.get("Reasoning", ""),
                "Sentiment": classification.get("Sentiment", "N/A"),
                "ExtractedText": classification.get("ExtractedText", ""),
                "KeyInformation": classification["KeyInformation"],
                "Relevant": (
                    "No"
                    if classification.get("Category") in ("Image", "Unknown")
                    else "Yes"
                ),
            })

            print(
                f"[Page {page_num}] Category: {classification.get('Category')} | "
                f"Confidence: {classification.get('Confidence')}"
            )

        return {
            "fileName": file.filename,
            "classifyresults": classification_results,
        }

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


# ── Health check ─────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    """Quick check that Ollama is reachable and the model is loaded."""
    try:
        r = await http_client.post(
            OLLAMA_GENERATE,
            json={"model": MODEL_NAME, "prompt": "hi", "stream": False,
                   "options": {"num_predict": 1}},
        )
        r.raise_for_status()
        return {"status": "ok", "model": MODEL_NAME}
    except Exception as e:
        return {"status": "error", "detail": str(e)}


# ── Entrypoint ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
