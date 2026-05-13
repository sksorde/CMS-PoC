"""
CMS Document Classifier API
----------------------------
Runs on g5.4xlarge (1x A10G 24 GB VRAM, 8 vCPU, 32 GB RAM).

Model: Qwen2.5-VL 7B (~15 GB VRAM at FP16, ~5 GB at Q4)
       Install: ollama pull qwen2.5vl:7b
       Requires: Ollama >= 0.7.0
       If issues occur, try: ollama pull qwen2.5vl:7b-fp16
"""

import base64
import gc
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

app = FastAPI(title="CMS Document Classifier", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Configuration ────────────────────────────────────────────────────────────

MODEL_NAME = os.getenv("OLLAMA_MODEL", "qwen2.5vl:7b")
OLLAMA_BASE = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_GENERATE = f"{OLLAMA_BASE}/api/generate"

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

# Qwen2.5-VL supports dynamic resolution natively — it handles varied
# aspect ratios well, so we can allow higher resolution inputs than MiniCPM-V.
# 1.8 MP matches the model's optimal input range.
MAX_IMAGE_PIXELS = int(os.getenv("MAX_IMAGE_PIXELS", 1_800_000))

# Configure connection pool
http_client = httpx.AsyncClient(
    timeout=httpx.Timeout(LLM_TIMEOUT, connect=10.0),
    limits=httpx.Limits(
        max_connections=10,
        max_keepalive_connections=2,
        keepalive_expiry=30,
    ),
)


# ── Utilities ────────────────────────────────────────────────────────────────

def encode_image_to_base64(image_bytes: bytes) -> str:
    return base64.b64encode(image_bytes).decode("utf-8")


def compress_image(image_bytes: bytes, max_pixels: int = None) -> bytes:
    """
    Resize images larger than max_pixels to reduce VRAM usage.
    Qwen2.5-VL handles up to ~1.8 MP well with dynamic resolution.
    """
    if max_pixels is None:
        max_pixels = MAX_IMAGE_PIXELS

    img = Image.open(io.BytesIO(image_bytes))

    if img.mode in ("RGBA", "P", "LA"):
        img = img.convert("RGB")

    w, h = img.size
    original_pixels = w * h

    if original_pixels > max_pixels:
        scale = (max_pixels / original_pixels) ** 0.5
        new_w, new_h = int(w * scale), int(h * scale)
        img = img.resize((new_w, new_h), Image.LANCZOS)
        print(f"[Compress] {w}x{h} ({original_pixels / 1e6:.1f} MP) -> {new_w}x{new_h}")

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    result = buf.getvalue()
    print(f"[Compress] {len(image_bytes) / 1024:.0f} KB -> {len(result) / 1024:.0f} KB")

    img.close()
    buf.close()

    return result


def extract_json_from_response(raw: str) -> dict:
    """Pull first JSON object from model response, handling fences and truncation."""
    cleaned = raw.replace("```json", "").replace("```", "").strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}") + 1

    if start == -1:
        raise ValueError(f"No JSON found in response: {raw[:300]}")

    if end == 0 or end <= start:
        json_str = cleaned[start:]
        open_brackets = json_str.count("[") - json_str.count("]")
        open_braces = json_str.count("{") - json_str.count("}")
        last_comma = json_str.rfind(",")
        if last_comma > 0:
            json_str = json_str[:last_comma]
        json_str += "]" * open_brackets + "}" * open_braces
    else:
        json_str = cleaned[start:end]

    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        raise ValueError(f"Malformed JSON: {json_str[:300]}")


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
    """Render each PDF page to a compressed PNG byte buffer."""
    doc = fitz.open(pdf_path)
    pages = []
    for page_num, page in enumerate(doc):
        pix = page.get_pixmap(dpi=150)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        raw_bytes = buf.getvalue()

        img.close()
        buf.close()

        compressed = compress_image(raw_bytes)
        pages.append(compressed)

        del raw_bytes
        print(f"[PDF] Page {page_num + 1} rendered and compressed")

    doc.close()
    return pages


# ── Single-call vision + classification ──────────────────────────────────────

async def classify_page(b64_image: str, categories: List[str]) -> dict:
    """
    ONE call to the vision model: extract text AND classify in a single pass.
    Qwen2.5-VL 7B excels at structured JSON output and OCR — the prompt
    leverages this by requesting a strict schema.
    """
    categories_str = "\n".join(f"- {c}" for c in categories)

    # Qwen2.5-VL responds well to explicit schema-driven prompts with
    # clear separation between instructions and output format.
    prompt = f"""Analyse this document image. Perform OCR to extract all readable text, then classify the document.

Allowed categories:
{categories_str}
- Image (use if fewer than 20 words of text are present)

Rules:
- Choose exactly ONE category from the list above.
- Extract key fields relevant to the document type (e.g. names, dates, amounts, reference numbers).
- Confidence should reflect how clearly the document matches the chosen category.

Respond with ONLY this JSON object, no other text:
{{
  "Category": "<category>",
  "Confidence": <0.0-1.0>,
  "Reasoning": "<one sentence>",
  "Sentiment": "<neutral/positive/negative/urgent>",
  "ExtractedText": "<first 500 chars of OCR text>",
  "KeyInformation": [
    {{"key": "<field name>", "value": "<extracted value>"}}
  ]
}}"""

    last_error = None
    for attempt in range(2):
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
                    },
                },
            )
            response.raise_for_status()
            break
        except (httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectError) as e:
            last_error = e
            if attempt == 0:
                print(f"[Classify] Connection lost (attempt {attempt + 1}): {e}. Retrying...")
                import asyncio
                await asyncio.sleep(3)
                continue
            print(f"[Classify] Connection lost after retry: {e}")
            raise HTTPException(
                status_code=502,
                detail=f"Model connection lost after retry: {str(e)}"
            )
        except httpx.TimeoutException:
            raise HTTPException(status_code=504, detail="Model timed out - try a smaller file.")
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

    suffix = os.path.splitext(file.filename)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        temp_path = tmp.name

    try:
        if file.filename.lower().endswith(".pdf"):
            print(f"[Upload] PDF detected: {file.filename}")
            page_images = pdf_to_images(temp_path)
        else:
            print(f"[Upload] Image detected: {file.filename}")
            try:
                img = Image.open(temp_path)
                img.verify()
                img.close()
            except Exception:
                raise HTTPException(status_code=400, detail="Invalid or unsupported image file.")
            page_images = [compress_image(content)]

        del content
        gc.collect()

        print(f"[Upload] Pages to process: {len(page_images)}")

        classification_results = []

        for page_num, img_bytes in enumerate(page_images, start=1):
            print(f"\n[Page {page_num}] -- Processing --")

            b64 = encode_image_to_base64(img_bytes)

            classification = await classify_page(b64, categories)

            del b64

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

        gc.collect()
        print("[Cleanup] Temp file removed, memory freed")


# ── Health check ─────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    try:
        r = await http_client.post(
            OLLAMA_GENERATE,
            json={
                "model": MODEL_NAME,
                "prompt": "hi",
                "stream": False,
                "options": {"num_predict": 1},
            },
        )
        r.raise_for_status()
        return {"status": "ok", "model": MODEL_NAME}
    except Exception as e:
        return {"status": "error", "detail": str(e)}


# ── Entrypoint ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
