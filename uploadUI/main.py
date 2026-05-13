from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import httpx
import os

app = FastAPI()

# CORS middleware setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Configuration
API_URL = "http://localhost:8001/classify-document/"
CATEGORIES = [
    "Passport",
    "Driving License",
    "Bank Statement",
    "Birth certificate",
    "Letter",
    "Forms",
    "Official Letter",
    "Bills or Receipts",
    "Insurance Document",
    "Receipts",
    "Earning Statement",
    "Meeting Minutes",
    "Official Letter",
    "Demand Notice",
    "Chat/Message Conversation",
    "Mobile Phone Screenshot",
    "Court Order",
]

# Reusable async HTTP client — connection pooling, non-blocking
http_client = httpx.AsyncClient(timeout=httpx.Timeout(720.0, connect=10.0))

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index-sriram.html", {"request": request})


@app.post("/upload/")
async def upload_file(file: UploadFile = File(...)):
    try:
        print("BEFORE:::")
        print(f"Received file: {file.filename}, content_type: {file.content_type}")

        file_content = await file.read()
        files = {"file": (file.filename, file_content, file.content_type)}
        params = {"categories": ",".join(CATEGORIES)}

        print(f"Sending request to: {API_URL}")
        print(f"With params: {params}")

        # ✅ Non-blocking — event loop stays free to serve other requests
        response = await http_client.post(
            API_URL,
            files=files,
            params=params,
        )

        print(f"Response status: {response.status_code}")
        print(f"Response text: {response.text}")

        if response.status_code != 200:
            raise HTTPException(
                status_code=response.status_code, detail=response.text
            )

        return response.json()

    except httpx.TimeoutException:
        print("Request timed out")
        raise HTTPException(
            status_code=504, detail="Classification timed out — try a smaller file."
        )
    except httpx.HTTPError as e:
        print(f"Request error: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"API request failed: {str(e)}"
        )
    except HTTPException:
        raise
    except Exception as e:
        print(f"Unexpected error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main-sriram:app", host="0.0.0.0", port=3001, reload=True)
