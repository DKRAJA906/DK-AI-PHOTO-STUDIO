
import io
import os
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="DK AI PHOTO STUDIO API",
    version="1.0.0"
)

# Static website
app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR)),
    name="static"
)

# AI model session: loaded only when first needed
ai_session = None


@app.get("/")
async def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health():
    return {
        "status": "online",
        "project": "DK AI PHOTO STUDIO",
        "ai_model": "u2netp",
        "message": "DK API is running"
    }


def get_ai_session():
    global ai_session

    if ai_session is None:
        from rembg import new_session

        ai_session = new_session(
            model_name="u2netp",
            providers=["CPUExecutionProvider"]
        )

    return ai_session


def process_image(image_bytes: bytes) -> bytes:
    from rembg import remove

    session = get_ai_session()

    result = remove(
        image_bytes,
        session=session,
        alpha_matting=False,
        post_process_mask=True
    )

    # Ensure valid PNG output
    with Image.open(io.BytesIO(result)) as image:
        output = io.BytesIO()
        image.convert("RGBA").save(output, format="PNG")
        return output.getvalue()


@app.post("/api/remove-background")
async def remove_background(file: UploadFile = File(...)):

    allowed_types = {
        "image/jpeg",
        "image/png",
        "image/webp"
    }

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="केवल JPG, PNG या WEBP फोटो अपलोड करें।"
        )

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="फोटो खाली है।"
        )

    if len(image_bytes) > 20 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="फोटो 20 MB से छोटी होनी चाहिए।"
        )

    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            image.verify()

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="मान्य फोटो फाइल अपलोड करें।"
        )

    try:
        png_bytes = await run_in_threadpool(
            process_image,
            image_bytes
        )

        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={
                "Content-Disposition":
                'inline; filename="dk-background-removed.png"'
            }
        )

    except Exception as error:
        print("AI processing error:", repr(error))

        raise HTTPException(
            status_code=500,
            detail="AI प्रोसेसिंग पूरी नहीं हुई। सर्वर लॉग जाँचें।"
        )
