#old working code

# from fastapi import FastAPI, UploadFile, File, HTTPException, Form
# from pathlib import Path
# import shutil
# import uuid
# import json
# import glmocr
# from fastapi.middleware.cors import CORSMiddleware
# #loading the propmt method directy
# from glmocr.config import load_config
# from glmocr.dataloader import PageLoader
# from glmocr.ocr_client import OCRClient
# from glmocr.pipeline._common import extract_ocr_content   

# app = FastAPI(title="GLM-OCR API")

# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=[ "*"],  # "http://localhost:5173",# "http://127.0.0.1:5173",
#     allow_credentials=False,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# UPLOAD_DIR = Path("uploads")
# UPLOAD_DIR.mkdir(exist_ok=True)

# CONFIG_PATH = "glmocr/custom_config.yaml"
# DEFAULT_PROMPT = "Text Recognition:"
# # Load GLM-OCR parser once when FastAPI starts
# # parser = glmocr.GlmOcr(config_path=CONFIG_PATH)--> direct metod without the prompt
# #loading to send the text
# config = load_config(CONFIG_PATH)
# page_loader = PageLoader(config.pipeline.page_loader)
# ocr_client = OCRClient(config.pipeline.ocr_api)

# @app.get("/")
# def health_check():
#     return {"status": "GLM-OCR API is running"}


# @app.post("/ocr/json")
# async def extract_json(file: UploadFile = File(...),prompt: str = Form(""),):
#     """
#     Receives an image file, runs GLM-OCR SDK parser,
#     and returns JSON output.
#     """

#     if not file.content_type or not file.content_type.startswith("image/"):
#         raise HTTPException(
#             status_code=400,
#             detail="Please upload a valid image file."
#         )

#     file_extension = Path(file.filename or "image.png").suffix or ".png"
#     temp_filename = f"{uuid.uuid4()}{file_extension}"
#     temp_file_path = UPLOAD_DIR / temp_filename

#     try:
#         # Save uploaded image to local temporary path
#         with temp_file_path.open("wb") as buffer:
#             shutil.copyfileobj(file.file, buffer)
#         prompt_text = prompt.strip() if prompt.strip() else DEFAULT_PROMPT
#         request_data = {
#             "messages": [
#                 {
#                     "role": "user",
#                     "content": [
#                         {
#                             "type": "image_url",
#                             "image_url": {"url": str(temp_file_path)},
#                         },
#                         {
#                             "type": "text",
#                             "text": prompt_text,
#                         },
#                     ],
#                 }
#             ]
#         }
#         request_data = page_loader.build_request(request_data)
#         response, status_code = ocr_client.process(request_data)

#         # Run GLM-OCR
#         # result = parser.parse(str(temp_file_path))

#         # Your current working logic
#         if status_code != 200:
#             raise HTTPException(
#                 status_code=502,
#                 detail=f"OCR service returned status {status_code}: {response}",
#             )

#         content = extract_ocr_content(response)

#         try:
#             json_result = json.loads(content)
#         except (json.JSONDecodeError, TypeError):
#             json_result = content

#         if not json_result:
#             return {
#                 "filename": file.filename,
#                 "json_result": None,
#                 "message": "GLM-OCR did not return json_result.",
#             }

#         return {"filename": file.filename, "json_result": json_result}

#     except HTTPException:
#         raise
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"GLM-OCR processing failed: {str(e)}")

#     finally:
#         if temp_file_path.exists():
#             temp_file_path.unlink()
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from pathlib import Path
import shutil
import uuid
import json
import glmocr
from fastapi.middleware.cors import CORSMiddleware
from glmocr.config import load_config
from glmocr.dataloader import PageLoader
from glmocr.ocr_client import OCRClient
import re

app = FastAPI(title="GLM-OCR API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

CONFIG_PATH = "glmocr/custom_config.yaml"

# Fixed pipeline (layout + OCR + formatting) — your original, working path
parser = glmocr.GlmOcr(config_path=CONFIG_PATH)

# Low-level components, reused only for custom-prompt extraction calls
config = load_config(CONFIG_PATH)
page_loader = PageLoader(config.pipeline.page_loader)
ocr_client = OCRClient(config.pipeline.ocr_api)


def _find_matching_regions(regions: list, extracted_text: str):
    """Find all text regions that contain any part of extracted_text.

    Splits extracted_text into individual items (comma/newline-separated)
    and checks each against every text-labeled region's content, since the
    source text is often split across multiple detected regions.
    """
    # Split into individual ingredient-like tokens
    items = [
        t.strip().lower()
        for t in re.split(r"[,\n]", extracted_text)
        if t.strip()
    ]
    if not items:
        return []

    matched = []
    for region in regions:
        if region.get("label") != "text":
            continue
        content = (region.get("content") or "").lower()
        content_norm = re.sub(r"[^\w\s]", " ", content)  # strip punctuation for matching
        if any(item.replace(",", "").strip() in content_norm for item in items):
            matched.append(region)

    return matched


def _merge_bboxes(regions: list):
    """Union multiple bbox_2d into one bounding box covering them all."""
    if not regions:
        return None
    boxes = [r["bbox_2d"] for r in regions if r.get("bbox_2d")]
    if not boxes:
        return None
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes)
    y2 = max(b[3] for b in boxes)
    return [x1, y1, x2, y2]


@app.get("/")
def health_check():
    return {"status": "GLM-OCR API is running"}


@app.post("/ocr/json")
async def extract_json(file: UploadFile = File(...), prompt: str = Form("")):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a valid image file.")

    file_extension = Path(file.filename or "image.png").suffix or ".png"
    temp_filename = f"{uuid.uuid4()}{file_extension}"
    temp_file_path = UPLOAD_DIR / temp_filename

    try:
        with temp_file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        result = parser.parse(str(temp_file_path))
        regions = result.json_result[0] if result.json_result else []

        prompt_text = prompt.strip()

        if not prompt_text:
            return {"filename": file.filename, "json_result": regions}

        # Custom prompt path
        request_data = page_loader.build_request(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": str(temp_file_path)}},
                            {"type": "text", "text": prompt_text},
                        ],
                    }
                ]
            }
        )
        response, status_code = ocr_client.process(request_data)

        if status_code != 200:
            raise HTTPException(
                status_code=502,
                detail=f"OCR service returned status {status_code}: {response}",
            )

        extracted_content = response["choices"][0]["message"]["content"]

        try:
            extracted_parsed = json.loads(extracted_content)
            extracted_value = next(
                (v for v in extracted_parsed.values() if isinstance(v, str) and v.strip()),
                extracted_content,
            ) if isinstance(extracted_parsed, dict) else extracted_content
        except (json.JSONDecodeError, TypeError):
            extracted_parsed = extracted_content
            extracted_value = extracted_content

        matched_regions = _find_matching_regions(regions, extracted_value)
        merged_bbox = _merge_bboxes(matched_regions)

        # content must be a string to match every other region's shape
        # (frontend does item.content.filter(Boolean).join("\n\n"))
        content_str = (
            extracted_parsed
            if isinstance(extracted_parsed, str)
            else json.dumps(extracted_parsed, ensure_ascii=False)
        )

        custom_region = {
            "index": 0,
            "label": "text",
            "bbox_2d": merged_bbox,          # None if nothing matched — see note below
            "content": content_str,
            "native_label": "custom_extraction",
        }

        return {"filename": file.filename, "json_result": [custom_region]}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"GLM-OCR processing failed: {str(e)}")

    finally:
        if temp_file_path.exists():
            temp_file_path.unlink()
