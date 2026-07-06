import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pdf2image import convert_from_path
import uuid
from typing import List, Optional
import requests
from ultralytics import YOLO
import easyocr
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

yolo_model = None
ocr_reader = None
MODEL_PATH = "best.pt"
MODEL_URL = "https://github.com/sanatladkat/floor-plan-object-detection/raw/main/best.pt"

def load_yolo():
    global yolo_model
    if yolo_model is None:
        if not os.path.exists(MODEL_PATH):
            print(f"Downloading YOLO model from {MODEL_URL}...")
            response = requests.get(MODEL_URL, stream=True)
            response.raise_for_status()
            with open(MODEL_PATH, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            print("Download complete.")
        yolo_model = YOLO(MODEL_PATH)
    return yolo_model

def load_ocr():
    global ocr_reader
    if ocr_reader is None:
        ocr_reader = easyocr.Reader(['en'])
    return ocr_reader

class ImageRequest(BaseModel):
    image_path: str

class BBox(BaseModel):
    x: int
    y: int
    width: int
    height: int

class Detection(BaseModel):
    label: str
    confidence: float
    bbox: BBox

class DetectResponse(BaseModel):
    detections: List[Detection]

class TextRegion(BaseModel):
    text: str
    confidence: float
    bbox: BBox

class OcrResponse(BaseModel):
    text_regions: List[TextRegion]

# Configurable paths - using env vars so they can be adapted per environment
UPLOAD_BASE_DIR = os.getenv("UPLOAD_BASE_DIR", "../uploads")
OUTPUT_BASE_DIR = os.getenv("OUTPUT_BASE_DIR", "../uploads/pngs")

# Ensure output directory exists
os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)

class RasterizeRequest(BaseModel):
    pdf_path: str
    dpi: int = 300

class PageResponse(BaseModel):
    page_number: int
    image_path: str
    width: int
    height: int

class RasterizeResponse(BaseModel):
    pages: List[PageResponse]

@app.post("/rasterize", response_model=RasterizeResponse)
async def rasterize(request: RasterizeRequest):
    absolute_pdf_path = os.path.abspath(os.path.join(UPLOAD_BASE_DIR, request.pdf_path))
    
    if not os.path.exists(absolute_pdf_path):
        raise HTTPException(status_code=404, detail="PDF file not found")
        
    try:
        # Convert PDF to a list of images using pdf2image
        # Note: requires poppler to be installed on the system (e.g. apt install poppler-utils)
        images = convert_from_path(absolute_pdf_path, dpi=request.dpi)
        
        pages_info = []
        for i, image in enumerate(images):
            page_number = i + 1
            filename = f"{uuid.uuid4()}_page_{page_number}.png"
            absolute_image_path = os.path.join(OUTPUT_BASE_DIR, filename)
            
            # Save the PNG file to disk
            image.save(absolute_image_path, "PNG")
            width, height = image.size
            
            pages_info.append(PageResponse(
                page_number=page_number,
                image_path=filename, # Return relative path only
                width=width,
                height=height
            ))
            
        return RasterizeResponse(pages=pages_info)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/detect", response_model=DetectResponse)
async def detect_objects(request: ImageRequest):
    absolute_image_path = os.path.abspath(os.path.join(OUTPUT_BASE_DIR, request.image_path))
    if not os.path.exists(absolute_image_path):
        raise HTTPException(status_code=404, detail="Image file not found")
        
    model = load_yolo()
    results = model(absolute_image_path, conf=0.25)
    
    detections = []
    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            
            width = int(x2 - x1)
            height = int(y2 - y1)
            
            detections.append(Detection(
                label=label,
                confidence=conf,
                bbox=BBox(x=int(x1), y=int(y1), width=width, height=height)
            ))
            
    return DetectResponse(detections=detections)

@app.post("/ocr", response_model=OcrResponse)
async def extract_text(request: ImageRequest):
    absolute_image_path = os.path.abspath(os.path.join(OUTPUT_BASE_DIR, request.image_path))
    if not os.path.exists(absolute_image_path):
        raise HTTPException(status_code=404, detail="Image file not found")
        
    reader = load_ocr()
    results = reader.readtext(absolute_image_path)
    
    text_regions = []
    for (bbox_pts, text, conf) in results:
        xs = [pt[0] for pt in bbox_pts]
        ys = [pt[1] for pt in bbox_pts]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        
        width = int(x_max - x_min)
        height = int(y_max - y_min)
        
        text_regions.append(TextRegion(
            text=text,
            confidence=float(conf),
            bbox=BBox(x=int(x_min), y=int(y_min), width=width, height=height)
        ))
        
    return OcrResponse(text_regions=text_regions)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
