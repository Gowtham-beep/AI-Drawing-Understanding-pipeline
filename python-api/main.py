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

import cv2
import numpy as np
import base64
import math

CANNY_LOW = 40
CANNY_HIGH = 120
HOUGH_MIN_LENGTH = 100
HOUGH_MAX_GAP = 15
HOUGH_THRESHOLD = 40
WALL_BOX_MARGIN = 20

class VectorizeRequest(BaseModel):
    image_path: str
    wall_boxes: List[BBox]
    drawing_envelope: Optional[dict] = None

class WallLine(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int
    length: float
    support_score: float

class VectorizeResponse(BaseModel):
    wall_lines: List[WallLine]
    debug_binary: Optional[str] = None
    debug_edges: Optional[str] = None

def angle(x1, y1, x2, y2):
    return math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180

def dist(x1, y1, x2, y2):
    return math.hypot(x2 - x1, y2 - y1)

def merge_collinear_segments(lines, max_angle_diff=5.0, max_dist=25.0):
    if not lines:
        return []
    
    merged = []
    used = [False] * len(lines)
    
    for i, l1 in enumerate(lines):
        if used[i]: continue
        group = [l1]
        used[i] = True
        
        while True:
            added = False
            for j, l2 in enumerate(lines):
                if used[j]: continue
                can_merge = False
                for g in group:
                    a1 = angle(*g)
                    a2 = angle(*l2)
                    da = abs(a1 - a2)
                    da = min(da, 180 - da)
                    if da > max_angle_diff:
                        continue
                    
                    dists = [
                        dist(g[0], g[1], l2[0], l2[1]),
                        dist(g[0], g[1], l2[2], l2[3]),
                        dist(g[2], g[3], l2[0], l2[1]),
                        dist(g[2], g[3], l2[2], l2[3])
                    ]
                    if min(dists) < max_dist:
                        can_merge = True
                        break
                
                if can_merge:
                    group.append(l2)
                    used[j] = True
                    added = True
            
            if not added:
                break
                
        pts = []
        for g in group:
            pts.extend([(g[0], g[1]), (g[2], g[3])])
        
        max_d = -1
        best_pair = (pts[0], pts[1])
        for p1 in pts:
            for p2 in pts:
                d = dist(p1[0], p1[1], p2[0], p2[1])
                if d > max_d:
                    max_d = d
                    best_pair = (p1, p2)
                    
        merged.append([best_pair[0][0], best_pair[0][1], best_pair[1][0], best_pair[1][1]])
        
    return merged

def calc_support_score(x1, y1, x2, y2, edges):
    l = dist(x1, y1, x2, y2)
    steps = int(l)
    if steps == 0: return 0.0
    samples = 0
    hits = 0
    for i in range(steps + 1):
        t = i / steps
        x = int(x1 + t * (x2 - x1))
        y = int(y1 + t * (y2 - y1))
        if 0 <= y < edges.shape[0] and 0 <= x < edges.shape[1]:
            samples += 1
            if edges[y, x] > 0:
                hits += 1
    return hits / samples if samples > 0 else 0.0

@app.post("/vectorize-walls", response_model=VectorizeResponse)
async def vectorize_walls(request: VectorizeRequest, debug: bool = False):
    absolute_image_path = os.path.abspath(os.path.join(OUTPUT_BASE_DIR, request.image_path))
    if not os.path.exists(absolute_image_path):
        raise HTTPException(status_code=404, detail="Image file not found")
        
    img = cv2.imread(absolute_image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise HTTPException(status_code=500, detail="Failed to read image")
        
    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(binary, kernel, iterations=1)
    edges = cv2.Canny(dilated, CANNY_LOW, CANNY_HIGH)
    
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, HOUGH_THRESHOLD, minLineLength=HOUGH_MIN_LENGTH, maxLineGap=HOUGH_MAX_GAP)
    
    raw_lines = []
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line.flatten()
            raw_lines.append([int(x1), int(y1), int(x2), int(y2)])
            
    filtered_lines = []
    if not request.wall_boxes:
        print("No wall_boxes provided - using unfiltered long-line fallback")
        for l in raw_lines:
            if dist(l[0], l[1], l[2], l[3]) >= 100:
                filtered_lines.append(l)
    else:
        for l in raw_lines:
            mx = (l[0] + l[2]) / 2.0
            my = (l[1] + l[3]) / 2.0
            keep = False
            for box in request.wall_boxes:
                if (box.x - WALL_BOX_MARGIN <= mx <= box.x + box.width + WALL_BOX_MARGIN) and \
                   (box.y - WALL_BOX_MARGIN <= my <= box.y + box.height + WALL_BOX_MARGIN):
                    keep = True
                    break
            if keep:
                filtered_lines.append(l)
            
    envelope_filtered = []
    if request.drawing_envelope:
        env = request.drawing_envelope
        for l in filtered_lines:
            mx = (l[0] + l[2]) / 2.0
            my = (l[1] + l[3]) / 2.0
            if env.get('min_x', 0) <= mx <= env.get('max_x', 0) and \
               env.get('min_y', 0) <= my <= env.get('max_y', 0):
                envelope_filtered.append(l)
    else:
        envelope_filtered = filtered_lines
            
    merged_lines = merge_collinear_segments(envelope_filtered)
    
    print(f"Hough lines: {len(raw_lines)} -> Filtered (wall_box): {len(filtered_lines)} -> Filtered (envelope): {len(envelope_filtered)} -> Merged: {len(merged_lines)}")
    
    wall_lines = []
    for l in merged_lines:
        score = calc_support_score(l[0], l[1], l[2], l[3], edges)
        wall_lines.append(WallLine(
            x1=l[0], y1=l[1], x2=l[2], y2=l[3],
            length=dist(l[0], l[1], l[2], l[3]),
            support_score=score
        ))
        
    resp = VectorizeResponse(wall_lines=wall_lines)
    if debug:
        _, buffer = cv2.imencode('.png', binary)
        resp.debug_binary = base64.b64encode(buffer).decode('utf-8')
        _, buffer2 = cv2.imencode('.png', edges)
        resp.debug_edges = base64.b64encode(buffer2).decode('utf-8')
        
    return resp

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
