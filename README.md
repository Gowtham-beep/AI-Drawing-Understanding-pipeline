# Floor Plan Detector

A weekend experiment in trying to make sense of architectural floor plan PDFs using computer vision and OCR. 

The goal of this side project was to see if I could automatically extract structured data from raw CAD sheets. You upload a floor plan PDF, and the pipeline extracts doors, windows, and walls via YOLOv8, reads the room labels using OCR, correlates those labels to physical rooms, and then serves it all up on a clean, pan/zoom web viewer. 

## Tech Stack
- **Node.js / Fastify**: The main API and web server serving the frontend viewer.
- **BullMQ & Redis**: For background job processing (handling heavy PDF pipelines asynchronously).
- **PostgreSQL**: Stores pages, jobs, and all extracted spatial bounding boxes (walls, doors, text).
- **Python FastAPI**: A microservice dedicated to the heavy computer vision lifting.
- **YOLOv8**: For object detection (identifying structural elements like doors, windows, and walls).
- **EasyOCR**: For extracting text labels from the drawing.
- **OpenCV**: For traditional CV tasks, mostly the experimental Hough Transform for wall vectorization.

## Architecture Overview
The pipeline runs in a few asynchronous stages:
1. **Rasterization**: The Node API takes a PDF upload and uses ImageMagick/Ghostscript to convert pages into high-res PNGs.
2. **Object Detection**: The image is passed to the Python microservice where YOLOv8 identifies structural bounds (Doors, Windows, Columns, Walls).
3. **OCR & Text Extraction**: EasyOCR scans the floor plan for text (specifically looking for room labels like "Kitchen", "Bedroom", etc.) and dimension annotations.
4. **Spatial Correlation**: Back in Node.js, we filter out noise (like title blocks and legend keys), group multi-line text, and map valid room labels to physical areas using a bounding-box exclusion envelope.
5. **Wall Vectorization (Experimental)**: Using OpenCV Canny edge detection + Hough Line Transform, we attempt to turn rasterized wall boundaries back into crisp SVG vector lines.

## Key Learnings & Challenges
- **YOLO doesn't know what a "Room" is**: Training an object detection model to find a "room" is incredibly difficult because a room is mostly defined by empty space and boundaries. 
- **OCR Correlation beat pure CV**: Instead of trying to detect rooms via pixels, it was way more effective to let YOLO find the walls and doors, use OCR to find the word "Kitchen", and then define the room based on the text's proximity to structural boundaries.
- **Real CAD sheets are messy**: Test PDFs are clean; real-world sheets have massive title blocks, revision tables, legends, and dimension strings everywhere. I had to build a dynamic "drawing envelope" (calculated from confident structural elements) to ignore OCR text outside the actual floor plan area.
- **Wall Vectorization is hard**: Generating clean lines from faint architectural hatches using the Hough Transform required a lot of trial-and-error with thresholds, noise filtering, and collinear merging. It is still an in-progress experiment.

## Setup & Run Instructions

**1. Infrastructure (Database & Redis)**
Start Postgres and Redis using the provided `docker-compose` setup (or have them running locally).

**2. Node API & Worker**
```bash
cd node-api
npm install

# In one terminal, start the web server (port 5000 by default)
npm start

# In another terminal, start the background worker
npm run worker
```

**3. Python CV Microservice**
```bash
cd python-api
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Start the FastAPI server (port 8000 by default)
python main.py
```

## Current Status
- **Reliable**: PDF rasterization, YOLO structural detection, OCR extraction, and the pan/zoom UI. The text-to-room spatial correlation works surprisingly well for most standard residential plans.
- **Experimental**: The OpenCV wall vectorization (Hough Transform). It currently picks up noise like dimension ticks or hatching, so it's actively being tuned with strict confidence thresholds and spatial bounding.
