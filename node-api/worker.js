require('dotenv').config();
const { Worker } = require('bullmq');
const axios = require('axios');
const db = require('./db');
const { correlateRooms, computeDrawingEnvelope } = require('./correlateRooms');

const PYTHON_API_URL = process.env.PYTHON_API_URL || 'http://localhost:8000/rasterize';
const PYTHON_DETECT_URL = process.env.PYTHON_DETECT_URL || 'http://localhost:8000/detect';
const PYTHON_OCR_URL = process.env.PYTHON_OCR_URL || 'http://localhost:8000/ocr';
const PYTHON_VECTORIZE_URL = process.env.PYTHON_VECTORIZE_URL || 'http://localhost:8000/vectorize-walls';

const worker = new Worker('pdf-processing', async job => {
  const { jobId, pdfPath } = job.data;
  
  try {
    await db.query('UPDATE jobs SET status = $1, updated_at = NOW() WHERE id = $2', ['processing', jobId]);
    
    // Call python rasterization microservice
    const response = await axios.post(PYTHON_API_URL, {
      pdf_path: pdfPath,
      dpi: 300
    });
    
    const pages = response.data.pages;
    const pageCount = pages.length;
    
    for (let i = 0; i < pageCount; i++) {
      const page = pages[i];
      const pageIdResult = await db.query(
        'INSERT INTO pages (job_id, page_number, image_path, width_px, height_px) VALUES ($1, $2, $3, $4, $5) RETURNING id',
        [jobId, page.page_number, page.image_path, page.width, page.height]
      );
      const pageId = pageIdResult.rows[0].id;

      // Call YOLO detect
      try {
        const detectRes = await axios.post(PYTHON_DETECT_URL, { image_path: page.image_path });
        for (const det of detectRes.data.detections) {
          const needsReview = det.confidence < 0.5;
          await db.query(
            'INSERT INTO detections (page_id, type, label, confidence, bbox_x, bbox_y, bbox_width, bbox_height, needs_review) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)',
            [pageId, 'structural', det.label, det.confidence, det.bbox.x, det.bbox.y, det.bbox.width, det.bbox.height, needsReview]
          );
        }
      } catch (e) {
        console.error(`Detection failed for page ${page.page_number}:`, e.message);
      }
      
      // Call Vectorize Walls
      try {
        const structuralRes = await db.query(
          "SELECT type, label, confidence, bbox_x, bbox_y, bbox_width, bbox_height FROM detections WHERE page_id = $1 AND type = 'structural'",
          [pageId]
        );
        let envelope = computeDrawingEnvelope(structuralRes.rows);
        if (envelope) {
          console.log(`[worker] Page ${pageId} vectorizer envelope: x:[${envelope.min_x}, ${envelope.max_x}], y:[${envelope.min_y}, ${envelope.max_y}]`);
        }

        const wallBoxes = [];
        const wallRes = await db.query(
          "SELECT bbox_x, bbox_y, bbox_width, bbox_height FROM detections WHERE page_id = $1 AND type = 'structural' AND label ILIKE 'wall' AND confidence >= 0.25",
          [pageId]
        );
        for (const row of wallRes.rows) {
          wallBoxes.push({
            x: row.bbox_x, y: row.bbox_y, width: row.bbox_width, height: row.bbox_height
          });
        }
        
        console.log(`Sending ${wallBoxes.length} wall_boxes to vectorizer for page ${page.page_number}`);
        
        const vecRes = await axios.post(PYTHON_VECTORIZE_URL, {
          image_path: page.image_path,
          wall_boxes: wallBoxes,
          drawing_envelope: envelope
        });
        
        for (const line of vecRes.data.wall_lines) {
          const needsReview = line.support_score < 0.6;
          await db.query(
            "INSERT INTO wall_segments (page_id, x1, y1, x2, y2, length, support_score, needs_review) VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
            [pageId, line.x1, line.y1, line.x2, line.y2, line.length, line.support_score, needsReview]
          );
        }
      } catch (e) {
        console.error(`Wall vectorization failed for page ${page.page_number}:`, e.message);
      }
      
      // Call OCR
      try {
        const ocrRes = await axios.post(PYTHON_OCR_URL, { image_path: page.image_path });
        for (const textReg of ocrRes.data.text_regions) {
          const needsReview = textReg.confidence < 0.5;
          await db.query(
            'INSERT INTO detections (page_id, type, label, confidence, bbox_x, bbox_y, bbox_width, bbox_height, needs_review) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)',
            [pageId, 'text_label', textReg.text, textReg.confidence, textReg.bbox.x, textReg.bbox.y, textReg.bbox.width, textReg.bbox.height, needsReview]
          );
        }
      } catch (e) {
        console.error(`OCR failed for page ${page.page_number}:`, e.message);
      }
      
      // Call Room Correlation
      try {
        await correlateRooms(pageId);
      } catch (e) {
        console.error(`Room correlation failed for page ${page.page_number}:`, e.message);
      }
      
      const progress = Math.round(((i + 1) / pageCount) * 100);
      await db.query('UPDATE jobs SET progress = $1, updated_at = NOW() WHERE id = $2', [progress, jobId]);
    }
    
    await db.query('UPDATE jobs SET status = $1, page_count = $2, progress = 100, updated_at = NOW() WHERE id = $3', ['done', pageCount, jobId]);
    
  } catch (error) {
    console.error(`Job ${jobId} failed:`, error.message);
    const errorMessage = error.response?.data?.detail || error.message;
    await db.query('UPDATE jobs SET status = $1, error = $2, updated_at = NOW() WHERE id = $3', ['failed', errorMessage, jobId]);
    throw error; // Re-throw to mark job as failed in BullMQ
  }
}, {
  connection: {
    host: process.env.REDIS_HOST || '127.0.0.1',
    port: process.env.REDIS_PORT || 6379
  }
});

worker.on('failed', (job, err) => {
  console.log(`Job ${job.id} has failed with ${err.message}`);
});

console.log("Worker started...");
