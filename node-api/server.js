require('dotenv').config();
const fastify = require('fastify')({ logger: true });
const fastifyStatic = require('@fastify/static');
const fastifyMultipart = require('@fastify/multipart');
const fs = require('fs');
const path = require('path');
const { pipeline } = require('stream/promises');
const { v4: uuidv4 } = require('uuid');
const { Queue } = require('bullmq');
const db = require('./db');

const UPLOAD_BASE_DIR = process.env.UPLOAD_BASE_DIR || path.join(__dirname, '..', 'uploads');
if (!fs.existsSync(UPLOAD_BASE_DIR)) {
  fs.mkdirSync(UPLOAD_BASE_DIR, { recursive: true });
}

fastify.register(fastifyStatic, {
  root: path.join(__dirname, '..', 'uploads'),
  prefix: '/uploads/',
});

fastify.register(fastifyMultipart, {
  limits: {
    fileSize: 100 * 1024 * 1024 // 100MB
  }
});

const jobQueue = new Queue('pdf-processing', {
  connection: {
    host: process.env.REDIS_HOST || '127.0.0.1',
    port: process.env.REDIS_PORT || 6379
  }
});

fastify.post('/api/upload', async (request, reply) => {
  const data = await request.file();
  if (!data) {
    return reply.code(400).send({ error: 'No file uploaded' });
  }

  if (data.mimetype !== 'application/pdf') {
    return reply.code(400).send({ error: 'Only PDF files are allowed' });
  }

  const fileId = uuidv4();
  const filename = `${fileId}.pdf`;
  const absoluteFilePath = path.join(UPLOAD_BASE_DIR, filename);

  await pipeline(data.file, fs.createWriteStream(absoluteFilePath));

  const result = await db.query(
    'INSERT INTO jobs (filename, status) VALUES ($1, $2) RETURNING id',
    [data.filename, 'queued']
  );
  
  const jobId = result.rows[0].id;
  
  // Store only relative path
  const relativePath = filename;

  await jobQueue.add('rasterize', {
    jobId,
    pdfPath: relativePath
  });

  return { jobId, status: 'queued' };
});

fastify.get('/api/job/:id', async (request, reply) => {
  const { id } = request.params;
  try {
    const result = await db.query('SELECT id, status, progress, page_count, error FROM jobs WHERE id = $1', [id]);
    if (result.rows.length === 0) {
      return reply.code(404).send({ error: 'Job not found' });
    }
    return {
      jobId: result.rows[0].id,
      status: result.rows[0].status,
      progress: result.rows[0].progress,
      pageCount: result.rows[0].page_count,
      error: result.rows[0].error
    };
  } catch (error) {
    return reply.code(500).send({ error: 'Internal server error' });
  }
});

fastify.get('/api/job/:id/detections', async (request, reply) => {
  const { id } = request.params;
  try {
    const result = await db.query(`
      SELECT p.page_number, d.type, d.label, d.confidence, 
             d.bbox_x as x, d.bbox_y as y, d.bbox_width as width, d.bbox_height as height, d.needs_review
      FROM detections d
      JOIN pages p ON d.page_id = p.id
      WHERE p.job_id = $1
      ORDER BY p.page_number
    `, [id]);
    
    // Group by page_number
    const grouped = {};
    for (const row of result.rows) {
      if (!grouped[row.page_number]) {
        grouped[row.page_number] = [];
      }
      grouped[row.page_number].push({
        type: row.type,
        label: row.label,
        confidence: row.confidence,
        bbox: { x: row.x, y: row.y, width: row.width, height: row.height },
        needs_review: row.needs_review
      });
    }
    
    return { jobId: id, pages: grouped };
  } catch (error) {
    return reply.code(500).send({ error: 'Internal server error' });
  }
});

fastify.get('/api/job/:id/rooms', async (request, reply) => {
  const { id } = request.params;
  try {
    const result = await db.query(`
      SELECT p.page_number, r.id, r.room_label, r.raw_ocr_text, r.confidence, 
             r.bbox_x as x, r.bbox_y as y, r.bbox_width as width, r.bbox_height as height, 
             r.matched_wall_ids, r.needs_review, r.exclusion_reason
      FROM rooms r
      JOIN pages p ON r.page_id = p.id
      WHERE p.job_id = $1
      ORDER BY p.page_number
    `, [id]);
    
    // Group by page_number
    const grouped = {};
    for (const row of result.rows) {
      if (!grouped[row.page_number]) {
        grouped[row.page_number] = [];
      }
      grouped[row.page_number].push({
        id: row.id,
        room_label: row.room_label,
        raw_ocr_text: row.raw_ocr_text,
        confidence: row.confidence,
        bbox: { x: row.x, y: row.y, width: row.width, height: row.height },
        matched_wall_ids: row.matched_wall_ids,
        needs_review: row.needs_review,
        exclusion_reason: row.exclusion_reason
      });
    }
    
    return { jobId: id, pages: grouped };
  } catch (error) {
    return reply.code(500).send({ error: 'Internal server error' });
  }
});

fastify.get('/viewer', async (request, reply) => {
  const html = fs.readFileSync(path.join(__dirname, 'viewer.html'), 'utf8');
  reply.type('text/html').send(html);
});

fastify.get('/api/job/:id/page/:pageNumber/overlay-data', async (request, reply) => {
  const { id, pageNumber } = request.params;
  try {
    const pageRes = await db.query('SELECT id, image_path FROM pages WHERE job_id = $1 AND page_number = $2', [id, parseInt(pageNumber)]);
    if (pageRes.rows.length === 0) {
      return reply.code(404).send({ error: 'Page not found' });
    }
    const pageId = pageRes.rows[0].id;
    const imageFilename = pageRes.rows[0].image_path;
    const imageUrl = `/uploads/pngs/${imageFilename}`;
    
    const detRes = await db.query('SELECT type, label, confidence, bbox_x as x, bbox_y as y, bbox_width as width, bbox_height as height, needs_review FROM detections WHERE page_id = $1', [pageId]);
    const detections = detRes.rows;
    
    const roomRes = await db.query('SELECT room_label, raw_ocr_text, confidence, bbox_x as x, bbox_y as y, bbox_width as width, bbox_height as height, needs_review, exclusion_reason FROM rooms WHERE page_id = $1', [pageId]);
    const rooms = roomRes.rows;
    
    const wallRes = await db.query('SELECT x1, y1, x2, y2, length, support_score, needs_review FROM wall_segments WHERE page_id = $1', [pageId]);
    const wallSegments = wallRes.rows;
    
    return { imageUrl, detections, rooms, wallSegments };
  } catch (error) {
    return reply.code(500).send({ error: 'Internal server error' });
  }
});

const start = async () => {
  try {
    await fastify.listen({ port: process.env.PORT || 3000, host: '0.0.0.0' });
  } catch (err) {
    fastify.log.error(err);
    process.exit(1);
  }
};
start();
