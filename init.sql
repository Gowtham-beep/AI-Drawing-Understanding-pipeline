CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE jobs (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  filename TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'queued',
  page_count INT,
  progress INT DEFAULT 0,
  error TEXT,
  created_at TIMESTAMPTZ DEFAULT NOW(),
  updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE pages (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  job_id UUID REFERENCES jobs(id),
  page_number INT NOT NULL,
  image_path TEXT NOT NULL,
  width_px INT,
  height_px INT,
  created_at TIMESTAMPTZ DEFAULT NOW()
);
