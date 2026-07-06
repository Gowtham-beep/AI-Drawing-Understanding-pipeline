CREATE TABLE detections (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  page_id UUID REFERENCES pages(id),
  type TEXT NOT NULL,
  label TEXT NOT NULL,
  confidence FLOAT,
  bbox_x INT NOT NULL,
  bbox_y INT NOT NULL,
  bbox_width INT NOT NULL,
  bbox_height INT NOT NULL,
  needs_review BOOLEAN DEFAULT FALSE,
  created_at TIMESTAMPTZ DEFAULT NOW()
);
