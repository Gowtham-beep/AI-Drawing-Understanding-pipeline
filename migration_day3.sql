CREATE TABLE rooms (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  page_id UUID REFERENCES pages(id),
  room_label TEXT NOT NULL,
  raw_ocr_text TEXT NOT NULL,
  confidence FLOAT NOT NULL,
  bbox_x INT NOT NULL,
  bbox_y INT NOT NULL,
  bbox_width INT NOT NULL,
  bbox_height INT NOT NULL,
  matched_wall_ids UUID[],
  needs_review BOOLEAN DEFAULT FALSE,
  created_at TIMESTAMPTZ DEFAULT NOW()
);
