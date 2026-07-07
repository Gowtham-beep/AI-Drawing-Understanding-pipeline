const { distance } = require('fastest-levenshtein');
const db = require('./db');

const ROOM_DICTIONARY = [
  "Bedroom", "Bathroom", "Kitchen", "Living Room", "Dining Room",
  "Dining", "Study", "Utility", "WC", "En-suite", "Garage", "Hallway",
  "Office", "Closet", "Master Bedroom", "Laundry", "Laundry Room",
  "Living / Dining", "Living/Dining", "Mudroom", "Pantry", "Foyer",
  "Powder Room", "Half Bath"
];


const WALL_RADIUS_PX = 300;
const X_GAP_THRESHOLD_PX = 40;
const DRAWING_ENVELOPE_MARGIN = 150;

function computeDrawingEnvelope(detections) {
  const allStructural = detections.filter(d => d.type === 'structural' && d.confidence >= 0.5 && d.label.toLowerCase() !== 'wall');
  if (allStructural.length === 0) return null;
  
  const minX = Math.min(...allStructural.map(d => d.bbox_x));
  const minY = Math.min(...allStructural.map(d => d.bbox_y));
  const maxX = Math.max(...allStructural.map(d => d.bbox_x + d.bbox_width));
  const maxY = Math.max(...allStructural.map(d => d.bbox_y + d.bbox_height));
  
  return {
    min_x: minX - DRAWING_ENVELOPE_MARGIN,
    min_y: minY - DRAWING_ENVELOPE_MARGIN,
    max_x: maxX + DRAWING_ENVELOPE_MARGIN,
    max_y: maxY + DRAWING_ENVELOPE_MARGIN
  };
}

function boxesOverlapY(b1, b2) {
  // Check if two boxes overlap vertically
  const b1_bottom = b1.bbox_y + b1.bbox_height;
  const b2_bottom = b2.bbox_y + b2.bbox_height;
  
  // Overlap condition: max(top1, top2) < min(bottom1, bottom2)
  const top_max = Math.max(b1.bbox_y, b2.bbox_y);
  const bottom_min = Math.min(b1_bottom, b2_bottom);
  return top_max < bottom_min;
}

function calculateDistanceX(b1, b2) {
  // Return minimum horizontal gap between two boxes
  const b1_right = b1.bbox_x + b1.bbox_width;
  const b2_right = b2.bbox_x + b2.bbox_width;
  
  if (b1_right < b2.bbox_x) return b2.bbox_x - b1_right;
  if (b2_right < b1.bbox_x) return b1.bbox_x - b2_right;
  return 0; // overlapping horizontally
}

function computeCenter(box) {
  return {
    x: box.bbox_x + box.bbox_width / 2,
    y: box.bbox_y + box.bbox_height / 2
  };
}

async function correlateRooms(pageId) {
  // 1. Fetch detections for this page
  const res = await db.query(
    'SELECT id, type, label, confidence, bbox_x, bbox_y, bbox_width, bbox_height FROM detections WHERE page_id = $1',
    [pageId]
  );
  const detections = res.rows;
  
  const textDetections = detections.filter(d => d.type === 'text_label');
  const wallDetections = detections.filter(d => d.type === 'structural' && d.label.toLowerCase() === 'wall');
  let envelope = computeDrawingEnvelope(detections);
  if (envelope) {
    console.log(`[correlateRooms] Page ${pageId} envelope: x:[${envelope.min_x}, ${envelope.max_x}], y:[${envelope.min_y}, ${envelope.max_y}]`);
  } else {
    console.warn(`[correlateRooms] WARNING: No valid structural detections for page ${pageId}, skipping spatial envelope filter.`);
  }
  
  // Step A: Merge adjacent text boxes
  let mergedTexts = [];
  let unmerged = [...textDetections];
  
  while(unmerged.length > 0) {
    let current = unmerged.shift();
    let mergeGroup = [current];
    
    let added = true;
    while(added) {
      added = false;
      // Loop backward to safely splice while iterating
      for (let i = unmerged.length - 1; i >= 0; i--) {
        const candidate = unmerged[i];
        
        // check against any existing box in the current merge group
        for (const member of mergeGroup) {
          if (boxesOverlapY(member, candidate) && calculateDistanceX(member, candidate) < X_GAP_THRESHOLD_PX) {
            mergeGroup.push(candidate);
            unmerged.splice(i, 1);
            added = true;
            break;
          }
        }
      }
    }
    
    // Sort the group left-to-right to construct the string properly
    mergeGroup.sort((a, b) => a.bbox_x - b.bbox_x);
    
    // Combine properties
    const combinedText = mergeGroup.map(m => m.label).join(' ');
    const minX = Math.min(...mergeGroup.map(m => m.bbox_x));
    const minY = Math.min(...mergeGroup.map(m => m.bbox_y));
    const maxX = Math.max(...mergeGroup.map(m => m.bbox_x + m.bbox_width));
    const maxY = Math.max(...mergeGroup.map(m => m.bbox_y + m.bbox_height));
    const avgConfidence = mergeGroup.reduce((sum, m) => sum + m.confidence, 0) / mergeGroup.length;
    
    mergedTexts.push({
      original_labels: mergeGroup.map(m => m.label),
      text: combinedText,
      confidence: avgConfidence,
      bbox_x: minX,
      bbox_y: minY,
      bbox_width: maxX - minX,
      bbox_height: maxY - minY
    });
    
    if (mergeGroup.length > 1) {
      console.log(`[correlateRooms] Merged ${mergeGroup.length} text boxes: [${mergeGroup.map(m => `"${m.label}"`).join(', ')}] -> "${combinedText}"`);
    }
  }
  
  // Step B: Normalize against a dictionary
  for (const merged of mergedTexts) {
    const rawText = merged.text;
    const lowerRaw = rawText.toLowerCase();
    
    const roomCenter = computeCenter(merged);
    let exclusionReason = null;
    
    if (envelope) {
      if (roomCenter.x < envelope.min_x || roomCenter.x > envelope.max_x ||
          roomCenter.y < envelope.min_y || roomCenter.y > envelope.max_y) {
        exclusionReason = 'outside_drawing_envelope';
      }
    }
    
    // Dimension filtering
    if (!exclusionReason) {
      // Handles formats like 12'.7, 16'-4 1/2", 10', 8"-6"
      const isDimension = /^\d+['′]?[-\.\s]?\d*\s?(1\/2|1\/4|3\/4)?["″]?$/.test(rawText);
      if (isDimension) {
        exclusionReason = 'dimension_annotation';
      } else {
        // Log partial dimension matches (contains numbers and ' or " but failed full regex)
        if (/\d/.test(rawText) && /['′"″]/.test(rawText)) {
          console.log(`[correlateRooms] Dimension-like string rejected by regex: "${rawText}"`);
        }
      }
    }
    
    // Bug Fix 2: Structural exclusions
    const isFloorHeader = /^(first|second|third|fourth|ground)\s+floor$/i.test(rawText);
    const isTooLong = rawText.length > 40;
    const hasLegendKeywords = ["alarm", "extinguisher", "egress", "shut off", "exit", "means of"].some(kw => lowerRaw.includes(kw));
    const isTitleText = rawText === rawText.toUpperCase() && rawText.length > 15;

    if (!exclusionReason && (isFloorHeader || isTooLong || hasLegendKeywords || isTitleText)) {
       exclusionReason = 'keyword_exclusion';
    }

    if (exclusionReason) {
      console.log(`[correlateRooms] Exclusion (${exclusionReason}) for: "${rawText}" (needs_review=true)`);
      // Still insert, but mark as needs review and keep raw text
      const matchedWallIds = [];
      for (const wall of wallDetections) {
        const wallCenter = computeCenter(wall);
        const dist = Math.sqrt(Math.pow(roomCenter.x - wallCenter.x, 2) + Math.pow(roomCenter.y - wallCenter.y, 2));
        if (dist <= WALL_RADIUS_PX) matchedWallIds.push(wall.id);
      }
      
      await db.query(
        `INSERT INTO rooms (page_id, room_label, raw_ocr_text, confidence, bbox_x, bbox_y, bbox_width, bbox_height, matched_wall_ids, needs_review, exclusion_reason) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)`,
        [pageId, rawText, rawText, merged.confidence, merged.bbox_x, merged.bbox_y, merged.bbox_width, merged.bbox_height, matchedWallIds, true, exclusionReason]
      );
      continue;
    }
    
    let finalLabel = rawText;
    let needsReview = true;
    
    // Exact match takes priority and is always confident
    const exactMatch = ROOM_DICTIONARY.find(d => d.toLowerCase() === lowerRaw);
    if (exactMatch) {
      finalLabel = exactMatch;
      needsReview = false;
      console.log(`[correlateRooms] Exact match for "${rawText}" -> "${exactMatch}"`);
    } else {
      // Bug Fix 1: Length-aware fuzzy matching
      if (rawText.length >= 4) {
        let bestMatch = null;
        let minDistance = Infinity;
        
        for (const dictWord of ROOM_DICTIONARY) {
          const dist = distance(lowerRaw, dictWord.toLowerCase());
          if (dist < minDistance) {
            minDistance = dist;
            bestMatch = dictWord;
          }
        }
        
        const threshold = Math.max(1, Math.floor(0.3 * bestMatch.length));
        
        if (minDistance <= threshold) {
          finalLabel = bestMatch;
          needsReview = false;
          console.log(`[correlateRooms] Fuzzy match accepted: "${rawText}" -> "${bestMatch}" (dist: ${minDistance}, threshold: ${threshold})`);
        } else {
          console.log(`[correlateRooms] Fuzzy match rejected: "${rawText}" -> best was "${bestMatch}" (dist: ${minDistance} > threshold: ${threshold})`);
        }
      } else {
         console.log(`[correlateRooms] Skipping fuzzy match for short string: "${rawText}"`);
      }
    }
    
    // Step C: Spatial correlation with walls
    
    const matchedWallIds = [];
    
    for (const wall of wallDetections) {
      const wallCenter = computeCenter(wall);
      // Euclidean distance
      const dist = Math.sqrt(Math.pow(roomCenter.x - wallCenter.x, 2) + Math.pow(roomCenter.y - wallCenter.y, 2));
      if (dist <= WALL_RADIUS_PX) {
        matchedWallIds.push(wall.id);
      }
    }
    
    // Insert final room entry into the database
    await db.query(
      `INSERT INTO rooms 
       (page_id, room_label, raw_ocr_text, confidence, bbox_x, bbox_y, bbox_width, bbox_height, matched_wall_ids, needs_review, exclusion_reason) 
       VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)`,
      [pageId, finalLabel, rawText, merged.confidence, merged.bbox_x, merged.bbox_y, merged.bbox_width, merged.bbox_height, matchedWallIds, needsReview, null]
    );
  }
}

module.exports = { correlateRooms, computeDrawingEnvelope };
