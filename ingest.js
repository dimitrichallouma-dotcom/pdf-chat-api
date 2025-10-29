// server/ingest.js
import 'dotenv/config';
import fs from 'fs';
import path from 'path';
import fetch from 'node-fetch';
import pdf from 'pdf-parse';

const PDF_DIR = path.resolve('./pdfs');
const OUT_DIR = path.resolve('./data');
const OUT_FILE = path.join(OUT_DIR, 'index.json');
const MODEL = process.env.EMBED_MODEL || 'text-embedding-3-large';

function splitIntoChunks(text, maxLen = 1200, overlap = 150) {
  const chunks = [];
  if (!text) return chunks;

  // Safety: make sure overlap < maxLen
  if (overlap >= maxLen) overlap = Math.floor(maxLen / 4);

  const len = text.length;
  let start = 0;

  while (start < len) {
    const end = Math.min(len, start + maxLen);
    const slice = text.slice(start, end).trim();
    if (slice) chunks.push(slice);

    // If we reached the end, stop (prevents infinite loop on short text)
    if (end === len) break;

    // Move forward with overlap
    start = end - overlap;
    if (start < 0) start = 0;
  }

  return chunks;
}


async function embedBatch(texts) {
  const r = await fetch('https://api.openai.com/v1/embeddings', {
    method: 'POST',
    headers: {
      'Authorization': `Bearer ${process.env.OPENAI_API_KEY}`,
      'Content-Type': 'application/json'
    },
    body: JSON.stringify({ model: MODEL, input: texts })
  });
  const data = await r.json();
  return data.data.map(d => d.embedding);
}

async function main() {
  fs.mkdirSync(OUT_DIR, { recursive: true });

  const files = fs.readdirSync(PDF_DIR).filter(f => f.toLowerCase().endsWith('.pdf'));
  const index = [];

  for (const file of files) {
    const full = path.join(PDF_DIR, file);
    const buf = fs.readFileSync(full);
    const parsed = await pdf(buf);

    const pages = parsed.text.split(/\\n\\s*\\n/g); // basic fallback page splitting

    for (let p = 0; p < pages.length; p++) {
      const pageText = (pages[p] || '').trim();
      if (!pageText) continue;

      const chunks = splitIntoChunks(pageText);
      const embeds = await embedBatch(chunks);

      chunks.forEach((text, i) => {
        index.push({
          id: `${file}#p${p + 1}#c${i + 1}`,
          doc: file.replace('.pdf', ''),
          file,
          page: p + 1,
          text,
          embedding: embeds[i]
        });
      });
    }
  }

  fs.writeFileSync(OUT_FILE, JSON.stringify({ items: index }, null, 2));
  console.log(`✅ Index complete! ${index.length} items written to data/index.json`);
}

main().catch(err => console.error('❌ Error running ingest.js:', err));
// JavaScript Document