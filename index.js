// server/index.js
import 'dotenv/config';
import express from 'express';
import cors from 'cors';
import fetch from 'node-fetch';
import fs from 'fs';
import path from 'path';

const app = express();
app.use(cors());
app.use(express.json({ limit: '1mb' }));

// ---------- cosine similarity ----------
function cosine(a, b) {
  let dot = 0, na = 0, nb = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-12);
}

// ---------- load the PDF index ----------
const INDEX_PATH = path.resolve('./data/index.json');
let INDEX = { items: [] };
if (fs.existsSync(INDEX_PATH)) {
  console.log('✅ Loaded PDF index:', INDEX_PATH);
  INDEX = JSON.parse(fs.readFileSync(INDEX_PATH, 'utf8'));
} else {
  console.log('⚠️ No index.json found. Run: npm run ingest');
}

// ---------- embed helper ----------
async function embed(text) {
  const r = await fetch('https://api.openai.com/v1/embeddings', {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${process.env.OPENAI_API_KEY}`,
      'Content-Type': 'application/json'
    },
    body: JSON.stringify({
      model: process.env.EMBED_MODEL || 'text-embedding-3-large',
      input: text.slice(0, 8000)
    })
  });
  if (!r.ok) {
    const t = await r.text();
    throw new Error(`Embeddings error: ${t}`);
  }
  const j = await r.json();
  return j.data[0].embedding;
}

// ---------- retrieve top-k chunks (diversify by page) ----------
async function retrieve(query, k = 8) {
  if (!INDEX.items.length) return [];
  const q = await embed(query);
  const scored = INDEX.items
    .map(it => ({ it, score: cosine(q, it.embedding) }))
    .sort((a, b) => b.score - a.score);

  const seen = new Set();
  const out = [];
  for (const s of scored) {
    const key = `${s.it.file}#${s.it.page}`;
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(s.it);
    if (out.length >= k) break;
  }
  return out;
}

// ---------- routes ----------
app.get('/health', (_req, res) => res.json({ ok: true }));

// Strict PDF-only Q&A with per-sentence citations
app.post('/api/ask', async (req, res) => {
  try {
    const { question, model = 'gpt-4.1' } = req.body || {};
    if (!question) return res.status(400).json({ error: 'question required' });

    const contexts = await retrieve(question, 8);

    const contextBlock = contexts
      .map((c, i) => `[[${i + 1}]] (${c.doc}, p.${c.page})\n${c.text}`)
      .join('\n\n');
    const citeMap = contexts.map((c, i) => ({ idx: i + 1, doc: c.doc, page: c.page }));

    const r = await fetch('https://api.openai.com/v1/chat/completions', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${process.env.OPENAI_API_KEY}`
      },
      body: JSON.stringify({
        model,
        temperature: 0.2,
        max_tokens: 800,
        messages: [
          {
            role: 'system',
            content:
              'Use ONLY the provided CONTEXT. After EVERY sentence add [n] style citations mapping to the context list. ' +
              'If unsupported by context, say information is insufficient.'
          },
          {
            role: 'user',
            content: `QUESTION:\n${question}\n\nCONTEXT:\n${contextBlock}`
          }
        ]
      })
    });

    if (!r.ok) {
      const errText = await r.text();
      return res.status(500).json({ error: `OpenAI error: ${errText}` });
    }
    const data = await r.json();
    const answer = data?.choices?.[0]?.message?.content?.trim() || '';

    return res.json({ text: answer, sources: citeMap });
  } catch (err) {
    console.error(err);
    return res.status(500).json({ error: err.message || 'server error' });
  }
});


// ---------- start ----------
const PORT = process.env.PORT || 8787;
app.listen(PORT, () => {
  console.log(`🚀 Server running on http://localhost:${PORT}`);
});
