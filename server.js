// server.js
import express from 'express';
import dotenv from 'dotenv';
dotenv.config();
console.log("API KEY?", process.env.GOOGLE_API_KEY);  // 테스트
import path from 'path';
import fs from 'fs';
import { fileURLToPath } from 'url';
import db, { listPapers, getPaper, deletePaper, insertPaper } from './db.js';
import { askGemini } from './ai-ask.js';


// ✅ RAG 추가 import
import { embedQuery } from './rag-embed.js';
import { loadVectorJson, topkByCosine, topkMergeByPaper, setAbstractLookup } from './rag-store.js';

import { Client } from '@elastic/elasticsearch';

// ✅ Elasticsearch 클라이언트 초기화 (Elastic Cloud 우선, node URL 대체 지원)
let esClient = null;
(async () => {
  try {
    if (process.env.ELASTICSEARCH_CLOUD_ID && process.env.ELASTICSEARCH_API_KEY) {
      // Elastic Cloud 방식
      esClient = new Client({
        cloud: { id: process.env.ELASTICSEARCH_CLOUD_ID },
        auth: { apiKey: process.env.ELASTICSEARCH_API_KEY },
      });
      const info = await esClient.info();
      console.log(`✅ Elasticsearch connected (cloud): ${info?.version?.number || 'ok'}`);
    } else if (process.env.ELASTICSEARCH_URL && process.env.ELASTICSEARCH_API_KEY) {
      // 일반 node URL 방식 (self-hosted/serverless)
      esClient = new Client({
        node: process.env.ELASTICSEARCH_URL,
        auth: { apiKey: process.env.ELASTICSEARCH_API_KEY },
      });
      const info = await esClient.info();
      console.log(`✅ Elasticsearch connected (node): ${info?.version?.number || 'ok'}`);
    } else {
      console.log('ℹ️ Elasticsearch env not set; ES endpoints will return 503');
    }
  } catch (error) {
    console.error('⚠️ Elasticsearch connection failed:', error.message);
    esClient = null;
  }
})();

dotenv.config();

const PORT = process.env.PORT || 3000;
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const app = express();

app.use(express.json({ limit: '1mb' }));
app.use('/', express.static(path.join(__dirname, 'public')));

// ✅ 서버 기동 시, 사전계산 임베딩 JSON 로드
//    경로는 네 파일 위치에 맞게 변경 가능 (예: "data/chunks.json")
loadVectorJson('data/chunks.json');

// ✅ Load abstracts from data/data.json and wire via paper_id
try {
  const papersPath = path.resolve('data/data.json');
  const raw = JSON.parse(fs.readFileSync(papersPath, 'utf8'));

  // Support common container shapes
  const arr = Array.isArray(raw)
    ? raw
    : (Array.isArray(raw.items)   ? raw.items
    : (Array.isArray(raw.data)    ? raw.data
    : (Array.isArray(raw.records) ? raw.records
    : (Array.isArray(raw.papers)  ? raw.papers : []))));

  const absMap = new Map();
  for (const p of arr) {
    const pid = (p.paper_id ?? p.id ?? p.uid ?? p.pid);
    if (pid == null) continue;
    const abs = (p.abstract ?? p.summary ?? p.abs ?? p.abstract_text ?? p.description ?? '').toString();
    absMap.set(String(pid), abs);
  }

  setAbstractLookup((paper_id) => absMap.get(String(paper_id)) || "");
  console.log(`[RAG] abstracts loaded from data.json: ${absMap.size}`);
} catch (e) {
  console.warn('[RAG] abstracts not loaded from data/data.json:', e?.message || String(e));
}

// 1) 논문 목록/검색 (SQLite)
app.get('/api/papers', (req, res) => {
  const q = (req.query.q || '').toString().trim();
  const mode = (req.query.mode || '').toString(); // 'abs'면 abstract만
  const page = Math.max(1, parseInt(req.query.page || '1', 10));
  const pageSize = Math.min(100, Math.max(1, parseInt(req.query.pageSize || '20', 10)));

  const { items, total } = listPapers({ q, mode, page, pageSize }); // ← db.js 새 시그니처
  res.json({
    items,
    total,
    page,
    pageSize,
    totalPages: Math.max(1, Math.ceil(total / pageSize)),
  });
});

// 2) 논문 상세 (SQLite)
app.get('/api/papers/:id', (req, res) => {
  const id = Number(req.params.id);
  const row = getPaper(id);
  if (!row) return res.status(404).json({ error: 'not found' });
  try { row.authors = row.authors_json ? JSON.parse(row.authors_json) : null; } catch { row.authors = null; }
  try { row.sections = row.sections_json ? JSON.parse(row.sections_json) : null; } catch { row.sections = null; }
  delete row.authors_json;
  delete row.sections_json;
  res.json(row);
});

// 3) 논문 단건 추가 (SQLite)
app.post('/api/papers', (req, res) => {
  try {
    const { title, abstract, authors, sections } = req.body || {};
    if (!title || !String(title).trim()) return res.status(400).json({ error: 'title is required' });
    const authors_json = authors ? JSON.stringify(authors) : null;
    const authors_text = Array.isArray(authors) ? authors.join(', ') : (authors || null);
    const sections_json = sections ? JSON.stringify(sections) : null;
    const info = insertPaper({ title: String(title).trim(), abstract: abstract || null, authors_json, authors_text, sections_json });
    const row = getPaper(info.lastInsertRowid);
    res.status(201).json(row);
  } catch (e) {
    console.error(e);
    res.status(500).json({ error: String(e?.message || e) });
  }
});

// 4) 삭제 (SQLite)
app.delete('/api/papers/:id', (req, res) => {
  const id = Number(req.params.id);
  const info = deletePaper(id);
  res.json({ deleted: info.changes });
});

// ✅ 5) RAG 유사도 검색 (사전계산 임베딩 JSON + Gemini 쿼리 임베딩)
app.post('/api/rag-search', async (req, res) => {
  try {
    const { query, topK = 10 } = req.body || {};
    if (!query) return res.status(400).json({ error: 'query required' });
    console.log("💡 RAG 요청:", req.body);  // 들어온 query 확인
    // (1) 쿼리 임베딩
    const qvec = await embedQuery(query);

    // (2) 코사인 Top-K
    // const hits = topkByCosine(qvec, topK).map(h => ({
    //   score: h.score,
    //   title: h.meta.title,
    //   authors: h.meta.authors,
    //   section: h.meta.section,
    //   snippet: (h.meta.text || '').slice(0, 900)
    // }));
    const hits = topkMergeByPaper(qvec, {
      kChunks: 50,     // 청크 상위 50개
      maxPapers: 10,   // 논문 상위 10개
      join: "\n\n",    // 합칠 때 구분자
      maxChars: 3000   // 합친 텍스트 길이 제한
    });

    res.json({ results: hits });
  } catch (e) {
    console.error(e);
    res.status(500).json({ error: String(e?.message || e) });
  }
});



app.post('/api/ai-ask', async (req, res) => {
  try {
    const { query } = req.body || {};
    if (!query) return res.status(400).json({ error: 'query required' });

    const result = await askGemini(query); // { model, answer, debug? }
    if (!result.answer) {
      // 빈 응답이면 200으로 주되, 프론트가 표시할 수 있도록 debug 포함
      console.warn("[/api/ai-ask] Empty answer payload:", result);
    }
    res.json(result);
  } catch (e) {
    console.error("[/api/ai-ask] error:", e);
    res.status(500).json({ error: String(e?.message || e) });
  }
});



// ✅ Elasticsearch semantic search (semantic_text or text fallback)
app.post('/api/search-papers', async (req, res) => {
  if (!esClient) return res.status(503).json({ error: 'Elasticsearch not configured' });
  try {
    const { query, index = 'papers', size = 10 } = req.body || {};
    if (!query) return res.status(400).json({ error: 'query required' });

    const result = await esClient.search({
      index,
      body: {
        query: {
          multi_match: {
            query,
            fields: ['title^3','abstract^2','authors','sections.text'],
            type: 'best_fields',
            fuzziness: 'AUTO'
          }
        },
        size
      }
    });

    const hits = (result.hits?.hits || []).map(hit => ({
      id: hit._id,
      score: hit._score,
      source: hit._source
    }));
    res.json({ results: hits });
  } catch (e) {
    console.error('[/api/search-papers] error:', e);
    res.status(500).json({ error: e?.message || String(e) });
  }
});

// paper_id 기준 상세 조회 (RAG 카드 클릭 시 사용)
// paper_id 기준 상세 조회 (RAG 카드 클릭 시 사용)
app.get('/api/paper-by-id/:pid', (req, res) => {
  try {
    const pid = req.params.pid;
    if (!pid) return res.status(400).json({ error: 'Missing paper_id' });

    // ✅ data.json에서만 paper_id 매칭
    const papersPath = path.resolve('data/data.json');
    const raw = JSON.parse(fs.readFileSync(papersPath, 'utf8'));
    const arr = Array.isArray(raw)
      ? raw
      : raw.items || raw.data || raw.records || raw.papers || [];

    const match = arr.find(p => String(p.paper_id ?? p.id ?? p.uid ?? p.pid) === String(pid));

    if (!match) {
      return res.status(404).json({ error: 'Not found in data.json' });
    }

    // ✅ 필요한 필드만 반환
    const authors = Array.isArray(match.authors)
      ? match.authors.join(', ')
      : match.authors || '';
    const abstract = match.abstract || match.summary || '';
    const sections = match.sections || {};

    res.json({
      paper_id: match.paper_id ?? match.id,
      title: match.title,
      authors,
      abstract,
      sections,
      created_at: match.created_at || null,
      source: 'data.json'
    });
  } catch (err) {
    console.error('[API] /api/paper-by-id error:', err);
    res.status(500).json({ error: err.message });
  }
});


// ================= Debug: paper_id sync check =================
app.get('/api/debug/paper-id-sync', (req, res) => {
  try {
    const chunksPath = path.resolve('data/chunks.json');
    if (!fs.existsSync(chunksPath)) {
      return res.status(404).json({ error: 'chunks.json not found at data/chunks.json' });
    }

    const raw = JSON.parse(fs.readFileSync(chunksPath, 'utf8'));
    const arr = Array.isArray(raw) ? raw : (Array.isArray(raw.items) ? raw.items : []);

    // 1) collect paper_ids from chunks (meta.paper_id or paper_id)
    const idsFromChunks = new Set();
    for (const it of arr) {
      const pid = (it?.meta?.paper_id ?? it?.paper_id ?? it?.meta?.id ?? it?.id);
      if (pid != null) idsFromChunks.add(String(pid));
    }

    // 2) collect paper_ids from DB (papers table)
    const rows = db.prepare(`SELECT id, paper_id FROM papers`).all();
    const idsFromDb = new Set();
    const numericIdMap = new Map(); // id → paper_id string
    for (const r of rows) {
      const pid = (r.paper_id != null && r.paper_id !== '') ? String(r.paper_id) : String(r.id);
      idsFromDb.add(pid);
      numericIdMap.set(String(r.id), pid);
    }

    // 3) compute diffs
    const missingInDb = [];
    idsFromChunks.forEach(pid => { if (!idsFromDb.has(pid)) missingInDb.push(pid); });

    const missingInChunks = [];
    idsFromDb.forEach(pid => { if (!idsFromChunks.has(pid)) missingInChunks.push(pid); });

    res.json({
      summary: {
        chunks_total: idsFromChunks.size,
        db_total: idsFromDb.size,
        missing_in_db: missingInDb.length,
        missing_in_chunks: missingInChunks.length,
      },
      samples: {
        missing_in_db: missingInDb.slice(0, 50),
        missing_in_chunks: missingInChunks.slice(0, 50),
      }
    });
  } catch (e) {
    console.error('[debug] /api/debug/paper-id-sync error:', e);
    res.status(500).json({ error: String(e?.message || e) });
  }
});
// =============================================================


app.listen(PORT, () => {
  console.log(`✅ Web server → http://localhost:${PORT}`);
});





