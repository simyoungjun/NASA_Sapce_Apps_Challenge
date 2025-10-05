// rag-store.js
import fs from "fs";
import path from "path";

const OUTPUT_DIM = Number(768);

// 메모리 내에 벡터 행렬(행: 문서청크)과 메타 보관
let V = null;              // Float32Array (rows * dim)
let rows = 0;
let metas = [];            // [{title, text, section, authors, ...}]

// Optional: abstract lookup hook (server injects a function)
let _abstractLookup = null; // (paper_id) => string
export function setAbstractLookup(fn) { _abstractLookup = typeof fn === 'function' ? fn : null; }

// JSON 로드: data/chunks.json (배열 또는 {items:[...]} 등 유연 처리)
export function loadVectorJson(jsonPath = "data/chunks.json") {
  const p = path.resolve(jsonPath);
  const raw = JSON.parse(fs.readFileSync(p, "utf8"));

  const arr = Array.isArray(raw)
    ? raw
    : Array.isArray(raw.items) ? raw.items
    : Array.isArray(raw.data)  ? raw.data
    : Array.isArray(raw.records)? raw.records
    : Array.isArray(raw.chunks) ? raw.chunks
    : [];

  const vecs = [];
  metas = [];
  let skipped = 0;

  for (const ch of arr) {
    const emb = ch.embedding || ch.contentVector || ch.vec; // 키 이름 다양성 대응
    if (!Array.isArray(emb) || emb.length !== OUTPUT_DIM) { skipped++; continue; }

    vecs.push(...emb); // 평탄화하여 한 덩어리 배열에 넣기
    metas.push({
      paper_id: ch.paper_id, chunk_id: ch.chunk_id,
      title: ch.title || "(no title)",
      authors: ch.authors || "",
      section: ch.section || ch.heading || "",
      text: ch.text || ch.content || ""
      // intentionally do NOT copy any keyword-like fields
    });
  }

  rows = metas.length;
  V = new Float32Array(vecs); // length = rows * dim
  console.log(`[RAG-STORE] loaded rows=${rows}, dim=${OUTPUT_DIM}, skipped=${skipped}`);
}

// q: Float32Array(dim)
// 반환: 상위 k개 [{score, meta, index}]
export function topkByCosine(q, k = 10) {
  if (!V || rows === 0) return [];
  const dim = OUTPUT_DIM;
  // q 정규화
  let qnorm = 0;
  for (let i = 0; i < dim; i++) qnorm += q[i]*q[i];
  qnorm = Math.sqrt(qnorm) || 1;
  // 각 행 정규화 내적
  const scores = new Float32Array(rows);
  for (let r = 0; r < rows; r++) {
    let dot = 0, vnorm = 0;
    const base = r*dim;
    for (let j = 0; j < dim; j++) {
      const v = V[base+j];
      dot += v*q[j];
      vnorm += v*v;
    }
    const denom = (Math.sqrt(vnorm)||1) * qnorm;
    scores[r] = dot / denom;
  }
  // 상위 k 인덱스 추출 (간단 정렬)
  const idx = [...Array(rows).keys()];
  idx.sort((a,b)=> scores[b]-scores[a]);
  const top = idx.slice(0, k).map(i => ({
    score: scores[i],
    index: i,
    meta: metas[i]
  }));
  return top;
}

export function getMeta(i) { return metas[i]; }

// === utils: chunk_id의 숫자 순서 키 추출 (예: "abc:sections:12" → 12) ===
function chunkOrderKey(chunk_id = "") {
  const m = String(chunk_id).match(/:(\d+)\s*$/);
  return m ? parseInt(m[1], 10) : 0;
}

/**
 * 쿼리 벡터 q로 상위 kChunks개의 청크를 뽑고,
 * 같은 paper_id끼리 텍스트를 chunk_id 순서대로 합쳐 "하나의 청크"처럼 반환.
 *
 * @param {Float32Array} q              - 쿼리 임베딩 (dim = OUTPUT_DIM)
 * @param {object}       opts
 *  - kChunks   : 상위 청크 개수 (기본 50)
 *  - maxPapers : 반환 논문 수 (기본 10)
 *  - join      : 청크 합칠 때 구분자 (기본 "\n\n")
 *  - maxChars  : 합친 텍스트 최대 길이 (기본 3000)
 * @returns {Array<{
 *   paper_id, title, authors, abstract, score, text, snippet, section, chunk_id, embedding, sources
 * }>}
 */
export function topkMergeByPaper(
  q,
  { kChunks = 50, maxPapers = 10, join = "\n\n", maxChars = 3000 } = {}
) {
  // 1) 먼저 청크 단위 Top-k
  const hits = topkByCosine(q, kChunks); // [{score, index, meta}...]

  // 2) paper_id로 그룹핑
  const byPaper = new Map(); // pid -> [{score, meta, index}]
  for (const h of hits) {
    const pid = h.meta?.paper_id || "(unknown)";
    if (!byPaper.has(pid)) byPaper.set(pid, []);
    byPaper.get(pid).push(h);
  }

  // 3) 각 논문 그룹에서 chunk_id 순서대로 텍스트 합치고, 점수는 최대값 사용
  const merged = [];
  for (const [pid, group] of byPaper.entries()) {
    // 대표 메타
    const first = group[0]?.meta || {};
    const title = first.title || "(no title)";
    const authors = first.authors || "";
    const abstract = _abstractLookup ? (_abstractLookup(pid) || "") : "";

    // 점수(논문 대표 점수) = 그룹 내 최대 score
    const score = Math.max(...group.map(g => g.score));

    // 텍스트 합치기: 같은 논문 내 "원래 순서" 보존을 위해 chunk_id 숫자 기준 정렬
    const sorted = group.slice().sort(
      (a, b) => chunkOrderKey(a.meta?.chunk_id) - chunkOrderKey(b.meta?.chunk_id)
    );

    let text = "";
    for (const g of sorted) {
      const t = g.meta?.text || "";
      if (!t) continue;
      const next = text ? text + join + t : t;
      if (next.length > maxChars) { text = next.slice(0, maxChars) + "…"; break; }
      text = next;
    }

    merged.push({
      paper_id: pid,
      title,
      authors,
      abstract,            // ✅ 추가
      score,
      text,                 // 합쳐진 본문
      snippet: abstract || text, // ✅ abstract 우선
      section: "merged",    // 하나의 청크처럼 표시
      chunk_id: `${pid}:merged`,
      embedding: null,      // 임베딩 비움/생략
      // 참고용: 어떤 청크들이 합쳐졌는지
      sources: sorted.map(s => ({
        chunk_id: s.meta?.chunk_id || "",
        section: s.meta?.section || "",
        score: s.score
      })),
    });
  }

  // 4) 논문 점수로 정렬하고 상위 maxPapers만
  merged.sort((a, b) => b.score - a.score);
  return merged.slice(0, maxPapers);
}
