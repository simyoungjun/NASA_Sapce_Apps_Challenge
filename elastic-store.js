// elastic-store.js — ES 9.x semantic_text + auto-heal
import { Client } from '@elastic/elasticsearch';

let _client = null;
function getClient() {
  if (_client) return _client;
  const node = process.env.ES_NODE;
  const cloudId = process.env.CLOUD_ID; // 선택
  const apiKey = process.env.ES_API_KEY;
  const auth =
    apiKey
      ? { apiKey }
      : (process.env.ES_USERNAME && process.env.ES_PASSWORD
          ? { username: process.env.ES_USERNAME, password: process.env.ES_PASSWORD }
          : undefined);

  _client = cloudId ? new Client({ cloud: { id: cloudId }, auth })
                    : new Client({ node, auth });
  return _client;
}

const INDEX = 'papers-semantic';

export async function ensureSemanticIndex(indexName = INDEX) {
  const client = getClient();
  const exists = await client.indices.exists({ index: indexName });
  if (exists) return { acknowledged: true, alreadyExists: true };
  return client.indices.create({
    index: indexName,
    mappings: {
      properties: {
        title:    { type: 'text' },
        authors:  { type: 'text' },
        text:     { type: 'semantic_text' }, // ✅ 검색 필드
        paper_id: { type: 'keyword' },
        chunk_id: { type: 'integer' }
      }
    }
  }, { ignore: [400] });
}

export async function createSemanticIndex(indexName = INDEX) {
  // alias for compatibility
  return ensureSemanticIndex(indexName);
}

export async function indexPaperChunk(indexName = INDEX, doc) {
  const client = getClient();
  if (!doc?.text) throw new Error('doc.text is required for semantic_text');
  await ensureSemanticIndex(indexName);
  return client.index({ index: indexName, document: doc });
}

export async function searchSemantic(indexName = INDEX, query, size = 10) {
  const client = getClient();
  try {
    const res = await client.search({
      index: indexName,
      size,
      query: { semantic: { field: 'text', query } }
    });
    return res.hits.hits.map(h => ({ id: h._id, score: h._score, ...h._source }));
  } catch (e) {
    // 자동 복구: 인덱스 없으면 생성 후 1회 재시도
    if (e?.meta?.statusCode === 404 &&
        String(e?.meta?.body?.error?.type || '').includes('index_not_found')) {
      await ensureSemanticIndex(indexName);
      const res = await client.search({
        index: indexName,
        size,
        query: { semantic: { field: 'text', query } }
      });
      return res.hits.hits.map(h => ({ id: h._id, score: h._score, ...h._source }));
    }
    throw e;
  }
}