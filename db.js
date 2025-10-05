import Database from 'better-sqlite3';
import path from 'path';
import { fileURLToPath } from 'url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
// DB 파일 경로는 프로젝트에 맞게 조정하세요 (이미 생성되어 있다고 가정)
const db = new Database(path.join(__dirname, 'data.sqlite'));

// 초기 스키마(이미 있다면 생략)
db.exec(`
CREATE TABLE IF NOT EXISTS papers (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  paper_id TEXT,
  title TEXT NOT NULL,
  abstract TEXT,
  authors_text TEXT,
  authors_json TEXT,
  sections_json TEXT,
  created_at TEXT DEFAULT (datetime('now'))
);
`);

// minimal migration: add paper_id if missing
try {
  const cols = db.prepare(`PRAGMA table_info(papers);`).all();
  const hasPaperId = cols.some(c => c.name === 'paper_id');
  if (!hasPaperId) {
    db.exec(`ALTER TABLE papers ADD COLUMN paper_id TEXT;`);
  }
} catch (e) {
  console.warn('[DB] paper_id migration check failed:', e?.message || String(e));
}

export default db;

// 🔹 페이지네이션 + mode=abs 지원 버전
export function listPapers({ q = '', mode = '', page = 1, pageSize = 20 }) {
  const offset = (page - 1) * pageSize;

  const params = [];
  let where = '';
  if (q) {
    where = `WHERE (title LIKE ? OR abstract LIKE ? OR authors_text LIKE ?)`;
    params.push(`%${q}%`, `%${q}%`, `%${q}%`);
  }

  // 총 개수(페이지 버튼용)
  const total = db.prepare(
    `SELECT COUNT(*) AS cnt FROM papers ${where}`
  ).get(...params).cnt;

  // 모드에 따라 컬럼 최소화 (abs면 초록 중심만)
  const cols = (mode === 'abs')
    ? `id, title, abstract, authors_text, created_at`
    : `id, title, abstract, authors_text, sections_json, authors_json, created_at`;

  // 실제 페이지 데이터
  const items = db.prepare(
    `SELECT ${cols}
     FROM papers
     ${where}
     ORDER BY created_at DESC, id DESC
     LIMIT ? OFFSET ?`
  ).all(...params, pageSize, offset);

  return { items, total };
}

// 필요시 단건/추가/삭제 그대로 유지
export function getPaper(id) {
  return db.prepare(`SELECT * FROM papers WHERE id=?`).get(id);
}

export function insertPaper({ paper_id = null, title, abstract, authors_json, authors_text, sections_json }) {
  const stmt = db.prepare(`
    INSERT INTO papers (paper_id, title, abstract, authors_json, authors_text, sections_json)
    VALUES (?, ?, ?, ?, ?, ?)
  `);
  const info = stmt.run(paper_id, title, abstract, authors_json, authors_text, sections_json);
  return info;
}

export function deletePaper(id) {
  return db.prepare(`DELETE FROM papers WHERE id=?`).run(id);
}
