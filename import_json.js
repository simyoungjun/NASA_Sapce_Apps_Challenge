// import_json.js
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import db, { insertPaper } from './db.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

function normalizeOne(obj){
  const toStr = (x) => (x == null ? null : String(x));

  // paper_id
  const pid = toStr(obj.paper_id ?? obj.id ?? obj.uid ?? obj.pid)?.trim();
  if (!pid) throw new Error('paper_id is required');

  // title
  const title = toStr(obj.title)?.trim();
  if (!title) throw new Error('title is required');

  // abstract (support multiple keys)
  const abstract = toStr(obj.abstract ?? obj.summary ?? obj.abs ?? obj.abstract_text ?? obj.description) ?? null;

  // authors → authors_json / authors_text
  let authors_json = null, authors_text = null;
  if (Array.isArray(obj.authors)) {
    authors_json = JSON.stringify(obj.authors);
    authors_text = obj.authors.join(', ');
  } else if (typeof obj.authors === 'string') {
    const arr = obj.authors.split(',').map(s=>s.trim()).filter(Boolean);
    authors_json = JSON.stringify(arr);
    authors_text = obj.authors;
  } else if (typeof obj.authors_text === 'string') {
    const arr = obj.authors_text.split(',').map(s=>s.trim()).filter(Boolean);
    authors_json = JSON.stringify(arr);
    authors_text = obj.authors_text;
  }

  // sections: object or JSON-string → JSON 저장
  let sections_json = null;
  if (obj.sections && typeof obj.sections === 'object') {
    sections_json = JSON.stringify(obj.sections);
  } else if (typeof obj.sections === 'string') {
    try { sections_json = JSON.stringify(JSON.parse(obj.sections)); } catch { /* ignore */ }
  } else if (typeof obj.sections_json === 'string') {
    // already stringified JSON
    sections_json = obj.sections_json;
  } else if (obj.sections_json && typeof obj.sections_json === 'object') {
    sections_json = JSON.stringify(obj.sections_json);
  }

  return { paper_id: pid, title, abstract, authors_json, authors_text, sections_json };
}

function loadJSON(filePath){
  const raw = fs.readFileSync(filePath, 'utf8').trim();
  // Try JSON Lines (one object per line)
  if (raw.includes('\n') && raw.split('\n').every(line => line.trim() === '' || line.trim().startsWith('{'))) {
    try {
      const lines = raw.split('\n').map(l=>l.trim()).filter(Boolean);
      const arr = lines.map(l=>JSON.parse(l));
      return arr;
    } catch { /* fallthrough */ }
  }
  // Standard JSON
  const data = JSON.parse(raw);
  if (Array.isArray(data)) return data;
  if (data && typeof data === 'object') {
    if (Array.isArray(data.items))   return data.items;
    if (Array.isArray(data.data))    return data.data;
    if (Array.isArray(data.records)) return data.records;
    if (Array.isArray(data.papers))  return data.papers;
    return [data];
  }
  return [];
}

async function main() {
  const inFile = process.argv[2];
  if (!inFile) {
    console.log('사용법: node import_json.js <path/to/papers.json>');
    process.exit(1);
  }
  const full = path.resolve(__dirname, inFile);
  const arr = loadJSON(full);

  let ok = 0, fail = 0;
  for (const obj of arr) {
    try {
      const rec = normalizeOne(obj);
      // de-duplicate by paper_id (replace existing row)
      try { db.prepare('DELETE FROM papers WHERE paper_id = ?').run(rec.paper_id); } catch {}
      insertPaper(rec);
      ok++;
    } catch (e) {
      console.error('Import failed for one record:', e.message);
      fail++;
    }
  }
  console.log(`✅ Import done. success=${ok}, failed=${fail}`);
}

main().catch(e => { console.error(e); process.exit(1); });
