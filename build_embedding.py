

import os, re, json, time, numpy as np
import google.generativeai as genai
from typing import List, Dict, Any

# ===== 타이머/로그 =====
def t_now(): return time.perf_counter()
def t_span(s): return f"{(time.perf_counter() - s):.3f}s"
def log(msg, ts=None):
    if ts is None: print(msg)
    else: print(f"{msg} | elapsed={t_span(ts)}")

# ===== 설정 =====
SRC_LOCAL_PATH = "./Final_merged_data(real last).json"  # 로컬 원본
OUT_PATH = "./embedded.json"                            # 누적 저장 대상
TMP_PATH = "./embedded.json.tmp"                        # 원자적 교체용 임시 파일

EMBEDDING_MODEL_PRIMARY = "models/text-embedding-004"
EMBEDDING_MODEL_ALT = "text-embedding-004"

# 성능 파라미터(네 환경 맞게 조정)
MAX_CHUNK_CHARS = 1800   # 1500~2000 사이 추천
BATCH_SIZE = 192         # 128/192/256 중 최적점 테스트
SLEEP_PER_ITEM = 0.0     # 레이트리밋 없으면 0

# 포함 대상
INCLUDE_TITLE = True
INCLUDE_ABSTRACT = True
INCLUDE_SECTIONS = True
INCLUDE_REFERENCES = False  # 요청: references 제외

# ===== 환경 =====
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError("Set GEMINI_API_KEY first. (export GEMINI_API_KEY=...)")
genai.configure(api_key=GEMINI_API_KEY)
log("[INIT] GEMINI_API_KEY loaded.")

# ===== 유틸 =====
def stringify_sections(sections) -> str:
    collected = []
    def walk(x):
        if x is None: return
        if isinstance(x, str):
            s = x.strip()
            if s: collected.append(s)
        elif isinstance(x, (int, float)):
            collected.append(str(x))
        elif isinstance(x, dict):
            priority = ["heading","title","subheading","subtitle","section","content","text","body","description"]
            used = set()
            for k in priority:
                if k in x:
                    walk(x[k]); used.add(k)
            for k, v in x.items():
                if k not in used: walk(v)
        elif isinstance(x, list):
            for v in x: walk(v)
        else:
            collected.append(str(x))
    walk(sections)
    return "\n\n".join(collected)

def split_text(text: str, max_chars: int):
    sents = re.split(r'(?<=[.!?。])\s+', (text or "").strip())
    buf, cur = [], 0
    for s in sents:
        if not s: continue
        if cur + len(s) + 1 <= max_chars:
            buf.append(s); cur += len(s) + 1
        else:
            if buf: yield " ".join(buf)
            buf, cur = [s], len(s)
    if buf: yield " ".join(buf)

def normalize_authors(auth):
    if isinstance(auth, list): return ", ".join(map(str, auth))
    return str(auth or "")

def load_local_json(path: str):
    ts = t_now()
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    log(f"[LOAD] Local JSON loaded from {path}", ts)
    return obj

def normalize_docs(payload) -> List[Dict[str, Any]]:
    docs = []
    if isinstance(payload, dict) and any(k in payload for k in ["title","authors","abstract","sections","references"]):
        docs = [payload]
    if not docs:
        candidates = []
        if isinstance(payload, list):
            candidates = payload
        elif isinstance(payload, dict):
            for key in ["papers","data","items","records"]:
                if key in payload and isinstance(payload[key], list):
                    candidates = payload[key]; break
        for d in candidates:
            if isinstance(d, dict) and any(k in d for k in ["title","authors","abstract","sections","references"]):
                docs.append(d)
    return docs

# ===== 임베딩 =====
def extract_vec(out):
    if isinstance(out, dict):
        emb = out.get("embedding")
        if isinstance(emb, dict) and "values" in emb:
            return np.array(emb["values"], dtype=np.float32)
        if isinstance(emb, list):
            return np.array(emb, dtype=np.float32)
    if hasattr(out, "embedding"):
        emb = out.embedding
        if hasattr(emb, "values"):
            return np.array(emb.values, dtype=np.float32)
    raise RuntimeError("Unknown embedding return format")

def embed_batch(texts):
    vecs = []
    for t in texts:
        try:
            out = genai.embed_content(model=EMBEDDING_MODEL_PRIMARY, content=t)
        except Exception:
            out = genai.embed_content(model=EMBEDDING_MODEL_ALT, content=t)
        v = extract_vec(out)
        vecs.append(v)
        if SLEEP_PER_ITEM:
            time.sleep(SLEEP_PER_ITEM)
    return np.vstack(vecs)

# ===== 누적 저장 로딩/쓰기 =====
def init_or_load_out(path: str):
    # 기존 embedded.json 있으면 로드해서 이어쓰기, 없으면 새로 만든다
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        # 필수 키 보정
        obj.setdefault("dim", 0)
        obj.setdefault("total_chunks", 0)
        obj.setdefault("model_info", {
            "embed_model_primary": EMBEDDING_MODEL_PRIMARY,
            "embed_model_alt": EMBEDDING_MODEL_ALT
        })
        obj.setdefault("chunks", [])
        return obj
    else:
        return {
            "dim": 0,
            "total_chunks": 0,
            "model_info": {
                "embed_model_primary": EMBEDDING_MODEL_PRIMARY,
                "embed_model_alt": EMBEDDING_MODEL_ALT
            },
            "chunks": []
        }

def atomic_write(path: str, obj: dict, tmp_path: str):
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp_path, path)  # 원자적 교체

def append_and_save(out_obj: dict, new_chunks: list, dim: int):
    # 누적
    out_obj["chunks"].extend(new_chunks)
    out_obj["total_chunks"] = len(out_obj["chunks"])
    if dim and (not out_obj.get("dim")):
        out_obj["dim"] = int(dim)
    # 저장(원자적)
    atomic_write(OUT_PATH, out_obj, TMP_PATH)
    log(f"[SAVE] checkpoint -> {OUT_PATH} (total_chunks={out_obj['total_chunks']})")

# ===== 빌드(배치 임베딩 + 배치마다 저장) =====
def build_with_checkpoints(payload,
                           max_chunk_chars=MAX_CHUNK_CHARS,
                           batch_size=BATCH_SIZE):
    docs_raw = normalize_docs(payload)
    total_docs = len(docs_raw)
    log(f"[BUILD] Docs detected: {total_docs}")

    # 1) 텍스트/메타 모으기
    texts, metas = [], []
    for doc_idx, doc in enumerate(docs_raw):
        paper_id = doc_idx
        title = (doc.get("title") or "").strip()
        authors = normalize_authors(doc.get("authors"))
        abstract = doc.get("abstract") or ""
        sections_text = stringify_sections(doc.get("sections"))

        def enqueue(section_name: str, full_text: str):
            for i, ch in enumerate(split_text(full_text, max_chunk_chars)):
                texts.append(ch)
                metas.append({
                    "paper_id": paper_id,
                    "title": title,
                    "authors": authors,
                    "section": section_name,
                    "heading": section_name,
                    "chunk_local_idx": i
                })

        if INCLUDE_TITLE and title:
            enqueue("title", title)
        if INCLUDE_ABSTRACT and abstract:
            enqueue("abstract", abstract)
        if INCLUDE_SECTIONS and sections_text:
            enqueue("sections", sections_text)
        # references 제외

        if (doc_idx + 1) % 50 == 0 or doc_idx == total_docs - 1:
            log(f"[BUILD] Enqueued docs: {doc_idx+1}/{total_docs}")

    total_chunks = len(texts)
    log(f"[EMBED] Total chunks to embed: {total_chunks}")

    # 2) 기존 결과 로드(이어쓰기)
    out_obj = init_or_load_out(OUT_PATH)
    # 이미 처리된 청크 수만큼 스킵(재시작 대응) — 단, chunk_id 일치 체크가 가장 안전하지만
    # 여기선 간단히 길이 기반으로 스킵하되, 동일한 청킹 순서가 유지된다는 전제
    processed = out_obj.get("total_chunks", 0)
    if processed > 0:
        log(f"[RESUME] Detected existing chunks: {processed}. Will skip these from current run.")
    start_index = processed if processed < total_chunks else total_chunks

    # 3) 배치 임베딩 + 배치마다 저장
    dim_detect = out_obj.get("dim", 0) or None
    ts_all = t_now()

    for start in range(start_index, total_chunks, batch_size):
        end = min(start + batch_size, total_chunks)
        ts_batch = t_now()

        batch_texts = texts[start:end]
        batch_metas = metas[start:end]

        # 임베딩
        vs = embed_batch(batch_texts)
        if vs.size:
            if dim_detect is None:
                dim_detect = vs.shape[1]

        # 청크 레코드 조립(이번 배치분)
        batch_chunks = []
        for meta, vec, text in zip(batch_metas, vs, batch_texts):
            chunk_id = f"{meta['paper_id']}:{meta['section']}:{meta['chunk_local_idx']}"
            batch_chunks.append({
                "chunk_id": chunk_id,
                "paper_id": meta["paper_id"],
                "title": meta["title"],
                "authors": meta["authors"],
                "section": meta["section"],
                "heading": meta["heading"],
                "text": text,
                "vector": vec.tolist()
            })

        # 누적 저장(체크포인트)
        append_and_save(out_obj, batch_chunks, dim_detect or 0)

        log(f"[EMBED] batch {start}-{end-1} done", ts_batch)

    log("[EMBED] All embedding done", ts_all)
    # 최종 메타 업데이트(혹시 모를 dim 보정)
    if dim_detect and not out_obj.get("dim"):
        out_obj["dim"] = int(dim_detect)
        atomic_write(OUT_PATH, out_obj, TMP_PATH)
        log("[SAVE] finalized header (dim set)")

    return out_obj

# ===== main =====
if __name__ == "__main__":
    print("[CWD]", os.getcwd())
    print("[SRC exists?]", os.path.exists(SRC_LOCAL_PATH))

    total_ts = t_now()
    payload = load_local_json(SRC_LOCAL_PATH)
    out = build_with_checkpoints(payload,
                                 max_chunk_chars=MAX_CHUNK_CHARS,
                                 batch_size=BATCH_SIZE)

    log(f"[ALL] Done. total_chunks={out['total_chunks']}, dim={out.get('dim',0)}", total_ts)