import os
import json
import sqlite3
import hashlib
from datetime import datetime, timezone, timedelta
import numpy as np
from google import genai

client = genai.Client()

EMBED_MODEL = "text-embedding-004"
CHAT_MODEL = "gemini-2.5-flash"
DB_FILE = "rag_metadata.db"
VEC_FILE = "rag_vectors.npz"
LOG_FILE = "rag_audit_log.jsonl"

SUPPORTED_EXTS = (".txt", ".md", ".json", ".csv", ".py")
BLOCKED_KEYWORDS = ("secret", "key", "token", "password", "vault", "credential", "private", ".env")
BLOCKED_DIRS = (".git", "__pycache__", "node_modules", "venv", ".venv", "NT2026_Key_Vault")

def init_db():
    conn = sqlite3.connect(DB_FILE)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            rel_path TEXT,
            file_hash TEXT,
            chunk_idx INTEGER,
            content TEXT
        )
    """)
    conn.commit()
    return conn

def is_safe_path(rel_path: str) -> bool:
    """กรองโฟลเดอร์และชื่อไฟล์ที่อาจมีข้อมูลลับ"""
    parts = rel_path.split(os.sep)
    for part in parts[:-1]:
        if part in BLOCKED_DIRS or part.startswith("."):
            return False
    fname_lower = parts[-1].lower()
    if fname_lower in (DB_FILE, VEC_FILE, LOG_FILE, "local_rag_secure.py", "local_rag_pro.py"):
        return False
    return not any(kw in fname_lower for kw in BLOCKED_KEYWORDS)

def get_file_hash(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def get_embedding(text: str) -> np.ndarray:
    response = client.models.embed_content(model=EMBED_MODEL, contents=text)
    return np.array(response.embeddings[0].values, dtype=np.float32)

def scan_files(base_dir: str) -> dict:
    """สแกนไฟล์ทั้งหมดแบบ Recursive พร้อมผ่านตัวกรองความปลอดภัย"""
    valid_files = {}
    for root, dirs, files in os.walk(base_dir):
        dirs[:] = [d for d in dirs if d not in BLOCKED_DIRS and not d.startswith(".")]
        for f in files:
            if not f.lower().endswith(SUPPORTED_EXTS):
                continue
            full_path = os.path.join(root, f)
            rel_path = os.path.relpath(full_path, base_dir)
            if is_safe_path(rel_path):
                valid_files[rel_path] = full_path
    return valid_files

def sync_index(base_dir: str):
    conn = init_db()
    cursor = conn.cursor()

    existing_hashes = dict(cursor.execute("SELECT DISTINCT rel_path, file_hash FROM chunks").fetchall())
    current_files = scan_files(base_dir)
    needs_rebuild = False

    for old_path in list(existing_hashes.keys()):
        if old_path not in current_files:
            cursor.execute("DELETE FROM chunks WHERE rel_path = ?", (old_path,))
            needs_rebuild = True

    new_records = []
    for rel_path, full_path in current_files.items():
        fhash = get_file_hash(full_path)
        if existing_hashes.get(rel_path) != fhash:
            cursor.execute("DELETE FROM chunks WHERE rel_path = ?", (rel_path,))
            with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
                raw_text = f.read().strip()
            if not raw_text:
                continue
            chunks = [raw_text[i:i+1000] for i in range(0, len(raw_text), 1000)]
            for idx, chunk in enumerate(chunks):
                new_records.append((rel_path, fhash, idx, chunk))
            needs_rebuild = True

    conn.commit()

    if not needs_rebuild and os.path.exists(VEC_FILE):
        rows = cursor.execute("SELECT rel_path, chunk_idx, content FROM chunks ORDER BY id ASC").fetchall()
        vectors = np.load(VEC_FILE)["vectors"]
        conn.close()
        return rows, vectors

    print("กำลังอัปเดตดัชนีเวกเตอร์ (สแกนโฟลเดอร์ย่อย + กรองความปลอดภัย)...")
    for rel_path, fhash, idx, chunk in new_records:
        cursor.execute(
            "INSERT INTO chunks (rel_path, file_hash, chunk_idx, content) VALUES (?, ?, ?, ?)",
            (rel_path, fhash, idx, chunk)
        )
    conn.commit()

    all_rows = cursor.execute("SELECT rel_path, chunk_idx, content FROM chunks ORDER BY id ASC").fetchall()
    conn.close()

    if not all_rows:
        return [], np.array([])

    all_vectors = np.array([get_embedding(r[2]) for r in all_rows], dtype=np.float32)
    np.savez_compressed(VEC_FILE, vectors=all_vectors)
    return all_rows, all_vectors

def semantic_search(query: str, rows: list, vectors: np.ndarray, top_k: int = 4):
    if len(rows) == 0:
        return []
    q_vec = get_embedding(query)
    norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(q_vec)
    scores = np.dot(vectors, q_vec) / np.where(norms == 0, 1e-10, norms)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(rows[i][0], rows[i][1], rows[i][2], float(scores[i])) for i in top_indices]

def write_audit_log(query: str, matches: list, answer: str):
    """บันทึกการค้นหาพร้อม Dual-Timestamp (UTC / BKK) และ SHA-256 Proof"""
    now_utc = datetime.now(timezone.utc)
    now_bkk = now_utc.astimezone(timezone(timedelta(hours=7)))
    sources = [{"path": m[0], "chunk": m[1], "score": round(m[3], 4)} for m in matches]

    payload = {
        "timestamp_utc": now_utc.isoformat(),
        "timestamp_bkk": now_bkk.isoformat(),
        "query": query,
        "matched_sources": sources,
        "answer": answer
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    payload["proof_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return payload["proof_sha256"], payload["timestamp_bkk"]

if __name__ == "__main__":
    rows, vectors = sync_index(".")
    print(f"พร้อมใช้งาน! โหลดข้อมูลปลอดภัยแล้วทั้งหมด {len(rows)} ส่วนข้อมูล")

    while True:
        query = input("\nคำถาม (พิมพ์ exit เพื่อออก): ").strip()
        if query.lower() == "exit":
            break
        if not query:
            continue

        matches = semantic_search(query, rows, vectors, top_k=4)
        if not matches:
            print("ไม่พบไฟล์ข้อมูลที่ตรงเงื่อนไข")
            continue

        context = "\n\n".join(
            [f"[ไฟล์: {m[0]} | ส่วนที่ {m[1]} | ความสอดคล้อง {m[3]:.2f}]\n{m[2]}" for m in matches]
        )

        prompt = f"""ตอบคำถามโดยอ้างอิงจากข้อมูลในเครื่องด้านล่างนี้เท่านั้น หากไม่มีข้อมูลให้ระบุว่าไม่พบ:

{context}

คำถาม: {query}"""

        res = client.models.generate_content(model=CHAT_MODEL, contents=prompt)
        proof_hash, ts_bkk = write_audit_log(query, matches, res.text)

        print("\n--- คำตอบ ---")
        print(res.text)
        print(f"\n[Audit Log] เวลา (ICT): {ts_bkk} | SHA-256: {proof_hash}")
