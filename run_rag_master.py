import os
import json
import sqlite3
import hashlib
from datetime import datetime, timezone, timedelta
import numpy as np

KEY_VAULT_FILE = ".gemini_key.vault"
EMBED_MODEL = "text-embedding-004"
CHAT_MODEL = "gemini-2.5-flash"
DB_FILE = "rag_metadata.db"
VEC_FILE = "rag_vectors.npz"
LOG_FILE = "rag_audit_log.jsonl"

SUPPORTED_EXTS = (".txt", ".md", ".json", ".csv", ".py")
BLOCKED_KEYWORDS = ("secret", "key", "token", "password", "vault", "credential", "private", ".env")
BLOCKED_DIRS = (".git", "__pycache__", "node_modules", "venv", ".venv", "NT2026_Key_Vault")

def get_api_key() -> str:
    for source in [os.environ.get("GEMINI_API_KEY", ""), open(KEY_VAULT_FILE).read() if os.path.exists(KEY_VAULT_FILE) else ""]:
        k = source.strip()
        if k.startswith("AIzaSy") and k.isascii() and len(k) > 20:
            return k
    return ""

API_KEY = get_api_key()
USE_CLOUD_AI = bool(API_KEY)
client = None

if USE_CLOUD_AI:
    from google import genai
    client = genai.Client(api_key=API_KEY)

def init_db():
    conn = sqlite3.connect(DB_FILE)
    conn.execute("CREATE TABLE IF NOT EXISTS chunks (id INTEGER PRIMARY KEY AUTOINCREMENT, rel_path TEXT, file_hash TEXT, chunk_idx INTEGER, content TEXT)")
    conn.commit()
    return conn

def is_safe_path(rel_path: str) -> bool:
    parts = rel_path.split(os.sep)
    if any(p in BLOCKED_DIRS or p.startswith(".") for p in parts[:-1]):
        return False
    fname = parts[-1].lower()
    if fname in (DB_FILE, VEC_FILE, LOG_FILE, KEY_VAULT_FILE, "run_rag_master.py", "local_rag_secure.py", "local_rag_pro.py"):
        return False
    return not any(kw in fname for kw in BLOCKED_KEYWORDS)

def get_file_hash(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def get_embedding(text: str) -> np.ndarray:
    if USE_CLOUD_AI and client:
        res = client.models.embed_content(model=EMBED_MODEL, contents=text)
        return np.array(res.embeddings[0].values, dtype=np.float32)
    # โหมดออฟไลน์ในเครื่อง: สร้างเวกเตอร์คุณลักษณะ 256 มิติ (ไม่ส่งข้อมูลออกนอกเครื่อง)
    vec = np.zeros(256, dtype=np.float32)
    for word in text.lower().split():
        idx = int(hashlib.sha256(word.encode("utf-8")).hexdigest()[:4], 16) % 256
        vec[idx] += 1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec

def scan_files(base_dir: str) -> dict:
    valid_files = {}
    for root, dirs, files in os.walk(base_dir):
        dirs[:] = [d for d in dirs if d not in BLOCKED_DIRS and not d.startswith(".")]
        for f in files:
            if f.lower().endswith(SUPPORTED_EXTS):
                full_path = os.path.join(root, f)
                rel_path = os.path.relpath(full_path, base_dir)
                if is_safe_path(rel_path):
                    valid_files[rel_path] = full_path
    return valid_files

def sync_index(base_dir: str):
    conn = init_db()
    cursor = conn.cursor()
    existing = dict(cursor.execute("SELECT DISTINCT rel_path, file_hash FROM chunks").fetchall())
    current = scan_files(base_dir)
    rebuild = False

    for old in list(existing.keys()):
        if old not in current:
            cursor.execute("DELETE FROM chunks WHERE rel_path = ?", (old,))
            rebuild = True

    for rel, full in current.items():
        fhash = get_file_hash(full)
        if existing.get(rel) != fhash:
            cursor.execute("DELETE FROM chunks WHERE rel_path = ?", (rel,))
            with open(full, "r", encoding="utf-8", errors="ignore") as f:
                raw = f.read().strip()
            if raw:
                for idx, chunk in enumerate([raw[i:i+1000] for i in range(0, len(raw), 1000)]):
                    cursor.execute("INSERT INTO chunks (rel_path, file_hash, chunk_idx, content) VALUES (?, ?, ?, ?)", (rel, fhash, idx, chunk))
            rebuild = True
    conn.commit()

    if not rebuild and os.path.exists(VEC_FILE):
        rows = cursor.execute("SELECT rel_path, chunk_idx, content FROM chunks ORDER BY id ASC").fetchall()
        vectors = np.load(VEC_FILE)["vectors"]
        conn.close()
        return rows, vectors

    rows = cursor.execute("SELECT rel_path, chunk_idx, content FROM chunks ORDER BY id ASC").fetchall()
    conn.close()
    if not rows:
        return [], np.array([])

    vectors = np.array([get_embedding(r[2]) for r in rows], dtype=np.float32)
    np.savez_compressed(VEC_FILE, vectors=vectors)
    return rows, vectors

def search_docs(query: str, rows: list, vectors: np.ndarray, top_k: int = 4):
    if not rows:
        return []
    q_vec = get_embedding(query)
    norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(q_vec)
    scores = np.dot(vectors, q_vec) / np.where(norms == 0, 1e-10, norms)
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [(rows[i][0], rows[i][1], rows[i][2], float(scores[i])) for i in top_idx if scores[i] > 0]

def write_log(query: str, matches: list, answer: str):
    now_utc = datetime.now(timezone.utc)
    now_bkk = now_utc.astimezone(timezone(timedelta(hours=7)))
    payload = {
        "timestamp_utc": now_utc.isoformat(),
        "timestamp_bkk": now_bkk.isoformat(),
        "mode": "CLOUD_AI" if USE_CLOUD_AI else "LOCAL_OFFLINE",
        "query": query,
        "sources": [{"path": m[0], "chunk": m[1], "score": round(m[3], 4)} for m in matches],
        "answer": answer
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    payload["proof_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return payload["proof_sha256"], payload["timestamp_bkk"]

if __name__ == "__main__":
    mode_label = "เชื่อมต่อ Google AI Studio (Cloud AI)" if USE_CLOUD_AI else "ออฟไลน์ในเครื่อง 100% (Zero-Leakage Local)"
    rows, vectors = sync_index(".")
    print(f"\n[ระบบพร้อมทำงานทันที] โหมด: {mode_label}")
    print(f"โหลดข้อมูลที่ผ่านการกรองแล้ว: {len(rows)} ส่วนข้อมูล")
    print("คำสั่งพิเศษ: พิมพ์ 'setkey' เพื่อใส่ API Key ภายหลัง | พิมพ์ 'exit' เพื่อออก")

    while True:
        q = input("\nคำถามค้นหา: ").strip()
        if q.lower() == "exit":
            break
        if q.lower() == "setkey":
            k = input("วางรหัส AIzaSy... ของคุณ: ").strip()
            if k.startswith("AIzaSy") and k.isascii():
                with open(KEY_VAULT_FILE, "w") as f: f.write(k)
                os.chmod(KEY_VAULT_FILE, 0o600)
                print("[OK] บันทึกคีย์สำเร็จ! กรุณารันโปรแกรมใหม่อีกครั้งเพื่อเปิดใช้ Cloud AI")
            else:
                print("[!] รูปแบบคีย์ไม่ถูกต้อง")
            continue
        if not q:
            continue

        matches = search_docs(q, rows, vectors)
        if not matches:
            print("ไม่พบข้อมูลที่ตรงกับคำค้นหาในไฟล์ปัจจุบัน")
            continue

        context = "\n\n".join([f"[ไฟล์: {m[0]} | ส่วนที่ {m[1]} | คะแนน {m[3]:.2f}]\n{m[2]}" for m in matches])
        if USE_CLOUD_AI and client:
            res = client.models.generate_content(model=CHAT_MODEL, contents=f"ตอบคำถามจากข้อมูลนี้เท่านั้น:\n{context}\n\nคำถาม: {q}")
            ans = res.text
        else:
            ans = f"พบเนื้อหาที่เกี่ยวข้องจากไฟล์ในเครื่อง:\n{context}"

        proof, ts = write_log(q, matches, ans)
        print("\n--- ผลลัพธ์ ---")
        print(ans)
        print(f"\n[Audit Log] เวลา (ICT): {ts} | SHA-256: {proof}")
