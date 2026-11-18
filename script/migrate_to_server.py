# script/migrate_to_server.py
import sqlite3
import pickle
import time
from qdrant_client import QdrantClient
from qdrant_client.http import models

SQLITE_PATH = "qdrant_storage/collection/vietnamese_legal_knowledge/storage.sqlite"
SERVER_URL = "http://localhost:6333"
COLLECTION_NAME = "vietnamese_legal_knowledge"
BATCH_SIZE = 500

print(f"Connecting to Qdrant Server at {SERVER_URL} (timeout=120s)...")
client = QdrantClient(url=SERVER_URL, timeout=120.0)

# 1. Kiểm tra hoặc khởi tạo Collection trên Server
if not client.collection_exists(COLLECTION_NAME):
    print("Creating collection on server...")
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            "dense": models.VectorParams(size=768, distance=models.Distance.COSINE, on_disk=True)
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(
                index=models.SparseIndexParams(on_disk=True),
                modifier=models.Modifier.IDF,  # BM25 needs IDF applied by Qdrant at search time
            )
        },
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0)  # Tắt HNSW threshold lúc nạp để chống timeout
    )
    print("Collection created successfully.")
    existing_count = 0
else:
    existing_count = client.count(COLLECTION_NAME).count
    print(f"Collection '{COLLECTION_NAME}' already exists with {existing_count:,} points.")
    # Tắt tạm threshold lúc nạp để chống nghẽn I/O
    try:
        client.update_collection(
            collection_name=COLLECTION_NAME,
            optimizer_config=models.OptimizersConfigDiff(indexing_threshold=0)
        )
    except Exception as e:
        print(f"Warning: could not update optimizer config: {e}")

# 2. Đọc points từ SQLite và đẩy sang Server (tiếp tục từ existing_count)
conn = sqlite3.connect(SQLITE_PATH)
cursor = conn.cursor()
cursor.execute("SELECT count(*) FROM points;")
total_points = cursor.fetchone()[0]
print(f"Total points in SQLite: {total_points:,} | Resuming from: {existing_count:,}")

cursor.execute(f"SELECT point FROM points LIMIT -1 OFFSET {existing_count};")
points_batch = []
count = existing_count
start_time = time.time()

def upsert_with_retry(batch, max_retries=3):
    delay = 1.0
    for attempt in range(max_retries):
        try:
            client.upsert(collection_name=COLLECTION_NAME, points=batch, wait=False)
            return True
        except Exception as err:
            if attempt == max_retries - 1:
                raise err
            time.sleep(delay)
            delay *= 2
    return False

while True:
    rows = cursor.fetchmany(BATCH_SIZE)
    if not rows:
        break

    for (blob,) in rows:
        pt = pickle.loads(blob)
        points_batch.append(pt)

    upsert_with_retry(points_batch)
    count += len(points_batch)
    points_batch.clear()

    if count % 10000 == 0 or count == total_points:
        elapsed = time.time() - start_time
        processed_this_run = count - existing_count
        rate = processed_this_run / elapsed if elapsed > 0 else 0
        print(f"Progress: {count:,}/{total_points:,} points ({rate:.0f} pts/sec)...")

# 3. Bật lại HNSW Indexing Threshold
print("Re-enabling HNSW indexing threshold...")
try:
    client.update_collection(
        collection_name=COLLECTION_NAME,
        optimizer_config=models.OptimizersConfigDiff(indexing_threshold=20000)
    )
except Exception as e:
    print(f"Warning: could not restore indexing threshold: {e}")

# 4. Tạo index cho các trường payload chính
print("Creating payload indexes...")
for field in ["law_id", "article_id", "year", "doc_type", "dept"]:
    try:
        client.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name=field,
            field_schema=models.PayloadSchemaType.KEYWORD
        )
    except Exception:
        pass

print("==================================================================")
print(f"✔ HOÀN TẤT! Đã đồng bộ toàn bộ {count:,} points lên Qdrant Server.")
print("✔ Hãy mở trình duyệt: http://localhost:6333/dashboard để xem dữ liệu.")
print("==================================================================")
