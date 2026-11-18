import ast
import csv
import hashlib
import logging
import re
import uuid
from typing import Dict, Generator, List, Optional
from src.ingestion.schemas import EnrichedChunk, LawMetadata

logger = logging.getLogger(__name__)

UUID_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")  # UUID DNS namespace gốc

# Trích xuất nhãn Điểm (a, b, c...) ở đầu chunk
_POINT_LABEL_RE = re.compile(
    r"^\s*(?:khoản\s+\d+\s*[.)]\s*)?điểm\s+([^\W\d_])\s*[).:]",
    flags=re.IGNORECASE | re.UNICODE,
)

def parse_dept_list(raw_dept: str) -> List[str]:
    """Safely parse department list from legend csv."""
    raw = (raw_dept or "").strip()
    if not raw:
        return []
    if raw.startswith("[") and raw.endswith("]"):
        try:
            res = ast.literal_eval(raw)
            if isinstance(res, list):
                return [str(x).strip() for x in res if x]
        except Exception:
            cleaned = raw.strip("[]'\" ").split(",")
            return [x.strip(" '\"") for x in cleaned if x.strip(" '\"")]
    return [raw]

def load_legend_metadata(legend_csv_path: str) -> Dict[str, LawMetadata]:
    """Load metadata mapping from legal_corpus_legend.csv."""
    legend_map: Dict[str, LawMetadata] = {}
    try:
        with open(legend_csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                title = row.get("title", "").strip()
                if not title:
                    continue
                year_raw = row.get("year", "0").strip()
                year = int(year_raw) if year_raw.isdigit() else 0
                dept_list = parse_dept_list(row.get("dept", ""))
                num_dept_raw = row.get("num_dept", "0").strip()
                num_dept = int(num_dept_raw) if num_dept_raw.isdigit() else len(dept_list)

                legend_map[title] = LawMetadata(
                    title=title,
                    law_id_in_year=row.get("law_id_in_year", "").strip(),
                    year=year,
                    doc_dept=row.get("doc_dept", "").strip(),
                    doc_type=row.get("doc_type", "").strip(),
                    dept=dept_list,
                    num_dept=num_dept,
                )
        logger.info(f"Loaded {len(legend_map)} law metadata entries from {legend_csv_path}")
    except Exception as e:
        logger.error(f"Failed to load legend metadata: {e}")
        raise
    return legend_map

def parse_point_label(content: str) -> Optional[str]:
    """Trích xuất nhãn Điểm pháp lý (a/b/c...) từ nội dung chunk."""
    match = _POINT_LABEL_RE.match(content or "")
    return match.group(1).lower() if match else None

def generate_chunk_uuid(
    law_id: str,
    article_id: str,
    clause_id: int,
    point_id: int,
    sentence_id: int,
    content: str,
) -> str:
    """Tạo UUIDv5 ổn định dựa trên định danh phân cấp luật kết hợp hash nội dung chunk để tránh trùng và độc lập thứ tự dòng."""
    content_hash = hashlib.md5((content or "").strip().encode("utf-8")).hexdigest()[:8]
    unique_key = f"{law_id}::{article_id}::{clause_id}::{point_id}::{sentence_id}::{content_hash}"
    return str(uuid.uuid5(UUID_NAMESPACE, unique_key))

def build_enriched_text(
    law_id: str,
    meta: Optional[LawMetadata],
    article_title: str,
    clause_id: int,
    point_label: Optional[str],  # Nhãn Điểm pháp lý ('a','b','c'...)
    content: str,
) -> str:
    """Inject hierarchical legal headers into chunk content for contextual embedding."""
    headers = [f"Văn bản: {law_id}"]
    if meta:
        if meta.year > 0:
            headers.append(f"Năm: {meta.year}")
        if meta.doc_type:
            headers.append(f"Loại: {meta.doc_type}")
        if meta.dept:
            headers.append(f"Cơ quan: {', '.join(meta.dept)}")

    context_header = " | ".join(headers)
    clean_article_title = (article_title or "").strip()
    clean_content = (content or "").strip()

    loc_parts = []
    if clause_id > 0:
        loc_parts.append(f"Khoản {clause_id}")
    if point_label:
        loc_parts.append(f"Điểm {point_label}")
    loc_header = f"[{' - '.join(loc_parts)}]" if loc_parts else ""

    parts = [f"[{context_header}]"]
    if clean_article_title:
        parts.append(f"[{clean_article_title}]")
    if loc_header:
        parts.append(loc_header)
    parts.append(clean_content)

    return " ".join(parts)

def stream_enriched_chunks(
    corpus_csv_path: str,
    legend_map: Dict[str, LawMetadata],
    start_offset: int = 0,
    limit: Optional[int] = None,
) -> Generator[EnrichedChunk, None, None]:
    """Stream enriched chunks lazily from CSV without loading full file into memory."""
    with open(corpus_csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        yielded_count = 0

        for row_idx, row in enumerate(reader):
            if row_idx < start_offset:
                continue
            if limit is not None and yielded_count >= limit:
                break

            law_id = row.get("law_title", "").strip()
            article_id = str(row.get("article_id", "")).strip()
            article_title = row.get("article_title", "").strip()
            clause_id = int(row.get("clause_id", 0)) if str(row.get("clause_id", "")).isdigit() else 0
            point_id = int(row.get("point_id", 0)) if str(row.get("point_id", "")).isdigit() else 0
            sentence_id = int(row.get("sentence_id", 0)) if str(row.get("sentence_id", "")).isdigit() else 0
            content = row.get("content", "").strip()

            point_label = parse_point_label(content)    # Nhãn Điểm pháp lý thực tế

            meta = legend_map.get(law_id)
            point_uuid = generate_chunk_uuid(
                law_id, article_id, clause_id, point_id, sentence_id, content
            )
            enriched_text = build_enriched_text(
                law_id, meta, article_title, clause_id, point_label, content
            )

            yield EnrichedChunk(
                point_uuid=point_uuid,
                law_id=law_id,
                article_id=article_id,
                article_title=article_title,
                clause_id=clause_id,
                point_id=point_id,          
                point_label=point_label,     # Nhãn pháp lý thực tế (a/b/c/...) hoặc None
                sentence_id=sentence_id,
                year=meta.year if meta else 0,
                doc_type=meta.doc_type if meta else "",
                dept=meta.dept if meta else [],
                chunk_content=content,
                enriched_text=enriched_text,
            )
            yielded_count += 1