from typing import List, Optional
from pydantic import BaseModel, Field

class LawMetadata(BaseModel):
    title: str
    law_id_in_year: str = ""
    year: int = 0
    doc_dept: str = ""
    doc_type: str = ""
    dept: List[str] = Field(default_factory=list)
    num_dept: int = 0

class RawChunk(BaseModel):
    law_title: str
    article_id: str
    article_title: str
    clause_id: int
    point_id: int
    sentence_id: int
    content: str
    content_length: int

class EnrichedChunk(BaseModel):
    point_uuid: str
    law_id: str
    article_id: str
    article_title: str
    clause_id: int
    point_id: int
    point_label: Optional[str] = None       # Nhãn điểm pháp lý thực tế
    sentence_id: int
    year: int
    doc_type: str
    dept: List[str]
    chunk_content: str
    enriched_text: str

class CheckpointState(BaseModel):
    # Offset (số row CSV đã được Qdrant xác nhận) – dùng để resume an toàn
    last_processed_index: int = 0
    total_processed: int = 0
    total_chunks: int = 0
    is_completed: bool = False
    # Hash của manifest (corpus file + embedding config) để phát hiện khi
    # corpus hoặc config thay đổi giữa các lần resume
    manifest_fingerprint: str = ""
    last_updated: str = ""