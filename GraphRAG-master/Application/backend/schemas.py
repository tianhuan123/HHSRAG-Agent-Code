from pydantic import BaseModel, Field
from typing import Any, Dict, List, Optional


class QueryRequest(BaseModel):
    question: str
    top_k: int = 10
    enable_routeb: bool = True
    enable_qsds: bool = True


class ApplicationEvidenceItem(BaseModel):
    id: str = ""
    rank: int = 0
    source_view: str = ""
    source_views: List[str] = Field(default_factory=list)
    record_type: str = ""

    chunk_key: str = ""
    page_key: str = ""
    entity: str = ""
    title: str = ""

    score: float = 0.0
    text: str = ""
    preview: str = ""

    contains_support: bool = False
    contains_answer: bool = False
    is_dynamic: bool = False

    reasoning: Dict[str, Any] = Field(default_factory=dict)
    dynamic_meta: Dict[str, Any] = Field(default_factory=dict)
    raw_meta: Dict[str, Any] = Field(default_factory=dict)


class ApplicationPathItem(BaseModel):
    path_id: str = ""
    rank: int = 0
    source: str = ""
    path_type: str = ""

    seed_entities: List[str] = Field(default_factory=list)
    theme_ids: List[str] = Field(default_factory=list)
    micro_ids: List[str] = Field(default_factory=list)
    chunk_key: str = ""

    score: float = 0.0
    focus_coverage: float = 0.0
    relation_hit_score: float = 0.0
    bridge_hit_score: float = 0.0

    preview: str = ""
    path_nodes: List[str] = Field(default_factory=list)
    raw_path: Dict[str, Any] = Field(default_factory=dict)


class QueryResponse(BaseModel):
    schema_version: str = "hhsrag.application.v1"

    query: str = ""
    answer: str = ""
    pred_answer: str = ""

    route: str = ""
    subject: str = ""
    qtype: str = ""

    structure_score: float | str = "N/A"
    latency: str = "N/A"

    evidence: List[ApplicationEvidenceItem] = Field(default_factory=list)
    path: List[ApplicationPathItem] = Field(default_factory=list)
    subgraph: Dict[str, Any] = Field(default_factory=dict)

    dynamic: Dict[str, Any] = Field(default_factory=dict)
    debug: Dict[str, Any] = Field(default_factory=dict)
    summary: Dict[str, Any] = Field(default_factory=dict)


class ConfigRequest(BaseModel):
    embedding_model: Optional[str] = None
    embedding_dim: Optional[int] = None
    api_base: Optional[str] = None
    api_key: Optional[str] = None
    llm_model: Optional[str] = None
    top_k: Optional[int] = None
    enable_routeb: Optional[bool] = None
    enable_qsds: Optional[bool] = None
    upload_dir: Optional[str] = None
    index_dir: Optional[str] = None
    log_dir: Optional[str] = None


class StatusResponse(BaseModel):
    document_count: int = 0
    chunk_count: int = 0
    entity_count: int = 0
    micro_hyperedge_count: int = 0
    theme_hyperedge_count: int = 0
    embedding_dim: int = 384
    index_status: str = "未构建"
    build_logs: List[str] = Field(default_factory=list)