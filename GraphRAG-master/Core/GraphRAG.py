# GraphRAG.py
"""
已整合 MVCL（多视图对比学习）改动的 GraphRAG orchestrator。
主要改动点见文件顶部注释与方法内注释。
"""
import asyncio
import inspect
import re
import time
from typing import Union, Any, Dict, List, Optional, Set, Tuple

import numpy as np
import tiktoken
import torch
from colorama import Fore, Style
from pydantic import BaseModel, model_validator
from pyfiglet import Figlet

from Core.Common.structural_counterfactual import verify_bridge
from Core.Chunk.DocChunk import DocChunk
from Core.Common.ContextMixin import ContextMixin
from Core.Common.Logger import logger
from Core.Common.TimeStatistic import TimeStatistic
from Core.Community.ClusterFactory import get_community
from Core.Graph import get_graph
from Core.HyperGraph.hhgcl_trainer import HHGCLTrainer, HHGCLConfig
from Core.HyperGraph.hypergraph_builder import HyperGraphBuilder
from Core.Hyperbolic.hyperbolic_ops import expmap0
from Core.Index import get_index, get_index_config
from Core.Query import get_query
from Core.Schema.RetrieverContext import RetrieverContext
from Core.Storage.NameSpace import Workspace
from Core.Storage.PickleBlobStorage import PickleBlobStorage

# ===== D-PROFILE: optional system-overhead profiler =====
try:
    from Core.Evaluation.DynamicBench.system_overhead_profiler import SystemOverheadProfiler
except Exception:  # pragma: no cover
    SystemOverheadProfiler = None

_YEAR_RE = re.compile(r"^(18|19|20)\d{2}$")
_NUM_RE = re.compile(r"^\d+([.,]\d+)?$")
_UPPER_ABBR_RE = re.compile(r"^[A-Z]{2,}$")
_MONTH_RE = re.compile(
    r"^\d{1,2}\s+(january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{4}$",
    re.IGNORECASE,
)

_SHORT_CAP_RE = re.compile(r"^[A-Z][a-z]{2,5}$")

_NATIONALITY_STOPWORDS = {
    "irish", "dutch", "dutchamerican", "english", "british",
    "american", "australian", "canadian", "french", "german",
}

_GENERIC_ENTITY_STOPWORDS = {
    "english", "american", "australian", "british",
    "china", "india", "france", "germany",
    "united states", "united kingdom",
    "government", "history", "country",
    "city", "state", "province",
    "company", "organization",
    "man", "woman", "person", "people",
    "year", "century"
}


class GraphRAG(ContextMixin, BaseModel):
    """
    表示基于图的检索增强生成（RAG）系统的类。
    该类整合了图构建、数据分块、索引建立、查询等功能，用于实现 RAG 系统。
    """

    def __init__(self, config):
        """
        初始化 GraphRAG 实例。config 必须包含你项目所需字段。
        """
        super().__init__(config=config)
        self._querier = None
        self.entity_to_chunk_keys = {}
        self.chunk_entities = {}
        self.hhs_train_history = []
        self.hhs_depth_metadata = {}
        self.hhs_macro_metadata = []
        self.hhs_node_depth = {}

        # ===== Route B =====
        self._hhs_hg_data = None

        self.hhs_chunk_to_micro_he_ids = {}
        self.hhs_micro_he_to_chunks = {}
        self.hhs_entity_to_micro_he_ids = {}

        self.hhs_theme_hyperedges = {}
        self.hhs_theme_to_chunks = {}
        self.hhs_chunk_to_theme_ids = {}

        self.hhs_chunk_to_entities = {}

        # ===== D-HHSRAG dynamic runtime state =====
        # 这些字段只服务于增量更新，不改变原 Static HHS-RAG 的离线构建主链。
        self.dhhs_dynamic_update_history = []
        self.dhhs_dynamic_chunk_versions = {}
        self.dhhs_dynamic_entity_versions = {}
        self.dhhs_dynamic_index_stats = {
            "num_updates": 0,
            "num_dynamic_chunks": 0,
            "num_dynamic_entities": 0,
            "last_update_id": "",
            "last_index_update_mode": "none",
        }
        self._dhhs_dynamic_counter = 0

        # ===== D-HHSRAG SCV runtime state =====
        self.dhhs_scv_records = {}
        self.dhhs_scv_stats = {
            "num_scv_checked": 0,
            "num_valid_bridge": 0,
            "num_pseudo_bridge": 0,
            "num_conflict_path": 0,
            "last_update_id": "",
        }
        self.dhhs_scv_explanations = []

        self.dhhs_dynamic_evidence_filter = {}
        self.dhhs_dynamic_evidence_filter_stats = {
            "num_records": 0,
            "num_filtered": 0,
            "num_downweighted": 0,
            "last_update_id": "",
        }

        # ===== D-NEW-3 Branch-Consistent Hyperedge Refinement state =====
        self.dhhs_branch_refinement_records = {}
        self.dhhs_branch_refinement_stats = {
            "num_checked": 0,
            "num_refined": 0,
            "num_branch_drift": 0,
            "avg_branch_consistency_score": 0.0,
            "last_update_id": "",
        }


        # ===== D-NEW-4 Dynamic Structural Annotation state =====
        self.dhhs_dynamic_structural_annotations = {}
        self.dhhs_dynamic_structural_annotation_stats = {
            "num_updates": 0,
            "num_annotations": 0,
            "last_update_id": "",
            "last_annotation_count": 0,
        }

        # ===== D-PROFILE system overhead profiling state =====
        # Shared by static HHS-RAG evaluation and DynamicBench.
        self.system_overhead_profiler = SystemOverheadProfiler() if SystemOverheadProfiler is not None else None
        self.hhs_system_overhead_profile = {}

    def _normalize_entity(self, e: str) -> str:
        e = (e or "").strip()
        e = re.sub(r"\s+", " ", e)
        return e

    def _is_bad_entity(self, e: str) -> bool:
        if not e:
            return True

        e = e.strip()
        el = e.lower()

        # 太短
        if len(e) < 2:
            return True

        # 年份
        if _YEAR_RE.fullmatch(e):
            return True

        # 完整日期，如 19 October 1882
        if _MONTH_RE.fullmatch(e):
            return True

        # 数字
        if _NUM_RE.fullmatch(e):
            return True

        # 全大写缩写
        if _UPPER_ABBR_RE.fullmatch(e):
            return True

        # 泛实体
        if el in _GENERIC_ENTITY_STOPWORDS:
            return True

        # 国籍 / 族裔
        if el in _NATIONALITY_STOPWORDS:
            return True

        # 太多数字
        digit_ratio = sum(c.isdigit() for c in e) / max(len(e), 1)
        if digit_ratio > 0.5:
            return True

        # 过短且像普通首字母大写词，例如 Cecil / Gerry / Black
        # 但保留多词实体
        if " " not in e and _SHORT_CAP_RE.fullmatch(e):
            return True

        return False

    @model_validator(mode="before")
    def welcome_message(cls, values):
        """
        在验证模型之前显示欢迎信息。
        """
        f = Figlet(font='big')
        logo = f.renderText('DIGIMON')
        print(f"{Fore.GREEN}{'#' * 100}{Style.RESET_ALL}")
        print(f"{Fore.MAGENTA}{logo}{Style.RESET_ALL}")
        text = [
            "Welcome to DIGIMON: Deep Analysis of Graph-Based RAG Systems.",
            "",
            "Unlock advanced insights with our comprehensive tool for evaluating and optimizing RAG models.",
            "",
            "You can freely combine any graph-based RAG algorithms you desire. We hope this will be helpful to you!"
        ]

        def print_box(text_lines, border_color=Fore.BLUE, text_color=Fore.CYAN):
            max_length = max(len(line) for line in text_lines)
            border = f"{border_color}╔{'═' * (max_length + 2)}╗{Style.RESET_ALL}"
            print(border)
            for line in text_lines:
                print(
                    f"{border_color}║{Style.RESET_ALL} {text_color}{line.ljust(max_length)} {border_color}║{Style.RESET_ALL}")
            border = f"{border_color}╚{'═' * (max_length + 2)}╝{Style.RESET_ALL}"
            print(border)

        print_box(text)
        print(f"{Fore.GREEN}{'#' * 100}{Style.RESET_ALL}")
        return values

    @model_validator(mode="after")
    def _update_context(cls, data):
        """
        在验证模型之后更新上下文信息。
        这里会：
          - 初始化编码器（tiktoken）用于 token 操作
          - 注册工作空间与图、分块、检索上下文等
          - 统一检测 device（cuda/cpu）并尽量传递给 get_graph（若支持）
        """
        # 统一 device
        cls.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"[GraphRAG] Using device: {cls.device}")

        # 编码器（用于截断/统计 token）
        cls.ENCODER = tiktoken.encoding_for_model(data.config.token_model)

        # 工作空间与图
        cls.workspace = Workspace(data.config.working_dir, data.config.index_name)

        # 尝试把 device 传给 get_graph，如果 get_graph 不接受 device，则降级不传
        try:
            cls.graph = get_graph(data.config, llm=data.llm, encoder=cls.ENCODER, device=cls.device)
        except TypeError:
            # 兼容旧接口
            cls.graph = get_graph(data.config, llm=data.llm, encoder=cls.ENCODER)

        # DocChunk 实例
        cls.doc_chunk = DocChunk(data.config.chunk, cls.ENCODER, data.workspace.make_for("chunk_storage"))
        cls.time_manager = TimeStatistic()
        cls.retriever_context = RetrieverContext()
        # 初始化 / 注册各种存储命名空间
        data = cls._init_storage_namespace(data)
        data = cls._register_vdbs(data)
        data = cls._register_community(data)
        data = cls._register_e2r_r2c_matrix(data)
        data = cls._register_retriever_context(data)
        return data

    @classmethod
    def _init_storage_namespace(cls, data):
        """
        初始化存储命名空间。
        """
        data.graph.namespace = data.workspace.make_for("graph_storage")
        if data.config.use_entities_vdb:
            data.entities_vdb_namespace = data.workspace.make_for("entities_vdb")
        if data.config.use_relations_vdb:
            data.relations_vdb_namespace = data.workspace.make_for("relations_vdb")
        if data.config.use_subgraphs_vdb:
            data.subgraphs_vdb_namespace = data.workspace.make_for("subgraphs_vdb")
        if data.config.graph.use_community:
            data.community_namespace = data.workspace.make_for("community_storage")
        if data.config.use_entity_link_chunk:
            data.e2r_namespace = data.workspace.make_for("map_e2r")
            data.r2c_namespace = data.workspace.make_for("map_r2c")
        return data

    @classmethod
    def _register_vdbs(cls, data):
        """
        注册向量数据库（实体/关系/子图）。
        """
        if data.config.use_entities_vdb:
            cls.entities_vdb = get_index(
                get_index_config(data.config, persist_path=data.entities_vdb_namespace.get_save_path()))
            data.entities_vdb = cls.entities_vdb
        if data.config.use_relations_vdb:
            cls.relations_vdb = get_index(
                get_index_config(data.config, persist_path=data.relations_vdb_namespace.get_save_path()))
            data.relations_vdb = cls.relations_vdb
        if data.config.use_subgraphs_vdb:
            cls.subgraphs_vdb = get_index(
                get_index_config(data.config, persist_path=data.subgraphs_vdb_namespace.get_save_path()))
            data.subgraphs_vdb = cls.subgraphs_vdb
        return data

    @classmethod
    def _register_community(cls, data):
        """
        注册社区（若启用）。
        """
        if data.config.graph.use_community:
            cls.community = get_community(
                data.config.graph.graph_cluster_algorithm,
                enforce_sub_communities=data.config.graph.enforce_sub_communities,
                llm=data.llm,
                namespace=data.community_namespace
            )
        return data

    @classmethod
    def _register_e2r_r2c_matrix(cls, data):
        """
        注册实体->关系 与 关系->chunks 的映射存储（PickleBlobStorage）。
        对于树图 (tree_graph) 会跳过（不支持）。
        """
        if data.config.graph.graph_type == "tree_graph":
            logger.warning(
                "Tree graph is not supported for entity-link-chunk mapping. Skipping entity-link-chunk mapping.")
            data.config.use_entity_link_chunk = False
            return data
        if data.config.use_entity_link_chunk:
            cls.entities_to_relationships = PickleBlobStorage(namespace=data.e2r_namespace, config=None)
            cls.relationships_to_chunks = PickleBlobStorage(namespace=data.r2c_namespace, config=None)
        return data

    @classmethod
    def _register_retriever_context(cls, data):
        """
        注册在 retriever 中需要的上下文（图、chunk、llm、vdb 等）。
        """
        cls._retriever_context = {
            "config": True,
            "graph": True,
            "doc_chunk": True,
            "llm": True,
            "entities_vdb": data.config.use_entities_vdb,
            "relations_vdb": data.config.use_relations_vdb,
            "subgraphs_vdb": data.config.use_subgraphs_vdb,
            "community": data.config.graph.use_community,
            "relationships_to_chunks": data.config.use_entity_link_chunk,
            "entities_to_relationships": data.config.use_entity_link_chunk,
            # "entity_to_chunk_keys": getattr(data.config.graph, "hhs_auto_train", False),
            "entity_to_chunk_keys": (data.config.retriever.query_type == "hhs_query") or (
                    data.config.graph.graph_type == "hhs_graph"),
        }
        return data

    async def _build_retriever_context(self):
        """为后续的检索器调用构建检索器上下文。
            此方法根据 `_retriever_context` 中设置的配置，将必要的上下文注册到检索器中。
            """
        logger.info("Building retriever context for the current execution")
        try:
            for context_name, use_context in self._retriever_context.items():
                if not use_context:
                    continue

                if context_name == "config":
                    config_value = self.config.retriever
                elif context_name == "entity_to_chunk_keys":
                    config_value = getattr(self, "entity_to_chunk_keys", {})
                else:
                    config_value = getattr(self, context_name, None)

                self.retriever_context.register_context(context_name, config_value)
            # 兜底：确保关键上下文存在（避免 Query 初始化时提示 missing）
            self.retriever_context.register_context("doc_chunk", getattr(self, "doc_chunk", None))
            self.retriever_context.register_context("llm", getattr(self, "llm", None))
            self.retriever_context.register_context("graph", getattr(self, "graph", None))
            self.retriever_context.register_context("entities_vdb", getattr(self, "entities_vdb", None))
            self.retriever_context.register_context("entity_to_chunk_keys", getattr(self, "entity_to_chunk_keys", {}))

            # ===== Route A =====
            self.retriever_context.register_context("hhs_train_history", getattr(self, "hhs_train_history", []))
            self.retriever_context.register_context("hhs_depth_metadata", getattr(self, "hhs_depth_metadata", {}))
            self.retriever_context.register_context("hhs_macro_metadata", getattr(self, "hhs_macro_metadata", []))
            self.retriever_context.register_context("hhs_node_depth", getattr(self, "hhs_node_depth", {}))

            # ===== Route B =====
            self.retriever_context.register_context("hhs_chunk_to_micro_he_ids",
                                                    getattr(self, "hhs_chunk_to_micro_he_ids", {}))
            self.retriever_context.register_context("hhs_micro_he_to_chunks",
                                                    getattr(self, "hhs_micro_he_to_chunks", {}))
            self.retriever_context.register_context("hhs_entity_to_micro_he_ids",
                                                    getattr(self, "hhs_entity_to_micro_he_ids", {}))
            self.retriever_context.register_context("hhs_theme_hyperedges", getattr(self, "hhs_theme_hyperedges", {}))
            self.retriever_context.register_context("hhs_theme_to_chunks", getattr(self, "hhs_theme_to_chunks", {}))
            self.retriever_context.register_context("hhs_chunk_to_theme_ids",
                                                    getattr(self, "hhs_chunk_to_theme_ids", {}))
            self.retriever_context.register_context("hhs_chunk_to_entities", getattr(self, "hhs_chunk_to_entities", {}))

            # ===== D-HHSRAG dynamic contexts =====
            self.retriever_context.register_context("dhhs_dynamic_update_history", getattr(self, "dhhs_dynamic_update_history", []))
            self.retriever_context.register_context("dhhs_dynamic_chunk_versions", getattr(self, "dhhs_dynamic_chunk_versions", {}))
            self.retriever_context.register_context("dhhs_dynamic_entity_versions", getattr(self, "dhhs_dynamic_entity_versions", {}))
            self.retriever_context.register_context("dhhs_dynamic_index_stats", getattr(self, "dhhs_dynamic_index_stats", {}))

            logger.info(
                f"[RouteB][GraphRAG] retriever_context registered "
                f"hhs_chunk_to_micro_he_ids={len(getattr(self, 'hhs_chunk_to_micro_he_ids', {}))} "
                f"hhs_micro_he_to_chunks={len(getattr(self, 'hhs_micro_he_to_chunks', {}))} "
                f"hhs_entity_to_micro_he_ids={len(getattr(self, 'hhs_entity_to_micro_he_ids', {}))} "
                f"hhs_theme_hyperedges={len(getattr(self, 'hhs_theme_hyperedges', {}))} "
                f"hhs_theme_to_chunks={len(getattr(self, 'hhs_theme_to_chunks', {}))} "
                f"hhs_chunk_to_theme_ids={len(getattr(self, 'hhs_chunk_to_theme_ids', {}))} "
                f"hhs_chunk_to_entities={len(getattr(self, 'hhs_chunk_to_entities', {}))}"
            )
            # =====_querier=====
            self._querier = get_query(
                self.config.retriever.query_type,
                self.config.query,
                self.retriever_context,
                self.graph,
            )
            logger.info(
                f"[RouteB][GraphRAG] querier ready "
                f"query_type={self.config.retriever.query_type} "
                f"querier_cls={type(self._querier).__name__}"
            )
        except Exception as e:
            logger.error(f"Failed to build retriever context: {e}")
            raise

    async def build_e2r_r2c_maps(self, force=False):
        """
        构建实体到关系、关系到分块的映射。
        """
        logger.info("Starting build two maps: 1️⃣ entity <-> relationship; 2️⃣ relationship <-> chunks ")
        if not await self.entities_to_relationships.load(force):
            await self.entities_to_relationships.set(await self.graph.get_entities_to_relationships_map(False))
            await self.entities_to_relationships.persist()
        if not await self.relationships_to_chunks.load(force):
            await self.relationships_to_chunks.set(await self.graph.get_relationships_to_chunks_map(self.doc_chunk))
            await self.relationships_to_chunks.persist()
        logger.info("✅ Finished building the two maps ")

    def _update_costs_info(self, stage_str: str):
        """
        更新成本信息并记录日志。
        """
        last_cost = self.llm.get_last_stage_cost()
        logger.info(
            f"{stage_str} stage cost: Total prompt token: {last_cost.total_prompt_tokens}, Total completion token: {last_cost.total_completion_tokens}, Total cost: {last_cost.total_cost}")
        last_stage_time = self.time_manager.stop_last_stage()
        logger.info(f"{stage_str} time(s): {last_stage_time:.2f}")

    async def insert(self, docs: Union[str, list[Any]]):
        """
        主函数，协调 Graph RAG 管道的第一步（chunk -> build_graph -> index -> augment -> community）。
        重要改动：
          - 在图构建完成后遵循 config.graph.mvcl_auto_train 开关行为
          - 在建立 entities_vdb 索引前优先将节点上的 mvcl_fused embedding 写入 node.embedding
        """
        # 步骤 1. 分块阶段
        self.time_manager.start_stage()
        await self.doc_chunk.build_chunks(docs)
        self._update_costs_info("Chunking")

        # 步骤 2. 构建图阶段
        await self.graph.build_graph(await self.doc_chunk.get_chunks(), self.config.graph.force)
        # ✅ 新增：抽取 chunk_entities（只做一次，支持缓存）
        await self._ensure_chunk_entities_cached()
        self.retriever_context.register_context("entity_to_chunk_keys", self.entity_to_chunk_keys)
        self.retriever_context.register_context("entity_df", self.entity_df)
        logger.info(f"[HHS] entity_to_chunk_keys ready: {len(self.entity_to_chunk_keys)}")
        # ✅ 新增：HHS/HHGCL 训练并写回 entities_vdb（只在 hhs_auto_train 时做）
        await self._ensure_hhs_training_complete()
        # graph 构建完成后：根据 config 控制 mvcl auto train 行为（TreeGraphMvcl 内部也可能依据该配置执行）
        # if not mvcl_auto_train:
        #     logger.info("[GraphRAG] MVCL auto-training is disabled by config.graph.mvcl_auto_train = False.")
        # else:
        #     logger.info("[GraphRAG] MVCL auto-training allowed; if TreeGraphMvcl is configured to auto-train, it will run inside graph.build_graph().")
        # 立即把映射写进 retriever_context（保证 HhsQuery 拿到非空）

        self._update_costs_info("Build Graph")

        # 索引建立阶段
        if self.config.use_entities_vdb:
            if getattr(self.config.graph, "hhs_auto_train", False):
                logger.info(
                    "[GraphRAG] hhs_auto_train=True: entities_vdb already built by HHGCL. Skip node-based indexing.")
            else:
                # 原来的 mvcl / tree 节点索引逻辑
                # 注意：在建立实体向量索引前，优先把 mvcl_fused 写入节点 embedding（若存在）
                node_metadata = await self.graph.node_metadata()
                if not node_metadata:
                    logger.warning("No node metadata found. Skipping entity indexing.")
                # nodes_data = await self.graph.nodes_data()
                nodes_data = await self.graph.diy_nodes_data()
                # nodes_data 可能是 dict/list of dict; 兼容多种字段
                if nodes_data:
                    # 统一字段名：你的 vars(node) 里是 text/index/embedding/chunk_key/layer...
                    # 下面保证 index/embedding 一定存在，方便索引实现读取
                    for nd in nodes_data:
                        if "content" not in nd:
                            nd["content"] = nd.get("text", "")
                        # 给一些索引实现用的主键字段（可选，但很推荐）
                        if "entity_name" not in nd:
                            nd["entity_name"] = str(nd.get("index"))

                    node_metadata = ["entity_name", "content", "embedding", "chunk_key", "layer"]
                    await self.entities_vdb.build_index(nodes_data, node_metadata, True)
                    # for nd in nodes_data:
                    #     # 常见 fused 命名尝试
                    #     fused = None
                    #     if isinstance(nd, dict):
                    #         fused = nd.get("mvcl_fused") or nd.get("mvcl_fused_embedding") or nd.get("fused_embedding") or nd.get("fused")
                    #         # 如果是 numpy 列表或可转换结构，写回到 standard field 'embedding'
                    #         if fused is not None:
                    #             nd["embedding"] = fused
                    #     else:
                    #         # 尝试对象属性访问
                    #         try:
                    #             fused = getattr(nd, "mvcl_fused", None) or getattr(nd, "fused", None)
                    #             if fused is not None:
                    #                 setattr(nd, "embedding", fused)
                    #         except Exception:
                    #             pass
                else:
                    logger.warning("No nodes data returned from graph.nodes_data().")

                # 最终调用 index 建立
                try:
                    await self.entities_vdb.build_index(nodes_data, node_metadata, True)
                except Exception as e:
                    logger.error(f"Failed to build entities_vdb: {e}")

        # 图增强阶段（可选）：相似性增强（使用 entities_vdb）
        if self.config.enable_graph_augmentation:
            # 建议：augment_graph_by_similarity_search 应当使用 fused embedding（若可得）
            try:
                await self.graph.augment_graph_by_similarity_search(self.entities_vdb)
            except Exception as e:
                logger.error(f"Graph augmentation failed: {e}")

        # 构建实体->关系 与 关系->chunks 映射（可选）
        if self.config.use_entity_link_chunk:
            await self.build_e2r_r2c_maps(True)

        # 关系索引
        if self.config.use_relations_vdb:
            edge_metadata = await self.graph.edge_metadata()
            if not edge_metadata:
                logger.warning("No edge metadata found. Skipping relation indexing.")
            else:
                try:
                    await self.relations_vdb.build_index(await self.graph.edges_data(), edge_metadata, True)
                except Exception as e:
                    logger.error(f"Failed to build relations_vdb: {e}")

        # 子图索引
        if self.config.use_subgraphs_vdb:
            subgraph_metadata = await self.graph.subgraph_metadata()
            if not subgraph_metadata:
                logger.warning("No subgraph metadata found. Skipping subgraph indexing.")
            else:
                try:
                    await self.subgraphs_vdb.build_index(await self.graph.subgraphs_data(), subgraph_metadata, True)
                except Exception as e:
                    logger.error(f"Failed to build subgraphs_vdb: {e}")

        # 社区聚类（可选）
        if self.config.graph.use_community:
            try:
                await self.community.cluster(
                    largest_cc=await self.graph.stable_largest_cc(),
                    max_cluster_size=self.config.graph.max_graph_cluster_size,
                    random_seed=self.config.graph.graph_cluster_seed,
                    force=False
                )
                await self.community.generate_community_report(self.graph, False)
            except Exception as e:
                logger.error(f"Community clustering/generation failed: {e}")

        self._update_costs_info("Index Building")

        # 最后：构建 retriever context（并创建 querier）
        await self._build_retriever_context()

    # =========================================================
    # D-HHSRAG Step 1: dynamic incremental insertion / index update
    # =========================================================

    async def dynamic_insert(
            self,
            docs: Union[str, list[Any]],
            update_id: Optional[str] = None,
            *,
            rebuild_graph: bool = False,
            update_query_context: bool = True,
    ) -> Dict[str, Any]:
        """
        D-HHSRAG 增量插入入口。
        """
        self._dhhs_dynamic_counter = int(getattr(self, "_dhhs_dynamic_counter", 0) or 0) + 1
        update_id = str(update_id or f"dhhs_update_{int(time.time())}_{self._dhhs_dynamic_counter}")

        before_chunks = await self._dhhs_get_chunk_dict()
        before_keys = set(before_chunks.keys())

        await self._dhhs_append_docs_to_chunk_store(docs)

        after_chunks = await self._dhhs_get_chunk_dict()
        after_keys = set(after_chunks.keys())
        new_keys = sorted(after_keys - before_keys)

        if not new_keys and not before_keys and after_keys:
            new_keys = sorted(after_keys)

        if before_keys-after_keys:
            raise RuntimeError('Dynamic insertion lost existing chunks')
        new_chunk_keys = list(new_keys)
        new_chunk_items = [(ck, after_chunks.get(ck, "")) for ck in new_chunk_keys]

        if rebuild_graph:
            try:
                await self.graph.build_graph(await self.doc_chunk.get_chunks(), False)
            except Exception as e:
                logger.warning(f"[D-HHSRAG][dynamic_insert] optional graph rebuild failed: {e}")

        chunk_entities_delta = await self._dhhs_extract_entities_for_chunks(new_chunk_items)

        # 关键：这里就是 Step 2 需要的 new_chunk_to_entities
        new_chunk_to_entities = {
            str(ck): list(ents or [])
            for ck, ents in (chunk_entities_delta or {}).items()
            if str(ck).strip()
        }

        dynamic_entities = self._dhhs_update_dynamic_hypergraph_state(
            update_id=update_id,
            chunk_entities_delta=chunk_entities_delta,
        )

        # D-EVAL-2: keep dynamic chunk text with its version metadata.
        # The earlier implementation stored only update_id, which made later
        # materialization / attribute-update answering depend on chunk-store lookup.
        for _ck, _txt in new_chunk_items:
            _ck = str(_ck or "").strip()
            if not _ck:
                continue
            self.dhhs_dynamic_chunk_versions[_ck] = {
                "update_id": update_id,
                "dynamic": True,
                "content": str(_txt or ""),
                "text": str(_txt or ""),
            }

        index_update = await self._dhhs_update_hyperbolic_entity_index(
            update_id=update_id,
            entities=dynamic_entities,
        )

        local_topology_update = self._dhhs_update_local_hyperedges(
            update_id=update_id,
            new_chunk_to_entities=new_chunk_to_entities,
        )

        branch_refinement = self._dhhs_branch_consistent_hyperedge_refinement(
            update_id=update_id,
            new_chunk_to_entities=new_chunk_to_entities,
            local_topology_update=local_topology_update,
        )

        scv_update = self._dhhs_compute_scv_for_update(
            update_id=update_id,
            new_chunk_to_entities=new_chunk_to_entities,
            new_chunk_texts={str(ck): str(txt or "") for ck, txt in new_chunk_items},
            local_topology_update=local_topology_update,
        )
        self.dhhs_scv_explanations.extend(
            list((scv_update or {}).get("explanations", []) or [])
        )

        dynamic_structural_annotation = self._dhhs_build_dynamic_structural_annotations(
            update_id=update_id,
            new_chunk_to_entities=new_chunk_to_entities,
            local_topology_update=local_topology_update,
            branch_refinement=branch_refinement,
            scv_update=scv_update,
        )

        dynamic_evidence_purification = self._dhhs_build_dynamic_evidence_filter(
            update_id=update_id,
            scv_update=scv_update,
        )

        self.dhhs_dynamic_evidence_filter.update(
            dynamic_evidence_purification.get("filter_map", {}) or {}
        )

        pur_stats = dynamic_evidence_purification.get("stats", {}) or {}
        self.dhhs_dynamic_evidence_filter_stats.update({
            "num_records": len(self.dhhs_dynamic_evidence_filter),
            "num_filtered": pur_stats.get("num_filtered", 0),
            "num_downweighted": pur_stats.get("num_downweighted", 0),
            "last_update_id": update_id,
        })


        summary = {
            "update_id": update_id,
            "num_new_chunks": len(new_chunk_keys),
            "num_touched_chunks": len(chunk_entities_delta),
            "num_dynamic_entities": len(dynamic_entities),
            "new_chunk_keys": new_chunk_keys[:20],
            "dynamic_entities_sample": dynamic_entities[:20],
            "index_update": index_update,
            "local_topology_update": local_topology_update,
            "branch_refinement": branch_refinement,
            "dhhs_branch_refinement": branch_refinement,
            "branch_refinement_stats": dict(getattr(self, "dhhs_branch_refinement_stats", {}) or {}),
            "dynamic_structural_annotation": dynamic_structural_annotation,
            "dhhs_dynamic_structural_annotation": dynamic_structural_annotation,
            "dynamic_structural_annotation_stats": dict(getattr(self, "dhhs_dynamic_structural_annotation_stats", {}) or {}),
            "scv_update": scv_update,
            "dhhs_scv_explanations": list((scv_update or {}).get("explanations", []) or []),
            "dynamic_evidence_purification": dynamic_evidence_purification,

        }

        self.dhhs_dynamic_update_history.append(summary)

        self.dhhs_dynamic_index_stats.update({
            "num_updates": len(self.dhhs_dynamic_update_history),
            "num_dynamic_chunks": len(self.dhhs_dynamic_chunk_versions),
            "num_dynamic_entities": len(self.dhhs_dynamic_entity_versions),
            "last_update_id": update_id,
            "last_index_update_mode": index_update.get("mode", ""),
            "last_local_micro_added": local_topology_update.get("num_new_micro_he", 0),
            "last_local_theme_added": local_topology_update.get("num_new_theme_he", 0),
            "last_local_theme_touched": local_topology_update.get("num_touched_themes", 0),
            "last_scv_checked": scv_update.get("num_checked", 0),
            "last_scv_valid_bridge": scv_update.get("num_valid_bridge", 0),
            "last_scv_pseudo_bridge": scv_update.get("num_pseudo_bridge", 0),
            "last_scv_conflict_path": scv_update.get("num_conflict_path", 0),
        })

        self._register_hhs_routeb_context()
        self._register_dhhs_dynamic_context()

        if update_query_context:
            self._refresh_active_querier_dynamic_context()

        logger.info(
            f"[D-HHSRAG][dynamic_insert] "
            f"update_id={update_id} "
            f"new_chunks={len(new_chunk_keys)} "
            f"dynamic_entities={len(dynamic_entities)} "
            f"index_mode={index_update.get('mode', 'none')} "
            f"local_micro={local_topology_update.get('num_new_micro_he', 0)} "
            f"local_theme_new={local_topology_update.get('num_new_theme_he', 0)} "
            f"local_theme_touched={local_topology_update.get('num_touched_themes', 0)}"
            f"scv_checked={scv_update.get('num_checked', 0)} "
            f"scv_valid={scv_update.get('num_valid_bridge', 0)} "
            f"scv_pseudo={scv_update.get('num_pseudo_bridge', 0)} "
            f"scv_conflict={scv_update.get('num_conflict_path', 0)}"
            f"purify_records={dynamic_evidence_purification.get('num_records', 0)} "
            f"purify_downweighted={pur_stats.get('num_downweighted', 0)} "
            f"purify_filtered={pur_stats.get('num_filtered', 0)}"
        )

        return summary

    async def _dhhs_append_docs_to_chunk_store(self, docs: Union[str, list[Any]]) -> None:
        """尽量调用 DocChunk 的增量接口；若不存在，则退回 build_chunks。"""
        for method_name in ("append_chunks", "add_chunks", "insert_chunks", "append", "insert"):
            fn = getattr(self.doc_chunk, method_name, None)
            if callable(fn):
                try:
                    res = fn(docs)
                    if inspect.isawaitable(res):
                        await res
                    return
                except TypeError:
                    continue
                except Exception as e:
                    logger.warning(f"[D-HHSRAG] doc_chunk.{method_name} failed, fallback: {e}")
                    break
        await self.doc_chunk.build_chunks(docs)

    async def _dhhs_get_chunk_dict(self) -> Dict[str, str]:
        chunks = await self.doc_chunk.get_chunks()
        out: Dict[str, str] = {}
        for idx, item in enumerate(chunks or []):
            if isinstance(item, tuple) and len(item) >= 2:
                ck, tc = item[0], item[1]
            else:
                ck, tc = getattr(item, "chunk_key", None) or getattr(item, "index", None) or idx, item
            key = str(ck)
            text = getattr(tc, "content", None) or getattr(tc, "text", None) or str(tc or "")
            out[key] = str(text or "")
        return out

    async def _dhhs_extract_entities_for_chunks(self, chunk_items: List[Tuple[str, str]]) -> Dict[str, List[str]]:
        if not chunk_items:
            return {}
        from Core.Prompt import GraphPrompt
        from Core.Common.Utils import prase_json_from_response, clean_str

        sem = asyncio.Semaphore(int(getattr(self.config.graph, "dhhs_dynamic_ner_workers", 4)))

        async def extract_one(chunk_key: str, content: str) -> Tuple[str, List[str]]:
            async with sem:
                try:
                    msg = GraphPrompt.NER.format(user_input=str(content or "")[:8000])
                    resp = await self.llm.aask(msg)
                    data = prase_json_from_response(resp)
                    ents = data.get("named_entities", []) if isinstance(data, dict) else []
                    ents = [self._normalize_entity(clean_str(e)) for e in ents if e]
                    ents = [e for e in ents if not self._is_bad_entity(e)]
                    return str(chunk_key), list(dict.fromkeys(ents))
                except Exception as e:
                    logger.warning(f"[D-HHSRAG] dynamic NER failed for chunk {chunk_key}: {e}")
                    return str(chunk_key), []

        results = await asyncio.gather(*(extract_one(ck, txt) for ck, txt in chunk_items))
        return {ck: ents for ck, ents in results}

    # def _dhhs_next_micro_id(self) -> str:
    #     max_id = -1
    #     for mid in (self.hhs_micro_he_to_chunks or {}).keys():
    #         m = re.search(r"(\d+)$", str(mid))
    #         if m:
    #             max_id = max(max_id, int(m.group(1)))
    #     return f"micro_{max_id + 1}"

    def _dhhs_update_dynamic_hypergraph_state(
        self,
        *,
        update_id: str,
        chunk_entities_delta: Dict[str, List[str]],
    ) -> List[str]:
        """Step 1 的最小动态结构维护：新增 chunk→micro、entity→micro、batch theme。"""
        dynamic_entities: List[str] = []
        theme_id = f"theme_dyn_{update_id}"
        theme_chunks: List[str] = []
        theme_entities: Set[str] = set()

        for ck, ents in (chunk_entities_delta or {}).items():
            ck = str(ck)
            ents = [str(e).strip() for e in (ents or []) if str(e).strip()]
            self.chunk_entities[ck] = ents
            self.hhs_chunk_to_entities[ck] = ents
            self.dhhs_dynamic_chunk_versions[ck] = update_id
            theme_chunks.append(ck)

            micro_id = self._dhhs_next_micro_id()
            self.hhs_chunk_to_micro_he_ids.setdefault(ck, [])
            if micro_id not in self.hhs_chunk_to_micro_he_ids[ck]:
                self.hhs_chunk_to_micro_he_ids[ck].append(micro_id)
            self.hhs_micro_he_to_chunks[micro_id] = [ck]

            for ent in ents:
                existed = ent in self.entity_to_chunk_keys
                self.entity_to_chunk_keys.setdefault(ent, set()).add(ck)
                self.entity_df[ent] = len(self.entity_to_chunk_keys.get(ent, set()))
                self.hhs_entity_to_micro_he_ids.setdefault(ent, [])
                if micro_id not in self.hhs_entity_to_micro_he_ids[ent]:
                    self.hhs_entity_to_micro_he_ids[ent].append(micro_id)
                self.dhhs_dynamic_entity_versions.setdefault(ent, update_id)
                theme_entities.add(ent)
                if not existed:
                    dynamic_entities.append(ent)

        if theme_chunks:
            self.hhs_theme_hyperedges[theme_id] = {
                "theme_id": theme_id,
                "dynamic": True,
                "update_id": update_id,
                "chunk_keys": list(dict.fromkeys(theme_chunks)),
                "entities": sorted(theme_entities),
                "source": "dhhs_dynamic_insert",
            }
            self.hhs_theme_to_chunks[theme_id] = list(dict.fromkeys(theme_chunks))
            for ck in theme_chunks:
                self.hhs_chunk_to_theme_ids.setdefault(ck, [])
                if theme_id not in self.hhs_chunk_to_theme_ids[ck]:
                    self.hhs_chunk_to_theme_ids[ck].append(theme_id)

        return list(dict.fromkeys(dynamic_entities))

    async def _dhhs_update_hyperbolic_entity_index(
            self,
            *,
            update_id: str,
            entities: List[str],
    ) -> Dict[str, Any]:
        if not entities:
            return {"mode": "skip", "reason": "no_new_entities", "num_entities": 0}

        if not getattr(self, "entities_vdb", None):
            raise RuntimeError('Dynamic entity index is missing')

        # 去重，避免重复写入动态实体
        clean_entities: List[str] = []
        seen = set()
        for ent in entities:
            ent = str(ent or "").strip()
            if not ent or ent in seen:
                continue
            seen.add(ent)
            clean_entities.append(ent)

        if not clean_entities:
            return {"mode": "skip", "reason": "no_valid_entities", "num_entities": 0}

        try:
            euc = await asyncio.to_thread(
                self.graph.embedding_model._get_text_embeddings,
                clean_entities,
            )

            x0 = torch.tensor(
                np.asarray(euc, dtype=np.float32),
                dtype=torch.float32,
            )

            z = expmap0(
                x0,
                c=float(getattr(self.config.graph, "hhs_c", 1.0)),
            )

            nodes_data = []
            for i, ent in enumerate(clean_entities):
                nodes_data.append({
                    "entity_name": ent,
                    "description": ent,
                    "content": ent,
                    "embedding": z[i].detach().cpu().numpy().astype(np.float32).tolist(),
                    "dynamic": True,
                    "update_id": update_id,
                })

            node_metadata = [
                "entity_name",
                "description",
                "content",
                "embedding",
                "dynamic",
                "update_id",
            ]

        except Exception as e:
            logger.warning(f"[D-HHSRAG] dynamic entity embedding failed: {e}")
            raise RuntimeError('Dynamic entity embedding failed') from e

        # =====================================================
        # 安全策略：
        # 只使用当前项目已经验证过的 build_index 接口。
        # 不再盲试 add_batch/add，避免把 dict key 当成 float 解析。
        # =====================================================
        build_index = getattr(self.entities_vdb, "build_index", None)
        if callable(build_index):
            try:
                before_count=len(getattr(self.entities_vdb,'id_map',[]))
                res = build_index(nodes_data, node_metadata, False)
                if inspect.isawaitable(res):
                    await res

                if hasattr(self.entities_vdb,'hyp_store'):
                    missing=[nd['entity_name'] for nd in nodes_data if nd['entity_name'] not in self.entities_vdb.hyp_store]
                    if missing:raise RuntimeError('New entity IDs absent from index: '+str(missing[:5]))
                return {
                    "before_count": before_count,
                    "after_count": len(getattr(self.entities_vdb,'id_map',[])),
                    "mode": "build_index_nonforce",
                    "num_entities": len(nodes_data),
                    "node_metadata": node_metadata,
                }

            except Exception as e:
                logger.warning(
                    f"[D-HHSRAG] entities_vdb.build_index(nonforce) failed: {e}"
                )
                raise RuntimeError('Dynamic entity index update failed') from e

        raise RuntimeError('Dynamic entity index has no build_index API')

    def _dhhs_append_unique(self, mapping: Dict[str, List[str]], key: str, value: str) -> None:
        key = str(key or "").strip()
        value = str(value or "").strip()
        if not key or not value:
            return
        bucket = mapping.setdefault(key, [])
        if value not in bucket:
            bucket.append(value)

    def _dhhs_next_micro_id(self) -> str:
        nums = []
        for mid in (self.hhs_micro_he_to_chunks or {}).keys():
            m = re.search(r"(\d+)$", str(mid))
            if m:
                nums.append(int(m.group(1)))
        return f"micro_{max(nums) + 1 if nums else 0}"

    def _dhhs_next_theme_id(self) -> str:
        nums = []
        for tid in (self.hhs_theme_hyperedges or {}).keys():
            m = re.search(r"(\d+)$", str(tid))
            if m:
                nums.append(int(m.group(1)))
        return f"theme_{max(nums) + 1 if nums else 0}"

    def _dhhs_find_best_theme_for_entities(self, entities: List[str]) -> Tuple[str, float]:
        ent_set = {str(e).strip() for e in (entities or []) if str(e).strip()}
        if not ent_set:
            return "", 0.0

        best_tid = ""
        best_score = 0.0

        for tid, meta in (self.hhs_theme_hyperedges or {}).items():
            theme_entities = set()

            if isinstance(meta, dict):
                for e in meta.get("entities", []) or []:
                    if str(e).strip():
                        theme_entities.add(str(e).strip())

            for ck in (self.hhs_theme_to_chunks or {}).get(tid, []) or []:
                for e in (self.hhs_chunk_to_entities or {}).get(ck, []) or []:
                    if str(e).strip():
                        theme_entities.add(str(e).strip())

            if not theme_entities:
                continue

            inter = len(ent_set & theme_entities)
            union = len(ent_set | theme_entities)
            score = inter / max(1, union)

            if score > best_score:
                best_score = score
                best_tid = str(tid)

        return best_tid, best_score

    def _dhhs_update_local_hyperedges(
            self,
            *,
            update_id: str,
            new_chunk_to_entities: Dict[str, List[str]],
    ) -> Dict[str, Any]:
        """
        D-HHSRAG Step 2:
        局部拓扑更新 + 增量超边维护。

        只更新新增 chunk 相关的 micro/theme metadata，
        不触发全局 HyperGraphBuilder 重建。
        """
        new_micro_ids = []
        new_theme_ids = []
        touched_theme_ids = set()
        touched_chunks = set()

        theme_attach_threshold = float(
            getattr(self.config.graph, "dhhs_theme_attach_threshold", 0.05)
        )

        for ck, ents in (new_chunk_to_entities or {}).items():
            ck = str(ck or "").strip()
            ents = [str(e).strip() for e in (ents or []) if str(e).strip()]
            if not ck or not ents:
                continue

            touched_chunks.add(ck)

            # 1. chunk -> entities
            self.hhs_chunk_to_entities[ck] = ents

            # 2. 新增 micro hyperedge：最小策略为“每个动态 chunk 一个 micro”
            existing_micro=list(self.hhs_chunk_to_micro_he_ids.get(ck,[]) or [])
            micro_id=existing_micro[0] if existing_micro else self._dhhs_next_micro_id()
            new_micro_ids.append(micro_id)

            self.hhs_chunk_to_micro_he_ids[ck] = [micro_id]
            self.hhs_micro_he_to_chunks[micro_id] = [ck]

            for ent in ents:
                self._dhhs_append_unique(self.hhs_entity_to_micro_he_ids, ent, micro_id)

            # 3. 局部 theme 维护：优先挂到最相关旧 theme，否则新建 dynamic theme
            best_theme_id, best_theme_score = self._dhhs_find_best_theme_for_entities(ents)

            if best_theme_id and best_theme_score >= theme_attach_threshold:
                theme_id = best_theme_id
                touched_theme_ids.add(theme_id)
                self._dhhs_append_unique(self.hhs_theme_to_chunks, theme_id, ck)
                self._dhhs_append_unique(self.hhs_chunk_to_theme_ids, ck, theme_id)

                meta = self.hhs_theme_hyperedges.setdefault(theme_id, {})
                if isinstance(meta, dict):
                    meta["dynamic_touched"] = True
                    meta["last_update_id"] = update_id
                    meta["last_attach_score"] = best_theme_score
                    old_entities = set(meta.get("entities", []) or [])
                    meta["entities"] = sorted(old_entities | set(ents))

            else:
                theme_id = self._dhhs_next_theme_id()
                new_theme_ids.append(theme_id)
                touched_theme_ids.add(theme_id)

                self.hhs_theme_hyperedges[theme_id] = {
                    "macro_type": "dynamic_local",
                    "dynamic": True,
                    "update_id": update_id,
                    "chunk_keys": [ck],
                    "entities": sorted(set(ents)),
                    "num_chunks": 1,
                    "num_entities": len(set(ents)),
                }
                self.hhs_theme_to_chunks[theme_id] = [ck]
                self.hhs_chunk_to_theme_ids[ck] = [theme_id]

        return {
            "mode": "local_incremental",
            "num_new_micro_he": len(new_micro_ids),
            "num_new_theme_he": len(new_theme_ids),
            "num_touched_themes": len(touched_theme_ids),
            "num_touched_chunks": len(touched_chunks),
            "new_micro_ids": new_micro_ids[:10],
            "new_theme_ids": new_theme_ids[:10],
            "touched_theme_ids": sorted(touched_theme_ids)[:10],
        }

    def _dhhs_branch_consistent_hyperedge_refinement(
            self,
            *,
            update_id: str,
            new_chunk_to_entities: Dict[str, List[str]],
            local_topology_update: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        D-NEW-3.realfix:
        Branch-Consistent Hyperedge Refinement.

        目标：
        - 在局部 micro/theme 超边更新之后、SCV 之前，对新增动态 chunk 的 branch 归属做一次结构一致性核查；
        - 只利用已有 HHS metadata，不触发全局重建，也不改变双曲索引；
        - 当 local update 把新增 chunk 挂到了弱一致性 theme，而另一个已有 theme 更一致时，进行极窄的 theme link 修正；
        - 输出可被 DynamicBench / Reporter / main 统计的 branch_refinement payload。

        一致性信号：
        - coverage: 新 chunk 实体有多少能被候选 theme 的历史实体覆盖；
        - jaccard: 新 chunk 实体与候选 theme 历史实体的 Jaccard；
        - score = 0.7 * coverage + 0.3 * jaccard。

        Drift 定义：
        - weak_branch_fit: 最佳 theme 的一致性仍低于 drift_threshold；
        - theme_reassignment_drift: 当前挂载 theme 与最佳 theme 不一致，且 best-current 差距超过 refine_margin。
        """
        local_topology_update = dict(local_topology_update or {})
        new_chunk_to_entities = new_chunk_to_entities or {}

        # ---- configurable but safe defaults ----
        graph_cfg = getattr(self.config, "graph", self.config)
        drift_threshold = float(getattr(graph_cfg, "dhhs_branch_drift_threshold", 0.35))
        refine_threshold = float(getattr(graph_cfg, "dhhs_branch_refine_threshold", 0.45))
        refine_margin = float(getattr(graph_cfg, "dhhs_branch_refine_margin", 0.10))

        # 当前 update 的新 chunk 集合，用于从历史 theme 统计中排除自身/同批新 chunk。
        new_chunk_keys: Set[str] = {
            str(ck or "").strip()
            for ck in (new_chunk_to_entities or {}).keys()
            if str(ck or "").strip()
        }

        def _norm_entity(e: Any) -> str:
            return re.sub(r"\s+", " ", str(e or "").strip())

        def _entity_set(items: Any) -> Set[str]:
            out: Set[str] = set()
            for x in (items or []):
                sx = _norm_entity(x)
                if sx:
                    out.add(sx)
            return out

        def _theme_entities(theme_id: str, *, exclude_chunks: Optional[Set[str]] = None) -> Set[str]:
            """Build historical entity set for a theme, excluding current dynamic chunks."""
            exclude_chunks = exclude_chunks or set()
            ents: Set[str] = set()

            # 1) Prefer chunk-derived historical entities. 这比 meta['entities'] 更可靠，
            # 因为 local_update 可能已经把新实体写进 meta。
            for ck in (self.hhs_theme_to_chunks or {}).get(theme_id, []) or []:
                cks = str(ck or "").strip()
                if not cks or cks in exclude_chunks:
                    continue
                ents.update(_entity_set((self.hhs_chunk_to_entities or {}).get(cks, []) or []))

            # 2) 如果 theme 没有历史 chunk，再退回 metadata；但对当前 update 的动态 theme，
            # 这里可能只含新增实体，所以只作为弱 fallback。
            if not ents:
                meta = (self.hhs_theme_hyperedges or {}).get(theme_id, {}) or {}
                if isinstance(meta, dict):
                    ents.update(_entity_set(meta.get("entities", []) or []))
                    # 去掉当前新增实体，降低自我匹配污染。
                    for ck in exclude_chunks:
                        ents.difference_update(_entity_set((new_chunk_to_entities or {}).get(ck, []) or []))
            return ents

        def _score_theme(chunk_entities: Set[str], theme_id: str) -> Dict[str, Any]:
            theme_ents = _theme_entities(theme_id, exclude_chunks=new_chunk_keys)
            if not chunk_entities:
                return {
                    "theme_id": theme_id,
                    "score": 0.0,
                    "coverage": 0.0,
                    "jaccard": 0.0,
                    "shared_entities": [],
                    "theme_entity_count": len(theme_ents),
                }
            if not theme_ents:
                return {
                    "theme_id": theme_id,
                    "score": 0.0,
                    "coverage": 0.0,
                    "jaccard": 0.0,
                    "shared_entities": [],
                    "theme_entity_count": 0,
                }

            shared = chunk_entities & theme_ents
            coverage = len(shared) / max(1, len(chunk_entities))
            jaccard = len(shared) / max(1, len(chunk_entities | theme_ents))
            score = 0.7 * coverage + 0.3 * jaccard

            return {
                "theme_id": theme_id,
                "score": round(float(score), 6),
                "coverage": round(float(coverage), 6),
                "jaccard": round(float(jaccard), 6),
                "shared_entities": sorted(shared)[:20],
                "theme_entity_count": len(theme_ents),
            }

        checked = 0
        refined = 0
        drift = 0
        score_sum = 0.0
        chunk_records: Dict[str, Dict[str, Any]] = {}
        touched_theme_ids: Set[str] = set()
        refined_theme_ids: Set[str] = set()
        drift_chunk_keys: List[str] = []

        all_theme_ids = [
            str(tid)
            for tid in (self.hhs_theme_hyperedges or {}).keys()
            if str(tid)
        ]

        new_theme_ids = {
            str(x or "").strip()
            for x in (local_topology_update.get("new_theme_ids", []) or [])
            if str(x or "").strip()
        }

        for ck, ents in (new_chunk_to_entities or {}).items():
            ck = str(ck or "").strip()
            chunk_entities = _entity_set(ents)
            if not ck or not chunk_entities:
                continue

            checked += 1

            assigned_themes = [
                str(tid or "").strip()
                for tid in (self.hhs_chunk_to_theme_ids or {}).get(ck, []) or []
                if str(tid or "").strip()
            ]
            assigned_theme_set = set(assigned_themes)

            for tid in assigned_themes:
                touched_theme_ids.add(tid)

            # 候选 theme：全量 theme 在小规模 dynamic bench 下成本很低；真实大图时仍只是 metadata 遍历。
            scored = [_score_theme(chunk_entities, tid) for tid in all_theme_ids]
            scored = [x for x in scored if x.get("theme_id")]
            scored.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)

            best = scored[0] if scored else {
                "theme_id": "",
                "score": 0.0,
                "coverage": 0.0,
                "jaccard": 0.0,
                "shared_entities": [],
                "theme_entity_count": 0,
            }

            best_theme = str(best.get("theme_id", "") or "")
            best_score = float(best.get("score", 0.0) or 0.0)

            assigned_scores = [
                x for x in scored
                if str(x.get("theme_id", "")) in assigned_theme_set
            ]
            current = assigned_scores[0] if assigned_scores else None
            current_score = float((current or {}).get("score", 0.0) or 0.0)
            current_theme = str(
                (current or {}).get("theme_id", "")
                or (assigned_themes[0] if assigned_themes else "")
            )
            drift_margin = 0.30
            #drift_margin = max(refine_margin, 0.20)


            # 新增：更合理的 branch drift 定义。
            # 只要当前挂载 theme 与最佳 theme 明显不一致，也视为 branch drift。
            # theme_reassignment_drift = bool(
            #     current_theme
            #     and best_theme
            #     and current_theme != best_theme
            #     and (best_score - current_score) >= drift_margin
            # )
            theme_reassignment_drift = bool(
                current_theme
                and best_theme
                and current_theme != best_theme
                and current_theme not in new_theme_ids
                and best_theme not in new_theme_ids
                and (best_score - current_score) >= drift_margin
            )
            weak_branch_fit_drift = False

            # 如果是本次新建的 dynamic theme，且没有历史 theme 可比，视为新 branch 初始化，
            # 不强行标记 drift；否则会把 theme_expansion 全部误判为 drift。
            is_new_local_branch = bool(
                current_theme
                and current_theme in new_theme_ids
                and best_score <= 0.0
            )

            branch_drift = False
            if is_new_local_branch:
                consistency_score = 1.0
                decision = "new_dynamic_branch_initialized"
            else:
                consistency_score = best_score if best_theme else current_score
                weak_branch_fit_drift = bool(consistency_score < drift_threshold)
                branch_drift = bool(theme_reassignment_drift)
                # branch_drift = bool(
                #     weak_branch_fit_drift
                #     or theme_reassignment_drift
                # )
                decision = "consistent"

            did_refine = False
            refine_reason = ""

            # 只有当另一个已有 theme 明显优于当前挂载时才修正，避免扰动 local_update 的保守策略。
            if (
                    best_theme
                    and best_theme not in assigned_theme_set
                    and best_score >= refine_threshold
                    and (best_score - current_score) >= refine_margin
            ):
                # Remove ck from old theme links.
                for old_tid in list(assigned_themes):
                    old_chunks = list((self.hhs_theme_to_chunks or {}).get(old_tid, []) or [])
                    self.hhs_theme_to_chunks[old_tid] = [
                        x for x in old_chunks if str(x) != ck
                    ]
                    meta = (self.hhs_theme_hyperedges or {}).get(old_tid, {}) or {}
                    if isinstance(meta, dict):
                        meta["branch_refined_out"] = True
                        meta["last_branch_refine_update_id"] = update_id

                # Attach ck to best theme.
                self.hhs_chunk_to_theme_ids[ck] = [best_theme]
                self._dhhs_append_unique(self.hhs_theme_to_chunks, best_theme, ck)

                meta = self.hhs_theme_hyperedges.setdefault(best_theme, {})
                if isinstance(meta, dict):
                    meta["branch_refined_in"] = True
                    meta["last_branch_refine_update_id"] = update_id
                    old_entities = _entity_set(meta.get("entities", []) or [])
                    meta["entities"] = sorted(old_entities | chunk_entities)
                    meta["num_entities"] = len(set(meta.get("entities", []) or []))
                    meta["num_chunks"] = len((self.hhs_theme_to_chunks or {}).get(best_theme, []) or [])

                did_refine = True
                refined += 1
                refined_theme_ids.add(best_theme)
                touched_theme_ids.add(best_theme)

                consistency_score = best_score

                # 注意：这里仍然保留 theme_reassignment_drift。
                # 因为 branch_drift 记录的是“本次是否发生过 branch 偏移”，
                # 不是“修正之后是否仍然 drift”。
                weak_branch_fit_drift = bool(consistency_score < drift_threshold)
                branch_drift = bool(theme_reassignment_drift)
                # branch_drift = bool(
                #     weak_branch_fit_drift
                #     or theme_reassignment_drift
                # )

                decision = "refined_to_better_branch"
                refine_reason = f"best_theme_score={best_score:.4f} current_score={current_score:.4f}"

            if branch_drift:
                drift += 1
                drift_chunk_keys.append(ck)

            score_sum += float(consistency_score)

            rec = {
                "update_id": update_id,
                "chunk_key": ck,
                "micro_ids": list((self.hhs_chunk_to_micro_he_ids or {}).get(ck, []) or []),
                "assigned_theme_ids_before": assigned_themes,
                "assigned_theme_ids_after": list((self.hhs_chunk_to_theme_ids or {}).get(ck, []) or []),
                "best_theme_id": best_theme,
                "current_theme_id": current_theme,
                "branch_consistency_score": round(float(consistency_score), 6),
                "best_theme_score": round(float(best_score), 6),
                "current_theme_score": round(float(current_score), 6),
                "theme_reassignment_drift": bool(theme_reassignment_drift),
                "weak_branch_fit_drift": bool(weak_branch_fit_drift),
                "branch_drift": bool(branch_drift),
                "refined": bool(did_refine),
                "decision": decision,
                "refine_reason": refine_reason,
                "entity_count": len(chunk_entities),
                "entities_sample": sorted(chunk_entities)[:20],
                "top_theme_candidates": scored[:5],
                "thresholds": {
                    "drift_threshold": drift_threshold,
                    "refine_threshold": refine_threshold,
                    "refine_margin": refine_margin,
                    "drift_margin": drift_margin,
                },
            }
            chunk_records[ck] = rec

        avg_score = score_sum / max(1, checked)
        visible = checked > 0
        refined_rate = refined / max(1, checked)
        drift_rate = drift / max(1, checked)

        out = {
            "enabled": True,
            "visible": visible,
            "mode": "branch_consistent_hyperedge_refinement",
            "update_id": update_id,
            "num_checked": checked,
            "num_refined": refined,
            "num_branch_drift": drift,
            "branch_refined_rate": round(float(refined_rate), 6),
            "branch_drift_rate": round(float(drift_rate), 6),
            "avg_branch_consistency_score": round(float(avg_score), 6),
            "touched_theme_ids": sorted(touched_theme_ids)[:20],
            "refined_theme_ids": sorted(refined_theme_ids)[:20],
            "drift_chunk_keys": drift_chunk_keys[:20],
            "chunk_records": chunk_records,
        }

        # Runtime records for DynamicBench fallback / later query context sync.
        self.dhhs_branch_refinement_records[update_id] = out

        prev_checked = int((self.dhhs_branch_refinement_stats or {}).get("num_checked", 0) or 0)
        prev_avg = float((self.dhhs_branch_refinement_stats or {}).get("avg_branch_consistency_score", 0.0) or 0.0)
        total_checked = prev_checked + checked
        total_score = prev_avg * prev_checked + score_sum

        self.dhhs_branch_refinement_stats.update({
            "num_checked": total_checked,
            "num_refined": int((self.dhhs_branch_refinement_stats or {}).get("num_refined", 0) or 0) + refined,
            "num_branch_drift": int((self.dhhs_branch_refinement_stats or {}).get("num_branch_drift", 0) or 0) + drift,
            "avg_branch_consistency_score": round(float(total_score / max(1, total_checked)), 6),
            "last_update_id": update_id,
        })

        logger.info(
            f"[D-HHSRAG][branch_refinement] "
            f"update_id={update_id} checked={checked} refined={refined} "
            f"drift={drift} avg_score={avg_score:.4f}"
        )

        return out

    def _dhhs_compute_scv_for_update(
            self,
            *,
            update_id: str,
            new_chunk_to_entities: Dict[str, List[str]],
            new_chunk_texts: Optional[Dict[str, str]] = None,
            local_topology_update: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        D-HHSRAG Step 3:
        Structural Counterfactual Verification, SCV.

        最小版目标：
        - 不改变检索结果；
        - 只对动态新增 chunk / bridge / theme 打结构标签；
        - 后续 Step 4 再根据这些标签做动态证据净化。
        """
        records: Dict[str, Dict[str, Any]] = {}
        scv_explanations: List[Dict[str, Any]] = []
        valid_bridge = 0
        pseudo_bridge = 0
        conflict_path = 0
        new_chunk_texts = new_chunk_texts or {}
        new_dynamic_keys = {str(k).strip() for k in (new_chunk_to_entities or {}).keys() if str(k).strip()}
        stale_bridge_old_chunks_seen: Set[str] = set()

        for ck, ents in (new_chunk_to_entities or {}).items():
            ck = str(ck or "").strip()
            ents = [str(e).strip() for e in (ents or []) if str(e).strip()]
            if not ck:
                continue

            micro_ids = list((self.hhs_chunk_to_micro_he_ids or {}).get(ck, []) or [])
            theme_ids = list((self.hhs_chunk_to_theme_ids or {}).get(ck, []) or [])

            old_entity_support = 0
            dynamic_entity_support = 0
            bridge_like_entities = []

            for ent in ents:
                raw_version = (self.dhhs_dynamic_entity_versions or {}).get(ent, {})

                if isinstance(raw_version, dict):
                    is_dynamic_ent = bool(raw_version.get("dynamic", False))
                elif isinstance(raw_version, str):
                    # 当前实现里可能直接把 update_id 存成字符串
                    is_dynamic_ent = bool(raw_version.strip())
                else:
                    is_dynamic_ent = False
                # version = (self.dhhs_dynamic_entity_versions or {}).get(ent, {}) or {}
                # is_dynamic_ent = bool(version.get("dynamic", False))

                linked_chunks = list((self.entity_to_chunk_keys or {}).get(ent, []) or [])
                linked_chunks = [str(x) for x in linked_chunks if str(x)]

                # 当前 chunk 之外还有旧 chunk 支持，说明它不是孤立新增实体
                old_links = [x for x in linked_chunks if x != ck and x not in new_dynamic_keys]

                if old_links:
                    old_entity_support += 1
                    bridge_like_entities.append(ent)

                if is_dynamic_ent:
                    dynamic_entity_support += 1

            num_entities = len(set(ents))
            num_micro = len(micro_ids)
            num_theme = len(theme_ids)

            counterfactual=verify_bridge(ck,ents,self.entity_to_chunk_keys)
            closure_score=counterfactual['closure_before']
            if counterfactual['tested'] and counterfactual['closure_drop']>0:
                scv_label='valid_bridge';valid_bridge+=1
            elif counterfactual['tested']:
                scv_label='pseudo_bridge';pseudo_bridge+=1
            else:
                # No old structural target is not proof of conflict or false evidence.
                scv_label='unverified'

            # D-EVAL-2: detect stale bridge invalidation signals in dynamic text.
            # Synthetic and real update texts often express bridge replacement as
            # "now ... X, not Y" or "old bridge through Y should no longer be used".
            # The new chunk itself can be valid because it contains the new bridge,
            # but old chunks attached to Y should be marked for purification.
            chunk_text = str((new_chunk_texts or {}).get(ck, "") or "")
            low_text = chunk_text.lower()
            stale_entities: List[str] = []
            for ent in ents:
                ent_s = str(ent or "").strip()
                if not ent_s:
                    continue
                ent_l = ent_s.lower()
                stale_hit = (
                    f"not {ent_l}" in low_text
                    or f"old bridge through {ent_l}" in low_text
                    or f"{ent_l} should no longer be used" in low_text
                    or f"previous bridge through {ent_l}" in low_text
                )
                if stale_hit and bool(getattr(self.config.graph,'dhhs_allow_lexical_stale_suppression',False)):
                    stale_entities.append(ent_s)

            records[ck] = {
                "update_id": update_id,
                "chunk_key": ck,
                "entities": ents[:20],
                "micro_ids": micro_ids[:10],
                "theme_ids": theme_ids[:10],
                "bridge_like_entities": bridge_like_entities[:10],
                "old_entity_support": old_entity_support,
                "dynamic_entity_support": dynamic_entity_support,
                "num_entities": num_entities,
                "num_micro": num_micro,
                "num_theme": num_theme,
                "closure_score": closure_score,
                "counterfactual": counterfactual,
                "scv_reason": "local_entity_ablation_not_semantic_conflict",
                "scv_label": scv_label,
                "chunk_text_preview": chunk_text[:240],
                "stale_bridge_entities": stale_entities[:10],
            }
            scv_explanations.append({
                "update_id": update_id,
                "chunk_key": ck,
                "bridge_entity": counterfactual["bridge_entity"],
                "affected_chunks": [ck],
                "scv_label": scv_label,
                "scv_reason": "local_entity_ablation",
                "closure_before": counterfactual['closure_before'],
                "closure_after": counterfactual['closure_after'],
                "closure_drop": counterfactual['closure_drop'],
                "counterfactual_trials": counterfactual['trials'],
                "weight_before": 1.0,
                "weight_after": 1.05 if scv_label == "valid_bridge" else (
                    0.55 if scv_label == "pseudo_bridge" else 1.0),
                "weight_drop": 0.45 if scv_label == "pseudo_bridge" else 0.0,
                "dynamic_chunk_key": ck,
                "chunk_text_preview": chunk_text[:240],
            })
            # Add purification records for stale old bridge chunks. This is the
            # missing link that makes SCV suppress old paths instead of only
            # tagging newly inserted evidence.
            for stale_ent in stale_entities:
                linked_chunks = list((self.entity_to_chunk_keys or {}).get(stale_ent, []) or [])
                for old_ck in linked_chunks:
                    old_ck = str(old_ck or "").strip()
                    if not old_ck or old_ck == ck or old_ck in new_dynamic_keys:
                        continue
                    if old_ck in stale_bridge_old_chunks_seen:
                        continue
                    stale_bridge_old_chunks_seen.add(old_ck)
                    records[old_ck] = {
                        "update_id": update_id,
                        "chunk_key": old_ck,
                        "entities": [stale_ent],
                        "micro_ids": list((self.hhs_chunk_to_micro_he_ids or {}).get(old_ck, []) or [])[:10],
                        "theme_ids": list((self.hhs_chunk_to_theme_ids or {}).get(old_ck, []) or [])[:10],
                        "bridge_like_entities": [stale_ent],
                        "old_entity_support": 1,
                        "dynamic_entity_support": 0,
                        "num_entities": 1,
                        "num_micro": len((self.hhs_chunk_to_micro_he_ids or {}).get(old_ck, []) or []),
                        "num_theme": len((self.hhs_chunk_to_theme_ids or {}).get(old_ck, []) or []),
                        "closure_score": 0.05,
                        "scv_label": "conflict_path",
                        "stale_bridge_entity": stale_ent,
                        "stale_bridge_suppressed_by": ck,
                        "scv_reason": "stale_bridge_invalidated_by_dynamic_update",
                    }
                    scv_explanations.append({
                        "update_id": update_id,
                        "chunk_key": old_ck,
                        "bridge_entity": stale_ent,
                        "affected_chunks": [old_ck],
                        "scv_label": "conflict_path",
                        "scv_reason": "stale_bridge_invalidated_by_dynamic_update",
                        "closure_before": 0.05,
                        "closure_after": 0.0,
                        "closure_drop": 0.05,
                        "weight_before": 1.0,
                        "weight_after": 0.10,
                        "weight_drop": 0.90,
                        "dynamic_chunk_key": ck,
                        "stale_bridge_suppressed_by": ck,
                        "chunk_text_preview": str(new_chunk_texts.get(old_ck, "") or "")[:240],
                    })
                    conflict_path += 1

        scv_summary = {
            "mode": "structural_counterfactual_verification",
            "update_id": update_id,
            "num_checked": len(records),
            "num_valid_bridge": valid_bridge,
            "num_pseudo_bridge": pseudo_bridge,
            "num_conflict_path": conflict_path,
            "records": records,
            "explanations": scv_explanations,
        }

        self.dhhs_scv_records.update(records)
        self.dhhs_scv_stats.update({
            "num_scv_checked": int(self.dhhs_scv_stats.get("num_scv_checked", 0)) + len(records),
            "num_valid_bridge": int(self.dhhs_scv_stats.get("num_valid_bridge", 0)) + valid_bridge,
            "num_pseudo_bridge": int(self.dhhs_scv_stats.get("num_pseudo_bridge", 0)) + pseudo_bridge,
            "num_conflict_path": int(self.dhhs_scv_stats.get("num_conflict_path", 0)) + conflict_path,
            "last_update_id": update_id,
        })

        return scv_summary


    def _dhhs_build_dynamic_structural_annotations(
            self,
            *,
            update_id: str,
            new_chunk_to_entities: Dict[str, List[str]],
            local_topology_update: Optional[Dict[str, Any]] = None,
            branch_refinement: Optional[Dict[str, Any]] = None,
            scv_update: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        D-NEW-4.1:
        Dynamic Structural Annotation.

        目标：把 D-NEW-3 branch refinement 与 SCV 的结构判断转成 query/report 可读的动态结构标注。
        该函数只生成 annotation，不改变索引、超边、SCV、Dynamic-QSDS 主逻辑。
        """
        local_topology_update = dict(local_topology_update or {})
        branch_refinement = dict(branch_refinement or {})
        scv_update = dict(scv_update or {})
        new_chunk_to_entities = new_chunk_to_entities or {}

        branch_records = dict(branch_refinement.get("chunk_records", {}) or {})
        scv_records = dict(scv_update.get("records", {}) or {})
        new_theme_ids = {
            str(x or "").strip()
            for x in (local_topology_update.get("new_theme_ids", []) or [])
            if str(x or "").strip()
        }

        def _label_update_reason(br: Dict[str, Any], scv: Dict[str, Any]) -> str:
            if bool(br.get("refined", False)):
                return "branch_refinement"
            if bool(br.get("branch_drift", False)):
                return "branch_drift_detected"
            if str(scv.get("scv_label", "") or "") == "conflict_path":
                return "conflict_or_stale_path"
            if str(scv.get("scv_label", "") or "") == "pseudo_bridge":
                return "pseudo_bridge_risk"
            tids = set(str(x or "").strip() for x in (scv.get("theme_ids", []) or []) if str(x or "").strip())
            if tids & new_theme_ids:
                return "new_dynamic_theme"
            return "dynamic_evidence_update"

        def _label_bridge_role(br: Dict[str, Any], scv: Dict[str, Any]) -> str:
            if scv.get("stale_bridge_entity") or scv.get("stale_bridge_suppressed_by"):
                return "stale_bridge"
            label = str(scv.get("scv_label", "") or "")
            if label == "valid_bridge":
                return "valid_dynamic_bridge"
            if label == "pseudo_bridge":
                return "pseudo_bridge"
            if label == "conflict_path":
                return "conflict_bridge"
            if bool(br.get("refined", False)):
                return "refined_branch_bridge"
            return "dynamic_support"

        chunk_keys = set(str(k or "").strip() for k in (new_chunk_to_entities or {}).keys() if str(k or "").strip())
        chunk_keys.update(str(k or "").strip() for k in branch_records.keys() if str(k or "").strip())
        chunk_keys.update(str(k or "").strip() for k in scv_records.keys() if str(k or "").strip())

        annotations: Dict[str, Dict[str, Any]] = {}
        label_hist: Dict[str, int] = {}
        scv_hist: Dict[str, int] = {}
        branch_role_hist: Dict[str, int] = {}

        for ck in sorted(chunk_keys):
            ents = [str(e).strip() for e in (new_chunk_to_entities.get(ck, []) or []) if str(e).strip()]
            br = dict(branch_records.get(ck, {}) or {})
            scv = dict(scv_records.get(ck, {}) or {})
            scv_label = str(scv.get("scv_label", "unknown") or "unknown")
            update_reason = _label_update_reason(br, scv)
            bridge_role = _label_bridge_role(br, scv)
            branch_score = float(br.get("branch_consistency_score", 0.0) or 0.0)
            refined = bool(br.get("refined", False))
            drift = bool(br.get("branch_drift", False))
            best_theme = str(br.get("best_theme_id", "") or "")
            current_theme = str(br.get("current_theme_id", "") or "")

            support_relation = "stable_dynamic_support"
            if refined:
                support_relation = "refined_theme_assignment"
            elif drift:
                support_relation = "branch_drift_guard"
            elif scv_label == "valid_bridge":
                support_relation = "structurally_valid_bridge"
            elif scv_label == "pseudo_bridge":
                support_relation = "pseudo_bridge_candidate"
            elif scv_label == "conflict_path":
                support_relation = "conflict_or_stale_path"

            evidence_note_parts = []
            if refined:
                evidence_note_parts.append(f"refined {current_theme or 'unknown'} -> {best_theme or 'unknown'}")
            if drift:
                evidence_note_parts.append("branch drift detected")
            if scv_label and scv_label != "unknown":
                evidence_note_parts.append(f"SCV={scv_label}")
            if not evidence_note_parts:
                evidence_note_parts.append("dynamic structural evidence annotated")

            ann = {
                "update_id": update_id,
                "chunk_key": ck,
                "annotation_type": "dynamic_structural_annotation",
                "update_reason": update_reason,
                "support_relation": support_relation,
                "bridge_role": bridge_role,
                "branch_consistency": round(branch_score, 6),
                "branch_refined": refined,
                "branch_drift": drift,
                "scv_status": scv_label,
                "best_theme_id": best_theme,
                "current_theme_id": current_theme,
                "theme_ids": list((scv.get("theme_ids", []) or br.get("assigned_theme_ids_after", []) or []))[:10],
                "micro_ids": list((scv.get("micro_ids", []) or br.get("micro_ids", []) or []))[:10],
                "entities_sample": ents[:20] or list((scv.get("entities", []) or br.get("entities_sample", []) or []))[:20],
                "evidence_note": "; ".join(evidence_note_parts),
            }
            annotations[ck] = ann
            label_hist[update_reason] = label_hist.get(update_reason, 0) + 1
            scv_hist[scv_label] = scv_hist.get(scv_label, 0) + 1
            branch_role_hist[bridge_role] = branch_role_hist.get(bridge_role, 0) + 1

        out = {
            "enabled": True,
            "visible": bool(annotations),
            "mode": "dynamic_structural_annotation",
            "update_id": update_id,
            "num_annotations": len(annotations),
            "annotation_visible": bool(annotations),
            "annotation_label_hist": label_hist,
            "scv_status_hist": scv_hist,
            "bridge_role_hist": branch_role_hist,
            "annotations": annotations,
            "annotation_preview": list(annotations.values())[:5],
        }

        self.dhhs_dynamic_structural_annotations[update_id] = out
        prev_count = int((self.dhhs_dynamic_structural_annotation_stats or {}).get("num_annotations", 0) or 0)
        prev_updates = int((self.dhhs_dynamic_structural_annotation_stats or {}).get("num_updates", 0) or 0)
        self.dhhs_dynamic_structural_annotation_stats.update({
            "num_updates": prev_updates + 1,
            "num_annotations": prev_count + len(annotations),
            "last_update_id": update_id,
            "last_annotation_count": len(annotations),
        })
        logger.info(
            f"[D-HHSRAG][dynamic-annotation] "
            f"update_id={update_id} annotations={len(annotations)} "
            f"labels={label_hist}"
        )
        return out

    def _dhhs_build_dynamic_evidence_filter(
            self,
            *,
            update_id: str,
            scv_update: Dict[str, Any],
    ) -> Dict[str, Any]:
        records = (scv_update or {}).get("records", {}) or {}

        filter_map = {}
        stats = {
            "num_valid_bridge": 0,
            "num_pseudo_bridge": 0,
            "num_conflict_path": 0,
            "num_filtered": 0,
            "num_downweighted": 0,
        }

        for ck, rec in records.items():
            label = str((rec or {}).get("scv_label", "") or "")
            closure_score = float((rec or {}).get("closure_score", 0.0) or 0.0)

            if label == "valid_bridge":
                action = "keep"
                weight = 1.05
                stats["num_valid_bridge"] += 1
            elif label == "pseudo_bridge":
                action = "downweight"
                weight = 0.55
                stats["num_pseudo_bridge"] += 1
                stats["num_downweighted"] += 1
            elif label == "conflict_path":
                action = "filter"
                weight = 0.10
                stats["num_conflict_path"] += 1
                stats["num_filtered"] += 1
            else:
                action = "keep"
                weight = 1.0

            # filter_map[str(ck)] = {
            #     "update_id": update_id,
            #     "chunk_key": str(ck),
            #     "scv_label": label,
            #     "closure_score": closure_score,
            #     "purification_action": action,
            #     "dynamic_evidence_weight": weight,
            # }
            filter_map[str(ck)] = {
                "update_id": update_id,
                "chunk_key": str(ck),
                "scv_label": label,
                "closure_score": closure_score,
                "purification_action": action,
                "dynamic_evidence_weight": weight,
                "scv_reason": str((rec or {}).get("scv_reason", "") or ""),
                "bridge_entity": str(
                    (rec or {}).get("stale_bridge_entity", "")
                    or ((rec or {}).get("bridge_like_entities", [""])[0] if (rec or {}).get(
                        "bridge_like_entities") else "")
                ),
                "weight_before": 1.0,
                "weight_after": float(weight),
                "closure_before": float(closure_score),
                "closure_after": float((rec.get('counterfactual') or {}).get('closure_after',closure_score)),
                "closure_drop": float((rec.get('counterfactual') or {}).get('closure_drop',0.0)),
                "stale_bridge_suppressed_by": str((rec or {}).get("stale_bridge_suppressed_by", "") or ""),
            }

        return {
            "mode": "dynamic_evidence_purification",
            "update_id": update_id,
            "num_records": len(filter_map),
            "stats": stats,
            "filter_map": filter_map,
        }

    def _register_hhs_routeb_context(self) -> None:
        if not getattr(self, "retriever_context", None):
            return
        self.retriever_context.register_context("entity_to_chunk_keys", self.entity_to_chunk_keys)
        self.retriever_context.register_context("entity_df", getattr(self, "entity_df", {}))
        self.retriever_context.register_context("hhs_chunk_to_micro_he_ids", self.hhs_chunk_to_micro_he_ids)
        self.retriever_context.register_context("hhs_micro_he_to_chunks", self.hhs_micro_he_to_chunks)
        self.retriever_context.register_context("hhs_entity_to_micro_he_ids", self.hhs_entity_to_micro_he_ids)
        self.retriever_context.register_context("hhs_theme_hyperedges", self.hhs_theme_hyperedges)
        self.retriever_context.register_context("hhs_theme_to_chunks", self.hhs_theme_to_chunks)
        self.retriever_context.register_context("hhs_chunk_to_theme_ids", self.hhs_chunk_to_theme_ids)
        self.retriever_context.register_context("hhs_chunk_to_entities", self.hhs_chunk_to_entities)

    def _register_dhhs_dynamic_context(self) -> None:
        if not getattr(self, "retriever_context", None):
            return
        self.retriever_context.register_context("dhhs_dynamic_update_history", getattr(self, "dhhs_dynamic_update_history", []))
        self.retriever_context.register_context("dhhs_dynamic_chunk_versions", getattr(self, "dhhs_dynamic_chunk_versions", {}))
        self.retriever_context.register_context("dhhs_dynamic_entity_versions", getattr(self, "dhhs_dynamic_entity_versions", {}))
        self.retriever_context.register_context("dhhs_dynamic_index_stats", getattr(self, "dhhs_dynamic_index_stats", {}))
        self.retriever_context.register_context(
            "dhhs_dynamic_evidence_filter",
            getattr(self, "dhhs_dynamic_evidence_filter", {}),
        )

        self.retriever_context.register_context(
            "dhhs_dynamic_evidence_filter_stats",
            getattr(self, "dhhs_dynamic_evidence_filter_stats", {}),
        )

        self.retriever_context.register_context(
            "dhhs_scv_explanations",
            getattr(self, "dhhs_scv_explanations", []),
        )


        self.retriever_context.register_context(
            "dhhs_dynamic_structural_annotations",
            getattr(self, "dhhs_dynamic_structural_annotations", {}),
        )
        self.retriever_context.register_context(
            "dhhs_dynamic_structural_annotation_stats",
            getattr(self, "dhhs_dynamic_structural_annotation_stats", {}),
        )

    def _refresh_active_querier_dynamic_context(self) -> None:
        q = getattr(self, "_querier", None)
        if q is None:
            return
        refresh_fn = getattr(q, "refresh_dynamic_context_from_retriever_context", None)
        if callable(refresh_fn):
            try:
                refresh_fn()
                return
            except Exception as e:
                logger.warning(f"[D-HHSRAG] querier dynamic refresh failed, fallback to direct attrs: {e}")
        for name in (
            "entity_to_chunk_keys", "entity_df",
            "hhs_chunk_to_micro_he_ids", "hhs_micro_he_to_chunks", "hhs_entity_to_micro_he_ids",
            "hhs_theme_hyperedges", "hhs_theme_to_chunks", "hhs_chunk_to_theme_ids", "hhs_chunk_to_entities",
            "dhhs_dynamic_update_history", "dhhs_dynamic_chunk_versions", "dhhs_dynamic_entity_versions","dhhs_dynamic_index_stats",
            "dhhs_dynamic_evidence_filter", "dhhs_dynamic_evidence_filter_stats", "dhhs_scv_explanations",
            "dhhs_dynamic_structural_annotations", "dhhs_dynamic_structural_annotation_stats",
        ):
            try:
                setattr(q, name, getattr(self, name))
            except Exception:
                pass
        router = getattr(q, "retrieval_router", None)
        if router is not None:
            for name in (
                "entity_to_chunk_keys", "entity_df",
                "hhs_theme_to_chunks", "hhs_chunk_to_micro_he_ids",
            ):
                try:
                    setattr(router, name, getattr(self, name))
                except Exception:
                    pass

    # async def query(self, query):
    #     """
    #     通过调用 querier 执行查询（querier 由 _build_retriever_context 创建）。
    #     """
    #     self._querier = get_query(self.config.retriever.query_type, self.config.query, self.retriever_context,
    #                               self.graph)
    #     response = await self._querier.query(query)
    #     return response

    def _get_system_overhead_profiler(self):
        """Return a lazy-created system overhead profiler, if available."""
        if getattr(self, "system_overhead_profiler", None) is None and SystemOverheadProfiler is not None:
            self.system_overhead_profiler = SystemOverheadProfiler()
        return getattr(self, "system_overhead_profiler", None)

    def get_system_overhead_profile(self) -> Dict[str, Any]:
        """Return paper-facing system overhead profile for static/dynamic evaluation."""
        profiler = self._get_system_overhead_profiler()
        if profiler is not None:
            try:
                self.hhs_system_overhead_profile = profiler.to_dict()
            except Exception:
                pass
        return dict(getattr(self, "hhs_system_overhead_profile", {}) or {})

    async def query(self, query: str):
        """
        通过调用 querier 执行查询（querier 由 _build_retriever_context 创建）。
        避免每次 query 重新实例化 Query 导致 retriever_context 缺失。
        """
        if self._querier is None:
            await self._build_retriever_context()
        return await self._querier.query(query)

    async def query_with_details(self, query: str):
        """
        Return full structured query result instead of plain answer string.
        Used by DynamicRunner / evaluation pipeline.
        """
        if self._querier is None:
            await self._build_retriever_context()

        self._querier._manifest_evidence_qa = bool(getattr(self, "_manifest_evidence_qa", False))
        self._querier._manifest_document_registry = getattr(self, "_manifest_document_registry", None)

        if hasattr(self._querier, "query_with_details"):
            out = await self._querier.query_with_details(query)
            if isinstance(out, dict):
                out.setdefault("system_overhead_profile", self.get_system_overhead_profile())
            return out

        answer = await self._querier.query(query)

        dynamic_qsds = getattr(
            self._querier,
            "_last_dhhs_dynamic_subgraph_qsds",
            {}
        ) or {}

        return {
            "pred_answer": str(answer or ""),
            "dhhs_dynamic_subgraph_qsds": dynamic_qsds,
            "dhhs_dynamic_structural_annotation": getattr(self._querier, "_last_dhhs_dynamic_structural_annotation", {}) or {},
            "dhhs_scv_explanations": getattr(self._querier, "_last_dhhs_scv_explanations", []) or [],
            "system_overhead_profile": self.get_system_overhead_profile(),
        }
    # =====================================================
    # Phase 6: Application-facing Query Output Schema
    # =====================================================

    def _app_jsonable(self, obj: Any):
        """
        将 Core 内部对象尽量转换为前端 / FastAPI 可 JSON 序列化对象。
        """
        if obj is None:
            return None

        if isinstance(obj, (str, int, float, bool)):
            return obj

        if isinstance(obj, dict):
            return {
                str(k): self._app_jsonable(v)
                for k, v in obj.items()
            }

        if isinstance(obj, (list, tuple, set)):
            return [self._app_jsonable(x) for x in obj]

        if hasattr(obj, "to_dict") and callable(getattr(obj, "to_dict")):
            try:
                return self._app_jsonable(obj.to_dict())
            except Exception:
                pass

        try:
            from dataclasses import asdict, is_dataclass
            if is_dataclass(obj):
                return self._app_jsonable(asdict(obj))
        except Exception:
            pass

        return str(obj)

    def _app_safe_float(self, value: Any, default: float = 0.0) -> float:
        try:
            return float(value)
        except Exception:
            return float(default)

    def _app_safe_int(self, value: Any, default: int = 0) -> int:
        try:
            return int(float(value))
        except Exception:
            return int(default)

    def _app_preview(self, text: Any, max_chars: int = 240) -> str:
        s = str(text or "").replace("\r", " ").replace("\n", " ")
        s = re.sub(r"\s+", " ", s).strip()
        if len(s) <= max_chars:
            return s
        return s[:max_chars].rstrip() + "..."

    def _app_as_list(self, value: Any) -> List[Any]:
        if value is None:
            return []
        if isinstance(value, list):
            return value
        if isinstance(value, (tuple, set)):
            return list(value)
        if value == "":
            return []
        return [value]

    def _app_extract_answer(self, raw: Any) -> str:
        if isinstance(raw, str):
            return raw

        if not isinstance(raw, dict):
            return str(raw or "")

        for key in (
            "answer",
            "pred_answer",
            "final_answer",
            "output",
            "response",
        ):
            val = str(raw.get(key, "") or "").strip()
            if val:
                return val

        app = raw.get("application_response")
        if isinstance(app, dict):
            return str(app.get("answer", app.get("pred_answer", "")) or "")

        return ""

    def _app_extract_text_from_record(self, rec: Any) -> str:
        if isinstance(rec, str):
            return rec

        if not isinstance(rec, dict):
            return str(rec or "")

        for key in (
            "text",
            "chunk_text",
            "content",
            "passage",
            "source_text",
            "source_text_preview",
            "preview",
            "summary",
            "description",
        ):
            val = str(rec.get(key, "") or "").strip()
            if val:
                return val

        chunk_obj = rec.get("chunk")
        if isinstance(chunk_obj, dict):
            for key in ("text", "content", "chunk_text", "passage"):
                val = str(chunk_obj.get(key, "") or "").strip()
                if val:
                    return val

        return ""

    def _app_normalize_evidence_record(
            self,
            rec: Any,
            *,
            source_view: str,
            rank: int,
    ) -> Dict[str, Any]:
        """
        将 Core 输出中的各种 evidence / summary / chunk record
        标准化为前端可消费 evidence item。
        """
        if isinstance(rec, dict):
            raw = dict(rec)
        elif isinstance(rec, (list, tuple)) and len(rec) > 0:
            raw = {
                "chunk_key": str(rec[0]),
                "score": rec[1] if len(rec) > 1 else 0.0,
            }
        else:
            raw = {
                "text": str(rec or ""),
                "score": 0.0,
            }

        chunk_key = str(
            raw.get("chunk_key")
            or raw.get("chunk_id")
            or raw.get("key")
            or raw.get("id")
            or ""
        ).strip()

        page_key = str(raw.get("page_key", "") or "").strip()
        entity = str(raw.get("entity", raw.get("subject", "")) or "").strip()
        title = str(raw.get("title", raw.get("page_title", "")) or "").strip()

        text = self._app_extract_text_from_record(raw)

        score = self._app_safe_float(
            raw.get(
                "score",
                raw.get(
                    "final_score",
                    raw.get(
                        "fused_score",
                        raw.get(
                            "reasoning_score",
                            raw.get(
                                "similarity",
                                raw.get("record_score", 0.0),
                            ),
                        ),
                    ),
                ),
            ),
            0.0,
        )

        record_id = str(
            raw.get("record_id")
            or raw.get("id")
            or chunk_key
            or page_key
            or entity
            or f"{source_view}_{rank}"
        )

        source_views = raw.get("source_views")
        if not isinstance(source_views, list):
            source_views = [source_view]

        return {
            "id": record_id,
            "rank": self._app_safe_int(raw.get("rank", rank), rank),

            "source_view": source_view,
            "source_views": source_views,
            "record_type": source_view,

            "chunk_key": chunk_key,
            "page_key": page_key,
            "entity": entity,
            "title": title,

            "score": round(score, 6),
            "text": text[:2000],
            "preview": self._app_preview(text, max_chars=240),

            "contains_support": bool(raw.get("contains_support", False)),
            "contains_answer": bool(raw.get("contains_answer", False)),
            "is_dynamic": bool(
                raw.get("is_dynamic")
                or raw.get("dynamic")
                or raw.get("dhhs_dynamic_materialized")
            ),

            "reasoning": {
                "reasoning_score": self._app_safe_float(raw.get("reasoning_score", 0.0), 0.0),
                "path_count": self._app_safe_int(raw.get("path_count", 0), 0),
                "support_seed_entities": self._app_as_list(raw.get("support_seed_entities")),
                "support_theme_ids": self._app_as_list(raw.get("support_theme_ids")),
                "support_micro_ids": self._app_as_list(raw.get("support_micro_ids")),
            },

            "dynamic_meta": {
                "update_id": str(raw.get("update_id", "") or ""),
                "label": str(raw.get("dhhs_dynamic_evidence_label", raw.get("scv_label", "")) or ""),
                "action": str(raw.get("dhhs_dynamic_evidence_action", "") or ""),
                "weight": raw.get("dhhs_dynamic_evidence_weight", None),
            },

            "raw_meta": self._app_jsonable({
                k: v
                for k, v in raw.items()
                if k not in {
                    "text",
                    "chunk_text",
                    "content",
                    "passage",
                    "source_text",
                    "source_text_preview",
                    "reasoning_paths",
                    "chunk",
                }
            }),
        }

    def _app_collect_from_path(self, root: Dict[str, Any], path: List[str], default=None):
        cur = root
        for key in path:
            if not isinstance(cur, dict):
                return default
            cur = cur.get(key)
        return cur if cur is not None else default

    def _app_collect_evidence(self, raw: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        从 query_with_details() 的输出中收集 evidence。
        注意：这里面向 GraphRAG 外层，所以同时兼容：
        - 顶层 records
        - retrieval_summary
        - routeb_summary
        - public_summary
        - answering_summary 中的 evidence_items
        """
        if not isinstance(raw, dict):
            return []

        evidence_sources = [
            # 如果 HhsQuery 后续直接暴露 raw records，这里能直接吃到
            ("fused", raw.get("fused_chunk_records")),
            ("reasoning", raw.get("reasoning_chunk_records")),
            ("routeb_support", raw.get("routeb_support_chunk_records")),
            ("retry_support", raw.get("retry_support_chunk_records")),
            ("structure", raw.get("structure_chunk_records")),
            ("theme", raw.get("theme_chunk_records")),
            ("micro", raw.get("micro_chunk_records")),
            ("global", raw.get("global_chunk_records")),
            ("local", raw.get("local_chunk_records")),
            ("ranked_final", raw.get("ranked_final")),

            # 当前 QueryRunResult 更常见的是 summary 结构
            ("top_final", self._app_collect_from_path(raw, ["retrieval_summary", "top_final_chunks"], [])),
            ("top_global", self._app_collect_from_path(raw, ["retrieval_summary", "top_global_chunks"], [])),
            ("top_local", self._app_collect_from_path(raw, ["retrieval_summary", "top_local_chunks"], [])),

            # RouteB summary 兜底
            ("routeb_structure", self._app_collect_from_path(raw, ["routeb_summary", "top_structure_chunks"], [])),
            ("routeb_reasoning", self._app_collect_from_path(raw, ["routeb_summary", "top_reasoning_chunks"], [])),
            ("routeb_support", self._app_collect_from_path(raw, ["routeb_summary", "top_support_chunks"], [])),

            # Answering evidence 兜底
            ("answering_evidence", self._app_collect_from_path(raw, ["answering_summary", "evidence_items"], [])),
            ("answering_selected_pages", self._app_collect_from_path(raw, ["answering_summary", "selected_page_items"], [])),

            # legacy
            ("evidence", raw.get("evidence")),
            ("final_support", raw.get("final_support")),
            ("supporting_evidence", raw.get("supporting_evidence")),
        ]

        merged: Dict[str, Dict[str, Any]] = {}
        order: List[str] = []

        for source_view, records in evidence_sources:
            if not isinstance(records, list):
                continue

            for idx, rec in enumerate(records, start=1):
                item = self._app_normalize_evidence_record(
                    rec,
                    source_view=source_view,
                    rank=idx,
                )

                # 没文本、没 key 的空项不展示
                if not (
                    item.get("text")
                    or item.get("preview")
                    or item.get("chunk_key")
                    or item.get("page_key")
                    or item.get("entity")
                ):
                    continue

                dedup_key = (
                    item.get("chunk_key")
                    or item.get("page_key")
                    or item.get("entity")
                    or item.get("id")
                    or f"{source_view}_{idx}"
                )

                if dedup_key not in merged:
                    merged[dedup_key] = item
                    order.append(dedup_key)
                else:
                    old = merged[dedup_key]

                    old_views = old.get("source_views", []) or []
                    if source_view not in old_views:
                        old_views.append(source_view)
                    old["source_views"] = old_views

                    old["score"] = max(
                        self._app_safe_float(old.get("score", 0.0), 0.0),
                        self._app_safe_float(item.get("score", 0.0), 0.0),
                    )

                    old["contains_support"] = bool(
                        old.get("contains_support", False)
                        or item.get("contains_support", False)
                    )
                    old["contains_answer"] = bool(
                        old.get("contains_answer", False)
                        or item.get("contains_answer", False)
                    )
                    old["is_dynamic"] = bool(
                        old.get("is_dynamic", False)
                        or item.get("is_dynamic", False)
                    )

                    if len(str(item.get("text", ""))) > len(str(old.get("text", ""))):
                        old["text"] = item.get("text", "")
                        old["preview"] = item.get("preview", "")

        return [merged[k] for k in order][:80]

    def _app_normalize_path_record(
            self,
            path: Any,
            *,
            source: str,
            rank: int,
            fallback_chunk_key: str = "",
    ) -> Dict[str, Any]:
        if isinstance(path, dict):
            raw = dict(path)
        else:
            raw = {
                "preview": str(path or ""),
            }

        chunk_key = str(
            raw.get("chunk_key")
            or raw.get("target_chunk")
            or raw.get("target_chunk_key")
            or fallback_chunk_key
            or ""
        ).strip()

        seed_entities = self._app_as_list(
            raw.get("seed_entities")
            or raw.get("seed_entity")
            or raw.get("support_seed_entities")
            or raw.get("matched_entity_keys")
        )

        theme_ids = self._app_as_list(
            raw.get("theme_ids")
            or raw.get("theme_id")
            or raw.get("support_theme_ids")
        )

        micro_ids = self._app_as_list(
            raw.get("micro_ids")
            or raw.get("micro_id")
            or raw.get("support_micro_ids")
        )

        score = self._app_safe_float(
            raw.get(
                "path_score",
                raw.get(
                    "score",
                    raw.get("reasoning_score", raw.get("reasoning_chunk_score", 0.0)),
                ),
            ),
            0.0,
        )

        path_id = str(
            raw.get("path_id")
            or f"{source}_{rank}_{chunk_key or 'path'}"
        )

        preview_text = (
            raw.get("text")
            or raw.get("chunk_text")
            or raw.get("preview")
            or raw.get("source_text_preview")
            or ""
        )

        return {
            "path_id": path_id,
            "rank": rank,
            "source": source,
            "path_type": str(raw.get("path_type", "entity-theme-micro-chunk") or "entity-theme-micro-chunk"),

            "seed_entities": [str(x) for x in seed_entities if str(x).strip()],
            "theme_ids": [str(x) for x in theme_ids if str(x).strip()],
            "micro_ids": [str(x) for x in micro_ids if str(x).strip()],
            "chunk_key": chunk_key,

            "score": round(score, 6),
            "focus_coverage": self._app_safe_float(raw.get("focus_coverage", 0.0), 0.0),
            "relation_hit_score": self._app_safe_float(raw.get("relation_hit_score", 0.0), 0.0),
            "bridge_hit_score": self._app_safe_float(raw.get("bridge_hit_score", 0.0), 0.0),

            "preview": self._app_preview(preview_text, max_chars=240),
            "raw_path": self._app_jsonable(raw),
        }

    def _app_collect_paths(self, raw: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        从 query_with_details() 输出中收集 path。
        优先 RouteB summary / reasoning path；若没有，则用 dynamic_qsds selected records 合成。
        """
        if not isinstance(raw, dict):
            return []

        paths: List[Dict[str, Any]] = []
        seen = set()

        def add_path(path_obj: Any, source: str, fallback_chunk_key: str = "") -> None:
            item = self._app_normalize_path_record(
                path_obj,
                source=source,
                rank=len(paths) + 1,
                fallback_chunk_key=fallback_chunk_key,
            )

            sig = (
                item.get("chunk_key", ""),
                tuple(item.get("seed_entities", []) or []),
                tuple(item.get("theme_ids", []) or []),
                tuple(item.get("micro_ids", []) or []),
                item.get("source", ""),
                item.get("preview", ""),
            )

            if sig in seen:
                return

            if not (
                item.get("seed_entities")
                or item.get("theme_ids")
                or item.get("micro_ids")
                or item.get("chunk_key")
                or item.get("preview")
            ):
                return

            seen.add(sig)
            paths.append(item)

        # 顶层 path 字段兼容
        for key in ("path", "reasoning_path", "top_reasoning_path"):
            val = raw.get(key)
            if isinstance(val, list) and val:
                # 如果是 List[str]，合成一条 legacy path
                if all(not isinstance(x, dict) for x in val):
                    add_path(
                        {
                            "seed_entities": [str(x) for x in val[:-1]],
                            "chunk_key": str(val[-1]) if val else "",
                            "preview": " → ".join(str(x) for x in val),
                            "path_type": "legacy-linear-path",
                        },
                        source=key,
                    )
                else:
                    for p in val:
                        add_path(p, source=key)

        # RouteB summary path
        routeb_summary = raw.get("routeb_summary", {}) or {}
        if isinstance(routeb_summary, dict):
            for key in (
                "top_reasoning_paths",
                "top_reasoning_paths_debug",
                "reasoning_paths_kept",
                "reasoning_paths_raw",
            ):
                for p in routeb_summary.get(key, []) or []:
                    add_path(p, source=f"routeb_summary.{key}")

        # 顶层 reasoning paths
        for key in ("top_reasoning_paths", "reasoning_paths_kept", "reasoning_paths_raw"):
            for p in raw.get(key, []) or []:
                add_path(p, source=key)

        # evidence 中如果带 support_*，也可以合成 path
        for ev in self._app_collect_evidence(raw):
            reasoning = ev.get("reasoning", {}) or {}
            if (
                reasoning.get("support_seed_entities")
                or reasoning.get("support_theme_ids")
                or reasoning.get("support_micro_ids")
            ):
                add_path(
                    {
                        "chunk_key": ev.get("chunk_key", ""),
                        "support_seed_entities": reasoning.get("support_seed_entities", []),
                        "support_theme_ids": reasoning.get("support_theme_ids", []),
                        "support_micro_ids": reasoning.get("support_micro_ids", []),
                        "reasoning_score": reasoning.get("reasoning_score", ev.get("score", 0.0)),
                        "preview": ev.get("preview", ""),
                        "path_type": "evidence-support-path",
                    },
                    source="evidence_support",
                    fallback_chunk_key=ev.get("chunk_key", ""),
                )

        # Dynamic-QSDS selected records 兜底
        dynamic_qsds = raw.get("dhhs_dynamic_subgraph_qsds", {}) or {}
        if not dynamic_qsds:
            dynamic_qsds = self._app_collect_from_path(raw, ["routeb_summary", "dhhs_dynamic_subgraph_qsds"], {}) or {}

        if isinstance(dynamic_qsds, dict):
            for rec in dynamic_qsds.get("selected_dynamic_records", []) or []:
                if not isinstance(rec, dict):
                    continue
                add_path(
                    {
                        "seed_entities": [rec.get("subject", "")],
                        "theme_ids": rec.get("theme_ids", []),
                        "micro_ids": rec.get("micro_ids", []),
                        "chunk_key": rec.get("chunk_key", ""),
                        "score": rec.get("score", rec.get("dynamic_score", 0.0)),
                        "preview": rec.get("chunk_text_preview", ""),
                        "path_type": "dynamic-qSDS-selected-record",
                    },
                    source="dynamic_qsds.selected_dynamic_records",
                )

        paths.sort(
            key=lambda x: self._app_safe_float(x.get("score", 0.0), 0.0),
            reverse=True,
        )

        return paths[:100]

    def _app_collect_subgraph(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        """
        构建前端子图展示结构。
        注意：如果 query_with_details 没有暴露 raw records，则从 evidence 按 source_view 重组。
        """
        evidence = self._app_collect_evidence(raw)

        subgraph: Dict[str, Any] = {}
        counts: Dict[str, int] = {}

        for item in evidence:
            source_views = item.get("source_views", []) or [item.get("source_view", "unknown")]
            for view in source_views:
                view = str(view or "unknown")
                bucket = subgraph.setdefault(view, [])
                bucket.append(item)

        for key, val in subgraph.items():
            if isinstance(val, list):
                counts[key] = len(val)
                subgraph[key] = val[:30]

        subgraph["counts"] = counts

        subgraph["ranked"] = self._app_jsonable({
            "ranked_final": raw.get("ranked_final", []) if isinstance(raw, dict) else [],
            "retrieval_summary_top_final": self._app_collect_from_path(raw, ["retrieval_summary", "top_final_chunks"], []) if isinstance(raw, dict) else [],
            "routeb_top_structure": self._app_collect_from_path(raw, ["routeb_summary", "top_structure_chunks"], []) if isinstance(raw, dict) else [],
        })

        return subgraph

    def _app_collect_dynamic(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(raw, dict):
            return {}

        return {
            "qsds": self._app_jsonable(
                raw.get("dhhs_dynamic_subgraph_qsds")
                or self._app_collect_from_path(raw, ["routeb_summary", "dhhs_dynamic_subgraph_qsds"], {})
                or self._app_collect_from_path(raw, ["public_summary", "dhhs_dynamic_subgraph_qsds"], {})
                or {}
            ),
            "selectivity": self._app_jsonable(
                raw.get("dhhs_dynamic_selectivity")
                or self._app_collect_from_path(raw, ["routeb_summary", "dhhs_dynamic_selectivity"], {})
                or self._app_collect_from_path(raw, ["public_summary", "dhhs_dynamic_selectivity"], {})
                or {}
            ),
            "prrr": self._app_jsonable(
                raw.get("dhhs_dynamic_prrr")
                or self._app_collect_from_path(raw, ["routeb_summary", "dhhs_dynamic_prrr"], {})
                or self._app_collect_from_path(raw, ["public_summary", "dhhs_dynamic_prrr"], {})
                or {}
            ),
            "structural_annotation": self._app_jsonable(
                raw.get("dhhs_dynamic_structural_annotation")
                or self._app_collect_from_path(raw, ["routeb_summary", "dhhs_dynamic_structural_annotation"], {})
                or self._app_collect_from_path(raw, ["public_summary", "dhhs_dynamic_structural_annotation"], {})
                or {}
            ),
            "structural_decision": self._app_jsonable(
                raw.get("dhhs_dynamic_structural_decision")
                or self._app_collect_from_path(raw, ["routeb_summary", "dhhs_dynamic_structural_decision"], {})
                or self._app_collect_from_path(raw, ["public_summary", "dhhs_dynamic_structural_decision"], {})
                or {}
            ),
            "scv_explanations": self._app_jsonable(
                raw.get("dhhs_scv_explanations")
                or self._app_collect_from_path(raw, ["routeb_summary", "dhhs_scv_explanations"], [])
                or self._app_collect_from_path(raw, ["public_summary", "dhhs_scv_explanations"], [])
                or []
            ),
            "attribute_update_override": self._app_jsonable(
                raw.get("dhhs_attribute_update_override")
                or self._app_collect_from_path(raw, ["public_summary", "dhhs_attribute_update_override"], {})
                or {}
            ),
        }
    def _app_clean_unit_text(self, text: Any) -> str:
        """
        清洗应用层展示文本，只保留 Unit 后面的事实句。
        """
        s = str(text or "").replace("\r", " ").replace("\n", " ")
        s = re.sub(r"\s+", " ", s).strip()

        m = re.search(r"\bUnit:\s*\d+\s*(.*)$", s, flags=re.IGNORECASE)
        if m:
            return m.group(1).strip()

        m = re.search(r"\bUnit\s+\d+\s*(.*)$", s, flags=re.IGNORECASE)
        if m:
            return m.group(1).strip()

        return s


    def _app_short_text(self, text: Any, max_chars: int = 90) -> str:
        s = self._app_clean_unit_text(text)
        if len(s) <= max_chars:
            return s
        return s[:max_chars].rstrip() + "..."


    def _app_get_hhs_mapping(self, attr_name: str) -> Dict[str, Any]:
        """
        从 GraphRAG 或 _querier 上读取 HHS-RAG 结构映射。
        这样即使部分映射挂在 querier 上，也能被 application 子图构造使用。
        """
        obj = getattr(self, attr_name, None)
        if isinstance(obj, dict):
            return obj

        q = getattr(self, "_querier", None)
        obj = getattr(q, attr_name, None) if q is not None else None
        if isinstance(obj, dict):
            return obj

        return {}


    def _app_lookup_mapping(self, mapping: Dict[str, Any], key: Any, default=None):
        """
        兼容 key 为 str / 原始类型的映射读取。
        """
        if default is None:
            default = []

        if not isinstance(mapping, dict):
            return default

        if key in mapping:
            return mapping.get(key, default)

        skey = str(key)
        if skey in mapping:
            return mapping.get(skey, default)

        return default

    def _app_select_core_evidence_chunks(
            self,
            *,
            query: str,
            answer: str,
            evidence: List[Dict[str, Any]],
            max_chunks: int = 4,
    ) -> List[Dict[str, Any]]:
        """
        从当前 evidence 中选择用于构造证据诱导子超图的核心 chunk。

        选择顺序：
        1. subject anchor evidence
        2. bridge evidence
        3. answer evidence
        4. fallback evidence
        """
        answer_l = str(answer or "").strip().lower()

        subject_evs = []
        bridge_evs = []
        answer_evs = []
        other_evs = []

        for ev in evidence or []:
            if not isinstance(ev, dict):
                continue

            text = self._app_clean_unit_text(ev.get("text") or ev.get("preview") or "")
            text_l = text.lower()

            role = str(ev.get("evidence_role", "") or "").strip()

            if role == "answer_evidence" or (answer_l and answer_l in text_l):
                answer_evs.append(ev)
                continue

            if role == "bridge_evidence" or any(
                k in text_l
                for k in [
                    "president",
                    "resides",
                    "reside",
                    "residence",
                    "élysée",
                    "elysee",
                    "palace",
                    "france",
                    "country",
                ]
            ):
                bridge_evs.append(ev)
                continue

            if role == "subject_anchor" or any(
                k in text_l
                for k in [
                    "eiffel tower",
                    "paris",
                    "located",
                    "location",
                ]
            ):
                subject_evs.append(ev)
                continue

            other_evs.append(ev)

        selected = []
        seen = set()

        def add_group(group):
            nonlocal selected, seen
            for ev in group:
                ck = str(ev.get("chunk_key") or ev.get("id") or "").strip()
                key = ck or self._app_clean_unit_text(ev.get("text") or ev.get("preview") or "")[:80]
                if not key or key in seen:
                    continue
                seen.add(key)
                selected.append(ev)
                if len(selected) >= max_chunks:
                    return

        add_group(subject_evs)
        if len(selected) < max_chunks:
            add_group(bridge_evs)
        if len(selected) < max_chunks:
            add_group(answer_evs)
        if len(selected) < max_chunks:
            add_group(other_evs)

        return selected[:max_chunks]



    def _build_application_response_from_details(
            self,
            *,
            query: str,
            raw: Any,
    ) -> Dict[str, Any]:
        """
        将 query_with_details() 的输出转换为 Application Response Schema。
        """
        if isinstance(raw, dict) and isinstance(raw.get("application_response"), dict):
            app = dict(raw["application_response"])
            app.setdefault("schema_version", "hhsrag.application.v1")
            app.setdefault("query", query)
            return self._app_jsonable(app)

        raw_dict = raw if isinstance(raw, dict) else {}

        answer = self._app_extract_answer(raw)
        record_root = raw_dict.get("_application_raw_records")
        if not isinstance(record_root, dict):
            record_root = raw_dict

        evidence = self._app_collect_evidence(record_root)

        paths = self._app_collect_paths(record_root)
        if not paths:
            paths = self._app_synthesize_paths_from_evidence(
                query=query,
                answer=answer,
                evidence=evidence,
            )

        subgraph = self._app_collect_subgraph(record_root)
        subgraph["graph"] = self._app_build_hypergraph_evidence_subgraph(
            query=query,
            answer=answer,
            evidence=evidence,
            paths=paths,
        )
        dynamic = self._app_collect_dynamic(raw_dict)

        route = str(raw_dict.get("route", "") or "")
        subject = str(raw_dict.get("subject", "") or "")
        qtype = str(raw_dict.get("qtype", "") or "")

        dynamic_qsds = dynamic.get("qsds", {}) if isinstance(dynamic, dict) else {}
        structure_score = "N/A"
        if isinstance(dynamic_qsds, dict):
            structure_score = (
                dynamic_qsds.get("subgraph_score")
                or dynamic_qsds.get("subgraph_dynamic_score")
                or dynamic_qsds.get("dynamic_structural_decision_score")
                or "N/A"
            )

        app = {
            "schema_version": "hhsrag.application.v1",

            "query": str(query or raw_dict.get("query", "") or ""),
            "answer": answer,
            "pred_answer": answer,

            "route": route,
            "subject": subject,
            "qtype": qtype,

            "structure_score": structure_score,

            "evidence": evidence,
            "path": paths,
            "subgraph": subgraph,
            "dynamic": dynamic,

            "debug": {
                "metrics": self._app_jsonable(raw_dict.get("metrics", {}) or {}),
                "retrieval_summary": self._app_jsonable(raw_dict.get("retrieval_summary", {}) or {}),
                "routeb_summary": self._app_jsonable(raw_dict.get("routeb_summary", {}) or {}),
                "answering_summary": self._app_jsonable(raw_dict.get("answering_summary", {}) or {}),
                "public_summary": self._app_jsonable(raw_dict.get("public_summary", {}) or {}),
                "route_summary": self._app_jsonable(raw_dict.get("route_summary", {}) or {}),
                "raw_top_level_keys": list(raw_dict.keys()) if isinstance(raw_dict, dict) else [],
            },

            "summary": {
                "num_evidence": len(evidence),
                "num_paths": len(paths),
                "num_subgraph_views": len([
                    k for k, v in subgraph.items()
                    if k not in {"counts", "ranked"} and isinstance(v, list) and v
                ]),
                "has_subgraph": bool(subgraph.get("counts", {}) or {}),
                "has_dynamic_qsds": bool(dynamic.get("qsds", {}) if isinstance(dynamic, dict) else {}),
                "has_dynamic_selectivity": bool(dynamic.get("selectivity", {}) if isinstance(dynamic, dict) else {}),
                "has_dynamic_prrr": bool(dynamic.get("prrr", {}) if isinstance(dynamic, dict) else {}),
                "has_scv": bool(dynamic.get("scv_explanations", []) if isinstance(dynamic, dict) else []),
                "source": "GraphRAG.query_with_details_application",
            },
        }

        return self._app_jsonable(app)

    def _app_synthesize_paths_from_evidence(
            self,
            *,
            query: str,
            answer: str,
            evidence: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        当 RouteB raw reasoning path 没有直接暴露时，
        基于核心 evidence 合成一条应用层可读的答案支持路径。

        注意：这只是应用展示路径，不反写 Core 检索结果。
        """
        selected = self._app_select_core_evidence_chunks(
            query=query,
            answer=answer,
            evidence=evidence,
            max_chunks=4,
        )

        if not selected:
            return []

        subject = "Question subject"
        m = re.search(r"where the\s+(.+?)\s+is located", str(query or ""), re.IGNORECASE)
        if m:
            subject = m.group(1).strip()

        path_nodes = [subject]

        selected_payload = []

        for ev in selected:
            ck = str(ev.get("chunk_key") or ev.get("id") or "").strip()
            text = self._app_clean_unit_text(ev.get("text") or ev.get("preview") or "")
            short = self._app_short_text(text, 120)

            if short:
                path_nodes.append(short)

            selected_payload.append(
                {
                    "chunk_key": ck,
                    "preview": self._app_short_text(text, 160),
                    "role": ev.get("evidence_role", ""),
                    "reason": ev.get("match_reason", ""),
                }
            )

        return [
            {
                "path_id": "application_answer_support_path_1",
                "rank": 1,
                "source": "application_synthesized",
                "path_type": "answer-support-chain",
                "seed_entities": [subject],
                "theme_ids": [],
                "micro_ids": [],
                "chunk_key": "",
                "path_nodes": path_nodes,
                "score": 1.0,
                "focus_coverage": 0.0,
                "relation_hit_score": 0.0,
                "bridge_hit_score": 0.0,
                "preview": " -> ".join(path_nodes),
                "raw_path": {
                    "query": query,
                    "answer": answer,
                    "selected_evidence": selected_payload,
                },
            }
        ]

    def _app_build_hypergraph_evidence_subgraph(
            self,
            *,
            query: str,
            answer: str,
            evidence: List[Dict[str, Any]],
            paths: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        构造 HHS-RAG 证据诱导子超图。

        节点类型：
        - query
        - answer
        - chunk
        - entity
        - micro_hyperedge
        - theme_hyperedge

        边类型：
        - query_selects_chunk
        - chunk_mentions_entity
        - entity_in_micro
        - micro_contains_chunk
        - entity_in_theme
        - theme_contains_chunk
        - chunk_supports_answer
        """
        nodes: Dict[str, Dict[str, Any]] = {}
        edges: List[Dict[str, Any]] = []
        edge_seen = set()

        def add_node(node_id: str, label: str, node_type: str, **meta):
            node_id = str(node_id or "").strip()
            if not node_id:
                return

            if node_id not in nodes:
                nodes[node_id] = {
                    "id": node_id,
                    "label": str(label or node_id),
                    "type": node_type,
                    **meta,
                }

        def add_edge(src: str, dst: str, label: str, edge_type: str):
            src = str(src or "").strip()
            dst = str(dst or "").strip()
            if not src or not dst or src == dst:
                return

            sig = (src, dst, label, edge_type)
            if sig in edge_seen:
                return

            edge_seen.add(sig)
            edges.append(
                {
                    "source": src,
                    "target": dst,
                    "label": label,
                    "type": edge_type,
                }
            )

        # ---------- 1. 读取 HHS-RAG 运行时结构映射 ----------
        chunk_to_entities = self._app_get_hhs_mapping("hhs_chunk_to_entities")
        chunk_to_micro = self._app_get_hhs_mapping("hhs_chunk_to_micro_he_ids")
        micro_to_chunks = self._app_get_hhs_mapping("hhs_micro_he_to_chunks")
        entity_to_micro = self._app_get_hhs_mapping("hhs_entity_to_micro_he_ids")

        chunk_to_theme = self._app_get_hhs_mapping("hhs_chunk_to_theme_ids")
        theme_hyperedges = self._app_get_hhs_mapping("hhs_theme_hyperedges")
        theme_to_chunks = self._app_get_hhs_mapping("hhs_theme_to_chunks")

        # ---------- 2. 选择核心证据 chunk ----------
        selected_evidence = self._app_select_core_evidence_chunks(
            query=query,
            answer=answer,
            evidence=evidence,
            max_chunks=4,
        )

        selected_chunk_keys: List[str] = []
        evidence_by_ck: Dict[str, Dict[str, Any]] = {}

        for ev in selected_evidence:
            if not isinstance(ev, dict):
                continue
            ck = str(ev.get("chunk_key") or ev.get("id") or "").strip()
            if not ck:
                continue
            if ck not in selected_chunk_keys:
                selected_chunk_keys.append(ck)
            evidence_by_ck[ck] = ev

        # ---------- 3. query / answer 节点 ----------
        add_node(
            "query",
            "Question",
            "query",
            text=str(query or ""),
        )

        add_node(
            "answer",
            f"Answer: {answer}",
            "answer",
            answer=str(answer or ""),
        )

        # ---------- 4. 主体实体节点 ----------
        subject = ""
        m = re.search(r"where the\s+(.+?)\s+is located", str(query or ""), re.IGNORECASE)
        if m:
            subject = m.group(1).strip()

        if subject:
            add_node(
                f"entity:{subject}",
                subject,
                "entity",
            )
            add_edge(
                "query",
                f"entity:{subject}",
                "asks_about",
                "query_subject",
            )

        # ---------- 5. chunk 节点 ----------
        for ck in selected_chunk_keys:
            ev = evidence_by_ck.get(ck, {}) or {}
            text = self._app_clean_unit_text(ev.get("text") or ev.get("preview") or ck)
            label = self._app_short_text(text, 95)

            chunk_node = f"chunk:{ck}"

            add_node(
                chunk_node,
                label,
                "chunk",
                chunk_key=ck,
                preview=text,
                raw_score=ev.get("raw_score", ev.get("score", 0.0)),
                evidence_role=ev.get("evidence_role", ""),
                match_reason=ev.get("match_reason", ""),
            )

            add_edge(
                "query",
                chunk_node,
                "retrieves",
                "query_selects_chunk",
            )

            if str(answer or "").strip() and str(answer).lower() in text.lower():
                add_edge(
                    chunk_node,
                    "answer",
                    "supports_answer",
                    "chunk_supports_answer",
                )

        # ---------- 6. entity 节点 ----------
        selected_entities = set()
        query_l = str(query or "").lower()
        answer_l = str(answer or "").lower()

        canonical_keep = {
            "eiffel tower",
            "paris",
            "france",
            "élysée palace",
            "elysee palace",
            "elysée palace",
        }

        for ck in selected_chunk_keys:
            ev = evidence_by_ck.get(ck, {}) or {}
            text = self._app_clean_unit_text(ev.get("text") or ev.get("preview") or "")
            text_l = text.lower()

            ents = self._app_lookup_mapping(chunk_to_entities, ck, default=[]) or []

            for ent in ents:
                ent = str(ent or "").strip()
                if not ent:
                    continue

                ent_l = ent.lower()

                keep = (
                    ent_l in text_l
                    or ent_l in query_l
                    or ent_l in answer_l
                    or ent_l in canonical_keep
                )

                if not keep:
                    continue

                selected_entities.add(ent)

                ent_node = f"entity:{ent}"
                add_node(ent_node, ent, "entity")

                add_edge(
                    f"chunk:{ck}",
                    ent_node,
                    "mentions",
                    "chunk_mentions_entity",
                )

        # ---------- 7. micro hyperedge 节点 ----------
        selected_micro_ids = set()

        for ck in selected_chunk_keys:
            micro_ids = self._app_lookup_mapping(chunk_to_micro, ck, default=[]) or []

            for mid in list(micro_ids)[:3]:
                mid = str(mid or "").strip()
                if not mid:
                    continue

                related_chunks = [
                    str(x) for x in self._app_lookup_mapping(micro_to_chunks, mid, default=[]) or []
                ]

                if related_chunks and ck not in related_chunks:
                    continue

                selected_micro_ids.add(mid)
                micro_node = f"micro:{mid}"

                add_node(
                    micro_node,
                    f"micro:{mid}",
                    "micro_hyperedge",
                    hyperedge_id=mid,
                )

                add_edge(
                    micro_node,
                    f"chunk:{ck}",
                    "contains_chunk",
                    "micro_contains_chunk",
                )

                for ent in selected_entities:
                    ent_micro_ids = [
                        str(x) for x in self._app_lookup_mapping(entity_to_micro, ent, default=[]) or []
                    ]

                    if mid in ent_micro_ids:
                        add_edge(
                            f"entity:{ent}",
                            micro_node,
                            "in_micro",
                            "entity_in_micro",
                        )

                for other_ck in related_chunks:
                    if other_ck == ck:
                        continue
                    if other_ck in selected_chunk_keys:
                        add_edge(
                            micro_node,
                            f"chunk:{other_ck}",
                            "connects_chunk",
                            "micro_contains_chunk",
                        )

        # ---------- 8. theme hyperedge 节点 ----------
        selected_theme_ids = set()

        for ck in selected_chunk_keys:
            theme_ids = self._app_lookup_mapping(chunk_to_theme, ck, default=[]) or []

            for tid in list(theme_ids)[:3]:
                tid = str(tid or "").strip()
                if not tid:
                    continue

                theme = self._app_lookup_mapping(theme_hyperedges, tid, default={}) or {}
                if not isinstance(theme, dict):
                    theme = {}

                theme_chunks = self._app_lookup_mapping(theme_to_chunks, tid, default=[]) or []
                if not theme_chunks:
                    theme_chunks = theme.get("chunk_keys", []) or theme.get("chunks", []) or []

                theme_chunks = [str(x) for x in theme_chunks]

                if theme_chunks and ck not in theme_chunks:
                    continue

                selected_theme_ids.add(tid)

                theme_text = (
                    theme.get("theme_text")
                    or theme.get("summary")
                    or theme.get("label")
                    or f"theme:{tid}"
                )

                theme_node = f"theme:{tid}"

                add_node(
                    theme_node,
                    self._app_short_text(theme_text, 80),
                    "theme_hyperedge",
                    hyperedge_id=tid,
                    preview=self._app_short_text(theme_text, 160),
                )

                add_edge(
                    theme_node,
                    f"chunk:{ck}",
                    "contains_chunk",
                    "theme_contains_chunk",
                )

                theme_entities = [str(x) for x in theme.get("entities", []) or []]
                for ent in selected_entities:
                    if ent in theme_entities:
                        add_edge(
                            f"entity:{ent}",
                            theme_node,
                            "in_theme",
                            "entity_in_theme",
                        )

        # ---------- 9. 若没有明确答案边，则用最后一个 evidence chunk 连接 answer ----------
        has_answer_edge = any(e.get("target") == "answer" for e in edges)
        if not has_answer_edge and selected_chunk_keys:
            last_ck = selected_chunk_keys[-1]
            add_edge(
                f"chunk:{last_ck}",
                "answer",
                "leads_to",
                "chunk_supports_answer",
            )

        return {
            "graph_type": "hhs_evidence_induced_hypergraph",
            "nodes": list(nodes.values()),
            "edges": edges,
            "counts": {
                "nodes": len(nodes),
                "edges": len(edges),
                "chunks": len(selected_chunk_keys),
                "entities": len(selected_entities),
                "micro_hyperedges": len(selected_micro_ids),
                "theme_hyperedges": len(selected_theme_ids),
            },
            "selected_chunk_keys": selected_chunk_keys,
            "selected_entities": sorted(selected_entities),
            "selected_micro_hyperedges": sorted(selected_micro_ids),
            "selected_theme_hyperedges": sorted(selected_theme_ids),
        }
    def _app_build_visual_subgraph(
            self,
            *,
            query: str,
            answer: str,
            evidence: List[Dict[str, Any]],
            paths: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        兼容旧 application adapter 调用。
        实际返回 HHS-RAG 证据诱导子超图。
        """
        return self._app_build_hypergraph_evidence_subgraph(
            query=query,
            answer=answer,
            evidence=evidence,
            paths=paths,
        )

    def _app_set_temporary_query_controls(
            self,
            *,
            enable_routeb: Optional[bool] = None,
            enable_qsds: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        临时设置应用层 query 控制项。
        返回 old_values，用于 query 后恢复。
        """
        q = getattr(self, "_querier", None)
        old = {}

        if q is None:
            return old

        if enable_routeb is not None:
            old["enable_hypergraph_retrieval"] = getattr(q, "enable_hypergraph_retrieval", None)
            try:
                q.enable_hypergraph_retrieval = bool(enable_routeb)
            except Exception:
                pass

            cfg = getattr(q, "config", None)
            if cfg is not None:
                old["config_enable_hypergraph_retrieval"] = getattr(cfg, "enable_hypergraph_retrieval", None)
                try:
                    setattr(cfg, "enable_hypergraph_retrieval", bool(enable_routeb))
                except Exception:
                    pass

        if enable_qsds is not None:
            old["application_enable_qsds"] = getattr(q, "application_enable_qsds", None)
            try:
                q.application_enable_qsds = bool(enable_qsds)
            except Exception:
                pass

        return old

    def _app_restore_temporary_query_controls(self, old: Dict[str, Any]) -> None:
        q = getattr(self, "_querier", None)
        if q is None or not isinstance(old, dict):
            return

        if "enable_hypergraph_retrieval" in old:
            try:
                if old["enable_hypergraph_retrieval"] is None:
                    delattr(q, "enable_hypergraph_retrieval")
                else:
                    q.enable_hypergraph_retrieval = old["enable_hypergraph_retrieval"]
            except Exception:
                pass

        cfg = getattr(q, "config", None)
        if cfg is not None and "config_enable_hypergraph_retrieval" in old:
            try:
                setattr(cfg, "enable_hypergraph_retrieval", old["config_enable_hypergraph_retrieval"])
            except Exception:
                pass

        if "application_enable_qsds" in old:
            try:
                if old["application_enable_qsds"] is None:
                    delattr(q, "application_enable_qsds")
                else:
                    q.application_enable_qsds = old["application_enable_qsds"]
            except Exception:
                pass

    async def query_with_details_application(
            self,
            query: str,
            top_k: Optional[int] = None,
            enable_routeb: Optional[bool] = True,
            enable_qsds: Optional[bool] = True,
    ) -> Dict[str, Any]:
        """
        Application-facing query API.

        与 query_with_details() 的区别：
        - query_with_details(): 保留给 DynamicBench / 论文实验 / debug。
        - query_with_details_application(): 只返回前端和 service.py 需要的标准 schema。

        返回：
        {
            schema_version,
            query,
            answer,
            evidence,
            path,
            subgraph,
            dynamic,
            debug,
            summary
        }
        """
        query = str(query or "").strip()

        if self._querier is None:
            await self._build_retriever_context()

        # 如果后续 HhsQuery 自己实现了 application 接口，则优先委托。
        if hasattr(self._querier, "query_with_details_application"):
            app = await self._querier.query_with_details_application(query)
            if isinstance(app, dict):
                app.setdefault("schema_version", "hhsrag.application.v1")
                app.setdefault("query", query)
                return self._app_jsonable(app)

        # 当前主路径：复用已有 query_with_details，不影响 DynamicBench。
        try:
            old_controls = self._app_set_temporary_query_controls(
                enable_routeb=enable_routeb,
                enable_qsds=enable_qsds,
            )

            try:
                raw = await self.query_with_details(query)
            finally:
                self._app_restore_temporary_query_controls(old_controls)
        except Exception as e:
            logger.exception(f"[GraphRAG] query_with_details_application failed: {e}")
            return {
                "schema_version": "hhsrag.application.v1",
                "query": query,
                "answer": "系统暂时未能完成真实问答，请检查 GraphRAG Core 状态或后端日志。",
                "pred_answer": "",
                "route": "",
                "subject": "",
                "qtype": "",
                "structure_score": "N/A",
                "evidence": [],
                "path": [],
                "subgraph": {"counts": {}},
                "dynamic": {},
                "debug": {
                    "mode": "error",
                    "error": str(e),
                },
                "summary": {
                    "num_evidence": 0,
                    "num_paths": 0,
                    "has_subgraph": False,
                    "has_dynamic_qsds": False,
                    "source": "GraphRAG.query_with_details_application.error",
                },
            }
        app = self._build_application_response_from_details(
            query=query,
            raw=raw,
        )
        app["controls"] = {
            "top_k": int(top_k or 10),
            "enable_routeb": bool(enable_routeb),
            "enable_qsds": bool(enable_qsds),
        }

        return app

    async def _ensure_mvcl_training_complete(self):
        """确保MVCL训练完成"""
        if hasattr(self.graph, '_mvcl_training_complete'):
            # 等待MVCL训练完成
            while not getattr(self.graph, '_mvcl_training_complete', True):
                logger.info("Waiting for MVCL training to complete...")
                await asyncio.sleep(0.1)

    async def _ensure_hhs_training_complete(self):
        if not getattr(self.config.graph, "hhs_auto_train", False):
            return
        if not self.config.use_entities_vdb:
            raise ValueError("[HHS] hhs_auto_train=True requires use_entities_vdb=True")

        profiler = self._get_system_overhead_profiler()

        # 防止重复训练
        if getattr(self, "_hhs_done", False):
            return

        # 1) 要有 chunk_entities / entity_to_chunk_keys
        await self._ensure_chunk_entities_cached()
        if not self.entity_to_chunk_keys:
            logger.warning("[HHS] entity_to_chunk_keys is empty, skip HHGCL.")
            self._hhs_done = True
            return

        # 2) 构建实体超图（micro/macro incidence）
        builder = HyperGraphBuilder(
            entity_to_chunk_keys=self.entity_to_chunk_keys,
            chunk_entities=self.chunk_entities,
            cfg=self.config.graph,
            graph_instance=self.graph,
        )
        if profiler is not None:
            with profiler.time_block("hypergraph_build"):
                hg = await builder.build_micro_macro_hypergraph()
        else:
            hg = await builder.build_micro_macro_hypergraph()
        logger.info(
            f"[RouteB][GraphRAG] hg built "
            f"num_nodes={len(getattr(hg, 'node_ids', []))} "
            f"num_micro_he={getattr(hg, 'num_micro_he', 'N/A')} "
            f"num_macro_he={getattr(hg, 'num_macro_he', 'N/A')}"
        )

        logger.info(
            f"[RouteB][GraphRAG] hg routeB metadata "
            f"chunk_to_micro_he_ids={len(getattr(hg, 'chunk_to_micro_he_ids', {}) or {})} "
            f"micro_he_to_chunks={len(getattr(hg, 'micro_he_to_chunks', {}) or {})} "
            f"entity_to_micro_he_ids={len(getattr(hg, 'entity_to_micro_he_ids', {}) or {})} "
            f"theme_hyperedges={len(getattr(hg, 'theme_hyperedges', {}) or {})} "
            f"theme_to_chunks={len(getattr(hg, 'theme_to_chunks', {}) or {})} "
            f"chunk_to_theme_ids={len(getattr(hg, 'chunk_to_theme_ids', {}) or {})} "
            f"chunk_to_entities={len(getattr(hg, 'chunk_to_entities', {}) or {})}"
        )
        # 2.5) 缓存 hg，供 Route B retrieval 使用
        self._hhs_hg_data = hg

        self.hhs_chunk_to_micro_he_ids = getattr(hg, "chunk_to_micro_he_ids", {}) or {}
        self.hhs_micro_he_to_chunks = getattr(hg, "micro_he_to_chunks", {}) or {}
        self.hhs_entity_to_micro_he_ids = getattr(hg, "entity_to_micro_he_ids", {}) or {}

        self.hhs_theme_hyperedges = getattr(hg, "theme_hyperedges", {}) or {}
        self.hhs_theme_to_chunks = getattr(hg, "theme_to_chunks", {}) or {}
        self.hhs_chunk_to_theme_ids = getattr(hg, "chunk_to_theme_ids", {}) or {}

        self.hhs_chunk_to_entities = getattr(hg, "chunk_to_entities", {}) or {}

        if profiler is not None:
            try:
                profiler.update_hypergraph_size(
                    hg,
                    num_chunks=len(getattr(self, "chunk_entities", {}) or {}),
                    num_entities=len(getattr(hg, "node_ids", []) or []),
                )
                self.hhs_system_overhead_profile = profiler.to_dict()
            except Exception as e:
                logger.warning(f"[D-PROFILE] failed to update hypergraph size profile: {e}")

        logger.info(
            f"[RouteB][GraphRAG] self metadata loaded "
            f"hhs_chunk_to_micro_he_ids={len(getattr(self, 'hhs_chunk_to_micro_he_ids', {}))} "
            f"hhs_micro_he_to_chunks={len(getattr(self, 'hhs_micro_he_to_chunks', {}))} "
            f"hhs_entity_to_micro_he_ids={len(getattr(self, 'hhs_entity_to_micro_he_ids', {}))} "
            f"hhs_theme_hyperedges={len(getattr(self, 'hhs_theme_hyperedges', {}))} "
            f"hhs_theme_to_chunks={len(getattr(self, 'hhs_theme_to_chunks', {}))} "
            f"hhs_chunk_to_theme_ids={len(getattr(self, 'hhs_chunk_to_theme_ids', {}))} "
            f"hhs_chunk_to_entities={len(getattr(self, 'hhs_chunk_to_entities', {}))}"
        )


        # 3) 初始特征：实体文本 -> 欧氏embedding -> expmap0
        texts = [hg.node_text[n] for n in hg.node_ids]
        euc0 = await asyncio.to_thread(self.graph.embedding_model._get_text_embeddings, texts)
        x0 = torch.tensor(np.asarray(euc0, dtype=np.float32), dtype=torch.float32)
        x0_hyp = expmap0(x0, c=float(self.config.graph.hhs_c))

        # 4) HHGCL 训练
        hhgcl_cfg = HHGCLConfig(
            c=float(getattr(self.config.graph, "hhs_c", 1.0)),
            temperature=float(getattr(self.config.graph, "hhgcl_temperature", 0.2)),
            lr=float(getattr(self.config.graph, "hhgcl_lr", 1e-3)),
            epochs=int(getattr(self.config.graph, "hhgcl_epochs", 50)),
            lambda_hier=float(getattr(self.config.graph, "hhgcl_lambda_hier", 1.0)),
            r_max=float(getattr(self.config.graph, "hhgcl_r_max", 0.95)),

            manifold_name=str(getattr(self.config.graph, "manifold_name", "poincare")),
            encoder_type=str(getattr(self.config.graph, "encoder_type", "baseline_hhgnn")),
            optimizer_type=str(getattr(self.config.graph, "optimizer_type", "adam")),

            hidden_dims=tuple(getattr(self.config.graph, "hhgcl_hidden_dims", [128, 128])),
            use_layerwise_curvature=bool(getattr(self.config.graph, "use_layerwise_curvature", False)),
            layer_curvatures=tuple(getattr(self.config.graph, "layer_curvatures", [])),

            hierarchy_loss_type=getattr(self.config.graph, "hhs_hierarchy_loss_type", "radial"),
            hierarchy_margin=float(getattr(self.config.graph, "hhs_hierarchy_margin", 0.05)),
            hierarchy_loss_impl=str(getattr(self.config.graph, "hhs_hierarchy_loss_impl", "trainer")),

            # ===== pair sampler =====
            pair_sample_size=int(getattr(self.config.graph, "pair_sample_size", 4096)),
            pair_adjacent_ratio=float(getattr(self.config.graph, "pair_adjacent_ratio", 0.6)),
            pair_hard_ratio=float(getattr(self.config.graph, "pair_hard_ratio", 0.1)),
            pair_depth_bins=int(getattr(self.config.graph, "pair_depth_bins", 16)),
            pair_cross_min_bin_gap=int(getattr(self.config.graph, "pair_cross_min_bin_gap", 2)),
            pair_hard_candidate_multiplier=int(
                getattr(self.config.graph, "pair_hard_candidate_multiplier", 4)
            ),

            # ===== structure-aware sampler =====
            pair_parent_ratio=float(getattr(self.config.graph, "pair_parent_ratio", 0.0)),
            pair_theme_ratio=float(getattr(self.config.graph, "pair_theme_ratio", 0.0)),
            pair_theme_min_bin_gap=int(getattr(self.config.graph, "pair_theme_min_bin_gap", 1)),
            pair_theme_max_pairs_per_group=int(
                getattr(self.config.graph, "pair_theme_max_pairs_per_group", 8)
            ),

            # ===== sanity log =====
            log_hierarchy_stats=bool(getattr(self.config.graph, "log_hierarchy_stats", True)),
            log_sanity_every=int(getattr(self.config.graph, "log_sanity_every", 10)),
            sanity_num_buckets=int(getattr(self.config.graph, "sanity_num_buckets", 8)),
            # ===== structure-aware hard mining =====
            hard_mining_mode = str(getattr(self.config.graph, "hard_mining_mode", "mixed")),
            hard_parent_ratio = float(getattr(self.config.graph, "hard_parent_ratio", 0.5)),
            hard_theme_ratio = float(getattr(self.config.graph, "hard_theme_ratio", 0.0)),
            hard_cross_ratio = float(getattr(self.config.graph, "hard_cross_ratio", 0.5)),
            hard_parent_candidate_multiplier = int(getattr(self.config.graph, "hard_parent_candidate_multiplier", 4)),
            hard_theme_candidate_multiplier = int(getattr(self.config.graph, "hard_theme_candidate_multiplier", 4)),
            hard_cross_candidate_multiplier =int(getattr(self.config.graph, "hard_cross_candidate_multiplier", 4)),
            hard_enable_parent_fallback = bool(getattr(self.config.graph, "hard_enable_parent_fallback", False)),
            hard_enable_theme_fallback = bool(getattr(self.config.graph, "hard_enable_theme_fallback", False)),

        )
        trainer = HHGCLTrainer(
            in_dim=x0_hyp.size(-1),
            hidden=int(self.config.graph.hhs_hidden),
            layers=int(self.config.graph.hhs_layers),
            cfg=hhgcl_cfg,
            device=self.device
        )

        # ===== Route A: build float node_depth tensor in node_ids order =====
        depth_list = [float(hg.node_depth.get(str(n), 0.0)) for n in hg.node_ids]
        depth = torch.tensor(depth_list, dtype=torch.float32)


        def _check_inc(name, inc, n_nodes, n_he):
            import torch
            assert isinstance(inc, torch.Tensor), f"{name} not tensor"
            assert inc.dtype == torch.long, f"{name} dtype must be long"
            assert inc.dim() == 2 and inc.size(0) == 2, f"{name} must be [2, E], got {tuple(inc.shape)}"
            n_idx = inc[0]
            he_idx = inc[1]
            assert int(n_idx.min()) >= 0 and int(n_idx.max()) < n_nodes, f"{name} node index out of range"
            assert int(he_idx.min()) >= 0 and int(he_idx.max()) < n_he, f"{name} hyperedge index out of range"

        def _fix_inc(inc, name):
            if not isinstance(inc, torch.Tensor):
                inc = torch.tensor(inc, dtype=torch.long)
            if inc.dtype != torch.long:
                inc = inc.long()
            # If shape is (E,2), transpose to (2,E)
            if inc.dim() == 2 and inc.size(1) == 2 and inc.size(0) != 2:
                inc = inc.t().contiguous()
                logger.info(f"[HHS] {name} transposed from (E,2) to (2,E): {tuple(inc.shape)}")
            return inc

        n_nodes = len(hg.node_ids)
        hg.micro_incidence = _fix_inc(hg.micro_incidence, "micro_incidence")
        hg.macro_incidence = _fix_inc(hg.macro_incidence, "macro_incidence")

        num_micro_he = int(hg.micro_incidence[1].max().item()) + 1 if hg.micro_incidence.numel() else 0
        num_macro_he = int(hg.macro_incidence[1].max().item()) + 1 if hg.macro_incidence.numel() else 0
        logger.info(f"[HHS] num_micro_he inferred={num_micro_he}, cfg={getattr(hg, 'num_micro_he', None)}")
        logger.info(f"[HHS] num_macro_he inferred={num_macro_he}, cfg={getattr(hg, 'num_macro_he', None)}")

        # ===== structure-aware sampler inputs =====
        # parent_pairs: LongTensor [M, 2]
        # theme_group_ids: List[List[int]]

        parent_pairs = None
        theme_group_ids = None

        # 先建立 chunk_key / entity_name -> node index 映射
        node_idx_map = {str(node_id): idx for idx, node_id in enumerate(hg.node_ids)}

        # ---------- 1) build theme_group_ids ----------
        raw_theme_to_chunks = getattr(hg, "theme_to_chunks", {}) or {}
        built_theme_groups = []

        for _theme_id, chunk_keys in raw_theme_to_chunks.items():
            group_indices = []
            for ck in chunk_keys or []:
                # 优先尝试 chunk 自己是否是 node
                idx = node_idx_map.get(str(ck))
                if idx is not None:
                    group_indices.append(int(idx))
                    continue

                # 否则退化为：chunk -> entities -> entity nodes
                ents = (self.hhs_chunk_to_entities or {}).get(str(ck), []) or []
                for ent in ents:
                    ent_idx = node_idx_map.get(str(ent))
                    if ent_idx is not None:
                        group_indices.append(int(ent_idx))

            # 去重
            if group_indices:
                group_indices = list(dict.fromkeys(group_indices))

            if len(group_indices) >= 2:
                built_theme_groups.append(group_indices)

        if built_theme_groups:
            theme_group_ids = built_theme_groups

        logger.info(
            f"[HHS] structure inputs theme_group_ids="
            f"{len(theme_group_ids) if theme_group_ids is not None else 0}"
        )

        # ---------- 2) build parent_pairs ----------
        # 优先从 macro_metadata / theme_to_chunks 中恢复 parent -> child 结构，
        # child 节点统一落到 entity node 上，这样能和当前 hg.node_ids 对齐。
        built_parent_pairs = []
        seen_parent_pairs = set()

        raw_macro_metadata = getattr(hg, "macro_metadata", None) or []
        if raw_macro_metadata:
            for meta in raw_macro_metadata:
                if not isinstance(meta, dict):
                    continue

                parent_id = meta.get("parent_id", None)
                chunk_keys = meta.get("chunk_keys", []) or []

                if parent_id is None or not chunk_keys:
                    continue

                # parent 节点本身通常不在 hg.node_ids 中；
                # 这里采用“同一 parent 下，浅层实体 -> 深层实体”的近似 parent-child 对。
                # 先收集该 parent 覆盖到的实体节点。
                local_entity_indices = []
                for ck in chunk_keys:
                    ents = (self.hhs_chunk_to_entities or {}).get(str(ck), []) or []
                    for ent in ents:
                        ent_idx = node_idx_map.get(str(ent))
                        if ent_idx is not None:
                            local_entity_indices.append(int(ent_idx))

                if not local_entity_indices:
                    continue

                local_entity_indices = list(dict.fromkeys(local_entity_indices))

                # 利用 depth 构造局部“浅 -> 深” pair
                # 只取局部最浅层和其余更深层，避免 pair 数爆炸
                depth_vals = []
                for idx in local_entity_indices:
                    if 0 <= idx < len(depth_list):
                        depth_vals.append((idx, float(depth_list[idx])))

                if len(depth_vals) < 2:
                    continue

                depth_vals.sort(key=lambda x: x[1])  # 小 depth 在前
                parent_like_idx = depth_vals[0][0]
                parent_like_depth = depth_vals[0][1]

                for child_idx, child_depth in depth_vals[1:]:
                    if child_depth > parent_like_depth:
                        pair = (int(parent_like_idx), int(child_idx))
                        if pair not in seen_parent_pairs:
                            seen_parent_pairs.add(pair)
                            built_parent_pairs.append(pair)

        if built_parent_pairs:
            parent_pairs = torch.tensor(
                built_parent_pairs,
                dtype=torch.long,
                device=self.device,
            )

        logger.info(
            f"[HHS] structure inputs parent_pairs="
            f"{0 if parent_pairs is None else int(parent_pairs.size(0))}"
        )

        if profiler is not None:
            with profiler.time_block("hhgcl_train"):
                z_final = trainer.fit(
                    x0_hyp=x0_hyp,
                    micro_inc=hg.micro_incidence,
                    macro_inc=hg.macro_incidence,
                    num_micro_he=num_micro_he,
                    num_macro_he=num_macro_he,
                    node_depth=depth,
                    parent_pairs=parent_pairs,
                    theme_group_ids=theme_group_ids,
                )
        else:
            z_final = trainer.fit(
                x0_hyp=x0_hyp,
                micro_inc=hg.micro_incidence,
                macro_inc=hg.macro_incidence,
                num_micro_he=num_micro_he,
                num_macro_he=num_macro_he,
                node_depth=depth,
                parent_pairs=parent_pairs,
                theme_group_ids=theme_group_ids,
            )  # [N, D] hyp

        # 5) 写回 entities_vdb（HyperbolicHNSWIndex）
        #    build_index 需要 nodes_data + node_metadata
        nodes_data = []
        for i, ent in enumerate(hg.node_ids):
            nodes_data.append({
                "entity_name": ent,  # ✅ 实体ID就是字符串实体名
                "description": hg.node_text[ent],  # 可选
                "embedding": z_final[i].detach().cpu().numpy().astype(np.float32).tolist()
            })

        node_metadata = ["entity_name", "description", "embedding"]
        await self.entities_vdb.build_index(nodes_data, node_metadata, True)

        # 6) 把映射挂到 retriever_context（供 HhsQuery 使用）
        #    你后面写 HhsQuery 时可以直接用 self._retriever.entity_to_chunk_keys
        self.retriever_context.register_context("entity_to_chunk_keys", self.entity_to_chunk_keys)
        self.retriever_context.register_context("entity_df", self.entity_df)
        logger.info(
            f"[RouteB][GraphRAG] base context registered "
            f"entity_to_chunk_keys={len(self.entity_to_chunk_keys)} "
            f"entity_df={len(self.entity_df)}"
        )

        # ===== Route A: register training artifacts / metadata =====
        self.hhs_train_history = trainer.get_train_history()
        self.hhs_depth_metadata = hg.depth_metadata
        self.hhs_macro_metadata = hg.macro_metadata
        self.hhs_node_depth = hg.node_depth
        self.retriever_context.register_context("hhs_train_history", trainer.get_train_history())
        self.retriever_context.register_context("hhs_depth_metadata", hg.depth_metadata)
        self.retriever_context.register_context("hhs_macro_metadata", hg.macro_metadata)
        self.retriever_context.register_context("hhs_node_depth", hg.node_depth)

        # ===== Route B: register retrieval metadata =====
        self.retriever_context.register_context("hhs_chunk_to_micro_he_ids", self.hhs_chunk_to_micro_he_ids)
        self.retriever_context.register_context("hhs_micro_he_to_chunks", self.hhs_micro_he_to_chunks)
        self.retriever_context.register_context("hhs_entity_to_micro_he_ids", self.hhs_entity_to_micro_he_ids)

        self.retriever_context.register_context("hhs_theme_hyperedges", self.hhs_theme_hyperedges)
        self.retriever_context.register_context("hhs_theme_to_chunks", self.hhs_theme_to_chunks)
        self.retriever_context.register_context("hhs_chunk_to_theme_ids", self.hhs_chunk_to_theme_ids)

        self.retriever_context.register_context("hhs_chunk_to_entities", self.hhs_chunk_to_entities)
        if profiler is not None:
            try:
                self.hhs_system_overhead_profile = profiler.to_dict()
                self.retriever_context.register_context("system_overhead_profile", self.hhs_system_overhead_profile)
            except Exception as e:
                logger.warning(f"[D-PROFILE] failed to register system overhead profile: {e}")
        self._register_dhhs_dynamic_context()
        logger.info(
            f"[RouteB][GraphRAG] routeB context registered "
            f"hhs_chunk_to_micro_he_ids={len(getattr(self, 'hhs_chunk_to_micro_he_ids', {}))} "
            f"hhs_micro_he_to_chunks={len(getattr(self, 'hhs_micro_he_to_chunks', {}))} "
            f"hhs_entity_to_micro_he_ids={len(getattr(self, 'hhs_entity_to_micro_he_ids', {}))} "
            f"hhs_theme_hyperedges={len(getattr(self, 'hhs_theme_hyperedges', {}))} "
            f"hhs_theme_to_chunks={len(getattr(self, 'hhs_theme_to_chunks', {}))} "
            f"hhs_chunk_to_theme_ids={len(getattr(self, 'hhs_chunk_to_theme_ids', {}))} "
            f"hhs_chunk_to_entities={len(getattr(self, 'hhs_chunk_to_entities', {}))}"
        )

        self._hhs_done = True
        logger.info(f"[HHS] HHGCL done & entities_vdb built: entities={len(nodes_data)}")

    async def _ensure_chunk_entities_cached(self):
        # 已经有数据才跳过（避免 {} 也被当作“已缓存”）
        if isinstance(getattr(self, "chunk_entities", None), dict) and len(self.chunk_entities) > 0 and \
                isinstance(getattr(self, "entity_to_chunk_keys", None), dict) and len(self.entity_to_chunk_keys) > 0:
            return

        # 是否需要实体->chunk映射：只要你使用 hhs_query 或 graph_type 是 hhs_graph 就需要
        need_map = (getattr(self.config.retriever, "query_type", "") == "hhs_query") or \
                   (getattr(self.config.graph, "graph_type", "") == "hhs_graph")

        if not need_map:
            self.chunk_entities = {}
            self.entity_to_chunk_keys = {}
            return

        # 取 chunks: List[(chunk_key, TextChunk)]
        chunks = await self.doc_chunk.get_chunks()

        # --- 并发抽取（可根据 max_workers 限流）---
        sem = asyncio.Semaphore(8)

        async def extract_one(chunk_key: str, content: str):
            # 用你的 LLM + GraphPrompt.NER（你 BaseQuery.extract_query_entities 已有同样逻辑）
            from Core.Prompt import GraphPrompt
            from Core.Common.Utils import prase_json_from_response, clean_str

            async with sem:
                try:
                    content = content[:8000]
                    msg = GraphPrompt.NER.format(user_input=content)
                    resp = await self.llm.aask(msg)
                    data = prase_json_from_response(resp)
                    ents = data.get("named_entities", []) if isinstance(data, dict) else []
                    ents = [self._normalize_entity(clean_str(e)) for e in ents if e]
                    ents = [e for e in ents if not self._is_bad_entity(e)]
                    # chunk 内去重，避免同一 chunk 反复放大某实体
                    ents = list(dict.fromkeys(ents))
                    # ents = [clean_str(e) for e in ents if e]
                    # # 过滤太短的噪声
                    # ents = [e for e in ents if len(e) >= 2]
                    return chunk_key, ents
                except Exception as e:
                    logger.warning(f"[HHS] NER failed for chunk {chunk_key}: {e}")
                    return chunk_key, []

        tasks = [extract_one(ck, tc.content) for ck, tc in chunks]
        results = await asyncio.gather(*tasks)

        chunk_entities = {ck: ents for ck, ents in results}
        entity_to_chunk_keys = {}
        for ck, ents in results:
            for e in ents:
                entity_to_chunk_keys.setdefault(e, set()).add(ck)
        num_chunks = max(len(chunk_entities), 1)
        max_df_ratio = float(getattr(self.config.graph, "hhs_entity_max_df_ratio", 0.25))

        filtered_entity_to_chunk_keys = {}
        for e, cks in entity_to_chunk_keys.items():
            df = len(cks)
            if df / num_chunks > max_df_ratio:
                continue
            filtered_entity_to_chunk_keys[e] = cks

        self.chunk_entities = chunk_entities
        self.entity_to_chunk_keys = filtered_entity_to_chunk_keys
        self.entity_df = {e: len(cks) for e, cks in filtered_entity_to_chunk_keys.items()}

        # self.chunk_entities = chunk_entities
        # self.entity_to_chunk_keys = entity_to_chunk_keys

        logger.info(f"[HHS] chunk_entities ready: chunks={len(chunk_entities)}, entities={len(entity_to_chunk_keys)}")
