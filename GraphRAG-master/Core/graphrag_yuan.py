#原先代码
# from typing import Union, Any
# from pyfiglet import Figlet
# from sympy import pprint
#
# from Core.Chunk.DocChunk import DocChunk
# from Core.Common.Logger import logger
# import tiktoken
# from pydantic import BaseModel, model_validator
# from Core.Common.ContextMixin import ContextMixin
# from Core.Schema.RetrieverContext import RetrieverContext
# from Core.Common.TimeStatistic import TimeStatistic
# from Core.Graph import get_graph
# from Core.Index import get_index, get_index_config
# from Core.Query import get_query
# from Core.Storage.NameSpace import Workspace
# from Core.Community.ClusterFactory import get_community
# from Core.Storage.PickleBlobStorage import PickleBlobStorage
# from colorama import Fore, Style, init
#
# init(autoreset=True)  # 初始化 colorama 库，自动在每次打印后重置颜色
#
# class GraphRAG(ContextMixin, BaseModel):
#     """
#     表示基于图的检索增强生成（RAG）系统的类。
#     该类整合了图构建、数据分块、索引建立、查询等功能，用于实现 RAG 系统。
#     """
#
#     # model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")
#
#     def __init__(self, config):
#         """
#         初始化 GraphRAG 实例。
#
#         Args:
#             config: 配置对象，包含系统运行所需的各种参数。
#         """
#         super().__init__(config=config)
#
#     @model_validator(mode="before")
#     def welcome_message(cls, values):
#         """
#         在验证模型之前显示欢迎信息。
#
#         Args:
#             values: 传入的模型参数值。
#
#         Returns:
#             原始的参数值。
#         """
#         f = Figlet(font='big')  # 创建一个 Figlet 对象，设置字体为 'big'
#         # 生成大的 ASCII 艺术文本
#         logo = f.renderText('DIGIMON')
#         print(f"{Fore.GREEN}{'#' * 100}{Style.RESET_ALL}")  # 打印绿色的分隔线
#         # 打印带颜色的 logo
#         print(f"{Fore.MAGENTA}{logo}{Style.RESET_ALL}")
#         text = [
#             "Welcome to DIGIMON: Deep Analysis of Graph-Based RAG Systems.",
#             "",
#             "Unlock advanced insights with our comprehensive tool for evaluating and optimizing RAG models.",
#             "",
#             "You can freely combine any graph-based RAG algorithms you desire. We hope this will be helpful to you!"
#         ]
#
#         # 定义打印带框信息的函数
#         def print_box(text_lines, border_color=Fore.BLUE, text_color=Fore.CYAN):
#             max_length = max(len(line) for line in text_lines)
#             border = f"{border_color}╔{'═' * (max_length + 2)}╗{Style.RESET_ALL}"
#             print(border)
#             for line in text_lines:
#                 print(
#                     f"{border_color}║{Style.RESET_ALL} {text_color}{line.ljust(max_length)} {border_color}║{Style.RESET_ALL}")
#             border = f"{border_color}╚{'═' * (max_length + 2)}╝{Style.RESET_ALL}"
#             print(border)
#
#         # 打印带框的欢迎信息
#         print_box(text)
#
#         # 打印绿色的分隔线
#         print(f"{Fore.GREEN}{'#' * 100}{Style.RESET_ALL}")
#         return values
#
#     @model_validator(mode="after")
#     def _update_context(cls, data):
#         """
#         在验证模型之后更新上下文信息。
#
#         Args:
#             data: 验证后的模型数据。
#
#         Returns:
#             更新后的模型数据。
#         """
#         # cls.config = data.config
#         cls.ENCODER = tiktoken.encoding_for_model(data.config.token_model)  # 获取编码模型
#         cls.workspace = Workspace(data.config.working_dir, data.config.index_name)  # 注册工作空间
#         cls.graph = get_graph(data.config, llm=data.llm, encoder=cls.ENCODER)  # 注册图
#         cls.doc_chunk = DocChunk(data.config.chunk, cls.ENCODER, data.workspace.make_for("chunk_storage"))
#         cls.time_manager = TimeStatistic()  # 初始化时间统计器
#         cls.retriever_context = RetrieverContext()  # 初始化检索器上下文
#
#         data = cls._init_storage_namespace(data)  # 初始化存储命名空间
#         data = cls._register_vdbs(data)  # 注册向量数据库
#         data = cls._register_community(data)  # 注册社区
#         data = cls._register_e2r_r2c_matrix(data)  # 注册实体到关系、关系到分块的矩阵
#         data = cls._register_retriever_context(data)  # 注册检索器上下文
#         return data
#
#     @classmethod
#     def _init_storage_namespace(cls, data):
#         """
#         初始化存储命名空间。
#
#         Args:
#             data: 包含配置信息的对象。
#
#         Returns:
#             更新后的对象，包含各个存储命名空间。
#         """
#         data.graph.namespace = data.workspace.make_for("graph_storage")  # 设置图存储命名空间
#         if data.config.use_entities_vdb:
#             data.entities_vdb_namespace = data.workspace.make_for("entities_vdb")  # 实体向量数据库命名空间
#         if data.config.use_relations_vdb:
#             data.relations_vdb_namespace = data.workspace.make_for("relations_vdb")  # 关系向量数据库命名空间
#         if data.config.use_subgraphs_vdb:
#             data.subgraphs_vdb_namespace = data.workspace.make_for("subgraphs_vdb")  # 子图向量数据库命名空间
#         if data.config.graph.use_community:
#             data.community_namespace = data.workspace.make_for("community_storage")  # 社区存储命名空间
#         if data.config.use_entity_link_chunk:
#             data.e2r_namespace = data.workspace.make_for("map_e2r")  # 实体到关系映射命名空间
#             data.r2c_namespace = data.workspace.make_for("map_r2c")  # 关系到分块映射命名空间
#
#         return data
#
#     @classmethod
#     def _register_vdbs(cls, data):
#         """
#         注册向量数据库。
#
#         Args:
#             data: 包含配置信息的对象。
#
#         Returns:
#             更新后的对象，包含已注册的向量数据库。
#         """
#         # 如果需要向量数据库，则将其注册到类中
#         if data.config.use_entities_vdb:
#             cls.entities_vdb = get_index(
#                 get_index_config(data.config, persist_path=data.entities_vdb_namespace.get_save_path()))
#         if data.config.use_relations_vdb:
#             cls.relations_vdb = get_index(
#                 get_index_config(data.config, persist_path=data.relations_vdb_namespace.get_save_path()))
#         if data.config.use_subgraphs_vdb:
#             cls.subgraphs_vdb = get_index(
#                 get_index_config(data.config, persist_path=data.subgraphs_vdb_namespace.get_save_path()))
#
#         return data
#
#     @classmethod
#     def _register_community(cls, data):
#         """
#         注册社区。
#
#         Args:
#             data: 包含配置信息的对象。
#
#         Returns:
#             更新后的对象，包含已注册的社区。
#         """
#         if data.config.graph.use_community:
#             cls.community = get_community(data.config.graph.graph_cluster_algorithm,
#                                           enforce_sub_communities=data.config.graph.enforce_sub_communities, llm=data.llm,
#                                           namespace=data.community_namespace
#                                           )
#
#         return data
#
#     @classmethod
#     def _register_e2r_r2c_matrix(cls, data):
#         """
#         注册实体到关系、关系到分块的矩阵。
#
#         Args:
#             data: 包含配置信息的对象。
#
#         Returns:
#             更新后的对象，包含已注册的矩阵存储。
#         """
#         # 以下两个矩阵用于通过指定的链接路径将实体映射到相应的分块：
#         # 实体矩阵：表示数据集中的实体。
#         # 分块矩阵：表示与实体相关联的分块。
#         # 这些矩阵促进了实体 -> 关系 -> 分块的链接，这是 HippoRAG 和 FastGraphRAG 模型的一部分。
#         if data.config.graph.graph_type == "tree_graph":
#             logger.warning("Tree graph is not supported for entity-link-chunk mapping. Skipping entity-link-chunk mapping.")
#             data.config.use_entity_link_chunk = False  # 如果使用树图，则禁用实体链接分块映射
#             return data
#         if data.config.use_entity_link_chunk:
#             cls.entities_to_relationships = PickleBlobStorage(
#                 namespace=data.e2r_namespace, config=None
#             )
#             cls.relationships_to_chunks = PickleBlobStorage(
#                 namespace=data.r2c_namespace, config=None
#             )
#         return data
#
#     @classmethod
#     def _register_retriever_context(cls, data):
#         """
#         根据提供的配置注册检索器上下文。
#
#         Args:
#             data: 包含配置信息的对象。
#
#         Returns:
#             输入的 `data` 对象。
#         """
#         cls._retriever_context = {
#             "config": True,
#             "graph": True,
#             "doc_chunk": True,
#             "llm": True,
#             "entities_vdb": data.config.use_entities_vdb,
#             "relations_vdb": data.config.use_relations_vdb,
#             "subgraphs_vdb": data.config.use_subgraphs_vdb,
#             "community": data.config.graph.use_community,
#             "relationships_to_chunks": data.config.use_entity_link_chunk,
#             "entities_to_relationships": data.config.use_entity_link_chunk,
#         }
#         return data
#
#     async def _build_retriever_context(self):
#         """
#         为后续的检索器调用构建检索器上下文。
#
#         此方法根据 `_retriever_context` 中设置的配置，将必要的上下文注册到检索器中。
#         """
#         logger.info("Building retriever context for the current execution")
#         try:
#             for context_name, use_context in self._retriever_context.items():
#                 if use_context:
#                     config_value = getattr(self, context_name)
#                     if context_name == "config":
#                         config_value = self.config.retriever
#                     self.retriever_context.register_context(context_name, config_value)
#             self._querier = get_query(self.config.retriever.query_type, self.config.query, self.retriever_context,self.graph)#self.graph作为图实例属性传入
#
#         except Exception as e:
#             logger.error(f"Failed to build retriever context: {e}")
#             raise
#
#     async def build_e2r_r2c_maps(self, force=False):
#         """
#         构建实体到关系、关系到分块的映射。
#
#         Args:
#             force: 是否强制重新构建映射，默认为 False。
#         """
#         # await self._build_ppr_context()
#         logger.info("Starting build two maps: 1️⃣ entity <-> relationship; 2️⃣ relationship <-> chunks ")
#         if not await self.entities_to_relationships.load(force):
#             await self.entities_to_relationships.set(await self.graph.get_entities_to_relationships_map(False))
#             await self.entities_to_relationships.persist()
#         if not await self.relationships_to_chunks.load(force):
#             await self.relationships_to_chunks.set(await self.graph.get_relationships_to_chunks_map(self.doc_chunk))
#             await self.relationships_to_chunks.persist()
#         logger.info("✅ Finished building the two maps ")
#
#     def _update_costs_info(self, stage_str: str):
#         """
#         更新成本信息并记录日志。
#
#         Args:
#             stage_str: 表示当前阶段的字符串。
#         """
#         last_cost = self.llm.get_last_stage_cost()
#         logger.info(f"{stage_str} stage cost: Total prompt token: {last_cost.total_prompt_tokens}, Total completeion token: {last_cost.total_completion_tokens}, Total cost: {last_cost.total_cost}")
#         last_stage_time = self.time_manager.stop_last_stage()
#         logger.info(f"{stage_str} time(s): {last_stage_time:.2f}")
#
#     async def insert(self, docs: Union[str, list[Any]]):
#         """
#         主函数，协调 Graph RAG 管道的第一步。
#         该函数负责执行 Graph RAG 过程的各个阶段，包括分块、图构建、索引建立和图增强（可选）。
#
#         Args:
#             docs (Union[str, list[[Any]]): 要处理并插入到 Graph RAG 管道中的文档列表。
#         """
#         # 步骤 1. 分块阶段
#         self.time_manager.start_stage()
#         await self.doc_chunk.build_chunks(docs)
#         self._update_costs_info("Chunking")
#
#         # 步骤 2. 构建图阶段
#         await self.graph.build_graph(await self.doc_chunk.get_chunks(), self.config.graph.force)
#         self._update_costs_info("Build Graph")
#
#         # 索引建立阶段（数据驱动的内容应离线预构建，以确保高效的在线查询性能。）
# #force改为true
#         # 注意：** 在从存储加载索引之前，确保图已成功加载，因为它表示一对一的映射。**
#         if self.config.use_entities_vdb:
#             node_metadata = await self.graph.node_metadata()
#             if not node_metadata:
#                 logger.warning("No node metadata found. Skipping entity indexing.")
#             await self.entities_vdb.build_index(await self.graph.nodes_data(), node_metadata, True)
#
#         # 图增强阶段（可选）
#         # 对于 HippoRAG 和 MedicalRAG，实体之间的相似性用于创建额外的边。
#         # 这些边表示相似性类型，并在后续过程中使用。
#         if self.config.enable_graph_augmentation:
#             await self.graph.augment_graph_by_similarity_search(self.entities_vdb)
#
#         if self.config.use_entity_link_chunk:
#             await self.build_e2r_r2c_maps(True)
#
#         if self.config.use_relations_vdb:
#             edge_metadata = await self.graph.edge_metadata()
#             if not edge_metadata:
#                 logger.warning("No edge metadata found. Skipping relation indexing.")
#                 return
#             await self.relations_vdb.build_index(await self.graph.edges_data(), edge_metadata, force=True)
#
#         if self.config.use_subgraphs_vdb:
#             subgraph_metadata = await self.graph.subgraph_metadata()
#             if not subgraph_metadata:
#                 logger.warning("No node metadata found. Skipping subgraph indexing.")
#             await self.subgraphs_vdb.build_index(await self.graph.subgraphs_data(), subgraph_metadata, force=True)
#
#         if self.config.graph.use_community:
#             await self.community.cluster(largest_cc=await self.graph.stable_largest_cc(),
#                                          max_cluster_size=self.config.graph.max_graph_cluster_size,
#                                          random_seed=self.config.graph.graph_cluster_seed, force=False)
#             await self.community.generate_community_report(self.graph, False)
#         self._update_costs_info("Index Building")
#
#         await self._build_retriever_context()
#
#     async def query(self, query):
#         """
#         通过提取相关内容并生成响应来执行查询。
#
#         Args:
#             query: 要处理的查询。
#
#         Returns:
#             生成的响应。
#         """
#         response = await self._querier.query(query)
#         return response