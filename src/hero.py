"""
HERO 主模块 - 组合各功能模块的主类

模块结构:
- indexer.py: 索引构建相关方法 (IndexerMixin)
- retriever.py: 检索相关方法 (RetrieverMixin)
- qa_engine.py: 问答相关方法 (QAMixin)
- graph_builder.py: 图构建和导出相关方法 (GraphBuilderMixin)
"""
from src.entity_extractor import LLMNER

# 导入各功能模块的 Mixin 类
from src.indexer import IndexerMixin
from src.retriever import RetrieverMixin
from src.qa_engine import QAMixin
from src.graph_builder import GraphBuilderMixin

import os
import logging
import igraph as ig

logger = logging.getLogger(__name__)


class HERO(IndexerMixin, RetrieverMixin, QAMixin, GraphBuilderMixin):
    """
    HERO 主类
    
    通过 Mixin 模式组合各功能模块:
    - IndexerMixin: 索引构建 (index, check_and_insert_texts, extract_facts_from_traces 等)
    - RetrieverMixin: 检索功能 (retrieve, bm25_search, graph_search 等)
    - QAMixin: 问答功能 (qa, load_existing_qa_messages, save_qa_messages)
    - GraphBuilderMixin: 图构建和导出 (augment_graph, save_graph_as_gexf 等)
    """
    
    def __init__(self, global_config):
        self.config = global_config
        logger.info(f"Initializing HERO with config: {self.config}")
        
        # 规范化数据集名称路径，支持子目录
        self.dataset_name = global_config.dataset_name.replace('/', os.sep).replace('\\', os.sep)
        
        # 加载嵌入存储
        self.load_embedding_store()
        
        # 设置 LLM 模型
        self.llm_model = self.config.llm_model
        self.fast_llm_model = getattr(self.config, 'fast_llm_model', self.llm_model)
        self.smart_llm_model = getattr(self.config, 'smart_llm_model', self.llm_model)
        self.rerank_model = getattr(self.config, 'rerank_model', None)
        
        # 设置 NER 模型（仅使用 LLM）
        logger.info(f"Using LLMNER for entity extraction with strategy: {getattr(self.config, 'ner_split_strategy', 'length')}")
        self.spacy_ner = LLMNER(self.fast_llm_model, split_strategy=getattr(self.config, 'ner_split_strategy', 'length'))
        
        # 初始化图
        self.graph = ig.Graph(directed=False)
        
        # 初始化 BM25 模型缓存
        self.bm25_model = None

    def load_embedding_store(self):
        """加载各类嵌入存储"""
        # 确保 workspace 目录下也按数据集完整路径保存
        self.trace_embedding_store = EmbeddingStore(
            self.config.embedding_model, 
            db_filename=os.path.join(self.config.working_dir, self.dataset_name, "trace_embedding.parquet"), 
            batch_size=self.config.batch_size, 
            namespace="trace"
        )
        self.entity_embedding_store = EmbeddingStore(
            self.config.embedding_model, 
            db_filename=os.path.join(self.config.working_dir, self.dataset_name, "entity_embedding.parquet"), 
            batch_size=self.config.batch_size, 
            namespace="entity"
        )
        self.unit_embedding_store = EmbeddingStore(
            self.config.embedding_model, 
            db_filename=os.path.join(self.config.working_dir, self.dataset_name, "unit_embedding.parquet"), 
            batch_size=self.config.batch_size, 
            namespace="unit"
        )
        self.fact_embedding_store = EmbeddingStore(
            self.config.embedding_model, 
            db_filename=os.path.join(self.config.working_dir, self.dataset_name, "fact_embedding.parquet"), 
            batch_size=self.config.batch_size, 
            namespace="fact"
        )
