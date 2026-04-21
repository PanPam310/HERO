from dataclasses import dataclass
from src.utils import LLM_Model


@dataclass
class HEROConfig:
    """
    HERO 配置类
    
    用于配置 HERO 系统的各项参数，包括数据索引、检索、实体识别等功能。
    所有参数都有合理的默认值，可以根据具体需求进行调整。
    """
    
    # ==================== 基础配置 ====================
    dataset_name: str
    """数据集名称，用于标识和存储不同数据集的索引和缓存"""
    
    embedding_model: object = None
    """嵌入模型实例（仅支持API调用），用于将文本转换为向量表示"""
    
    llm_model: LLM_Model = None
    """主LLM模型，用于问答生成、实体提取等核心任务。需要实现 LLM_Model 接口"""
    
    fast_llm_model: LLM_Model = None
    """快速LLM模型，用于NER、意图分类等轻量级任务。如果为None，则使用llm_model"""
    
    smart_llm_model: LLM_Model = None
    """智能LLM模型，用于需要更高智能水平的任务。如果为None，则使用llm_model"""
    
    # ==================== 文本分块配置 ====================
    chunk_token_size: int = 1000
    """文本分块的大小（token数）。较大的值包含更多上下文，但可能降低检索精度"""
    
    chunk_overlap_token_size: int = 100
    """分块之间的重叠token数。重叠有助于保持上下文连续性，避免在分块边界丢失信息"""
    
    # ==================== NER配置 ====================
    ner_split_strategy: str = "speaker"
    """NER unit拆分策略: 'speaker'（按说话人拆分，适合对话数据）或 'length'（按长度拆分）"""
    
    entity_alias_threshold: float = 0.8
    """实体别名相似度阈值（0-1）。高于此阈值的实体被视为同一实体的别名，用于实体合并"""
    
    # ==================== 工作目录和性能配置 ====================
    working_dir: str = "./workspace"
    """工作目录路径，用于存储索引、嵌入向量、图数据等中间文件"""
    
    batch_size: int = 128
    """批处理大小，用于批量处理嵌入向量计算。较大的值可以提高吞吐量，但占用更多内存"""
    
    max_workers: int = 16
    """最大并发工作线程数，用于并行处理任务。建议设置为CPU核心数的1-2倍"""
    
    # ==================== 检索配置 ====================
    retrieval_top_k: int = 10
    """
    trace级检索的top-k数量（粗粒度检索）。
    
    用途：
    - 控制BM25和Dense Retrieval返回的trace数量
    - 决定最终返回给用户的trace数量（在retrieve()方法中）
    - 用于PPR计算时初始激活的trace节点数量（实际使用 retrieval_top_k * 2）
    
    工作流程：
    1. BM25搜索时先取 retrieval_top_k * 2 个候选trace
    2. 与Dense Retrieval结果融合后，最终返回 retrieval_top_k 个trace
    3. 这些trace会作为最终答案的上下文返回给LLM
    
    建议值：10-50，较大的值提高召回率但增加计算开销
    """
    
    max_iterations: int = 3
    """图搜索的最大迭代次数。每次迭代扩展搜索范围，更多迭代可能找到更远的相关节点"""
    
    top_k_unit: int = 20
    """
    unit级检索的top-k数量（细粒度检索）。
    
    用途：
    - 在图搜索过程中，从每个实体相关的所有unit中选择最相关的top_k_unit个unit
    - 用于计算实体分数时，限制每个实体贡献的unit数量
    - 在rerank时作为候选池大小（实际使用 top_k_unit * 3）
    
    工作流程：
    1. 在calculate_entity_scores()中，对每个实体：
       - 获取该实体相关的所有unit
       - 计算unit与问题的相似度
       - 选择top_k_unit个最相似的unit用于后续处理
    2. 这些unit用于构建图搜索的激活向量，影响PPR计算
    
    与retrieval_top_k的区别：
    - retrieval_top_k: 控制trace级别的粗粒度检索，最终返回给用户
    - top_k_unit: 控制unit级别的细粒度检索，用于图搜索和实体匹配
    
    建议值：5-20，较小的值提高精度但可能遗漏相关信息
    """
    
    entity_expansion_mode: str = "both" # "unit" or "fact" or "both"
    """
    实体扩展模式，控制从哪些来源提取更多实体。
    
    可选值：
    - "unit": 只从unit中提取实体（原有方式）
    - "fact": 只从fact中提取实体（新方式）
    - "both": 同时从unit和fact中提取实体
    
    默认值: "unit" (保持原有行为)
    """
    
    fact_top_k: int = 10
    """
    从facts中提取实体时的top-k数量。
    
    用途：
    - 在calculate_entity_scores()中，从每个实体相关的所有facts中选择最相关的top_k_fact个facts
    - 用于计算实体分数时，限制每个实体贡献的fact数量
    
    默认值: 10 (与top_k_unit相同)
    """

    fact_retrieval_top_k: int = 10
    """
    Fact检索的top-k数量。
    
    用途：
    - 在calculate_fact_scores_dense()中，计算Fact向量
    - 在calculate_fact_scores()中，计算Fact向量
    """
    
    rerank_model: object = None
    """重排序模型，用于对检索结果进行二次排序。如果为None，则不进行重排序"""
    
    # ==================== 图搜索配置 ====================
    trace_ratio: float = 2
    """trace节点扩展比例。在实体节点基础上，扩展 trace_ratio 倍数量的trace节点"""
    
    trace_node_weight: float = 0.05
    """trace节点在图中的初始权重。较小的值使trace节点影响力较小，主要依赖实体节点"""
    
    damping: float = 0.5
    """PageRank阻尼系数（0-1）。控制随机跳转的概率，典型值0.85，这里使用0.5表示更依赖图结构"""
    
    iteration_threshold: float = 0.4
    """迭代收敛阈值。当节点权重变化小于此阈值时，提前停止迭代"""
    
    # ==================== Query Intent 分类配置 ====================
    enable_intent_classification: bool = True
    """是否启用意图分类动态权重。启用后根据查询意图自动调整λ_E、λ_P、λ_D的权重"""
    
    use_llm_for_intent: bool = True
    """是否使用LLM进行意图分类。True: 使用LLM（精度高），False: 使用关键词匹配（速度快）"""
    
    # ==================== Query Rewrite 配置 ====================
    enable_query_rewrite: bool = False
    """是否启用查询改写。启用后使用LLM提取查询的核心问题，去除背景噪音和闲聊内容，优化检索效果"""
    
    use_fast_llm_for_rewrite: bool = True
    """查询改写是否使用快速LLM模型。True: 使用fast_llm_model（推荐），False: 使用llm_model"""
    
    query_rewrite_num_queries: int = 3
    """查询改写生成的查询数量。1: 单查询改写（提取核心问题），>1: 多查询改写（生成多个不同角度的查询）"""
    
    query_rewrite_mode: str = "expand"
    """查询改写模式。'extract': 提取核心问题（单查询），'expand': 扩展为多个查询（多查询）"""
    
    

    use_fact_in_ppr: bool = False
    enable_ppr_viz: bool = False
    
    trace_sort_mode: str = "timestamp"
    """
    trace排序模式，控制传递给LLM的trace顺序。
    
    可选值：
    - "timestamp": 按时间戳排序（从早到晚）
    - "similarity": 按相似度倒序排序（相似度高的在前）
    
    默认值: "timestamp"
    """
    
    fact_sort_mode: str = "similarity"
    """
    Fact排序模式，控制传递给LLM的facts顺序。
    
    可选值：
    - "timestamp": 按时间戳排序（从早到晚）
    - "similarity": 按相似度倒序排序（相似度高的在前）
    
    默认值: "timestamp"
    """

    extra_retrieval_mode:str = "fact"