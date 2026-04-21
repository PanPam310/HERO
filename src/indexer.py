"""
索引构建模块 - 负责文档索引、NER处理、Facts提取、图构建等

主要流程:
    Phase 1: 数据预处理 - 解析输入、trace向量化
    Phase 2: 信息抽取   - NER实体识别、LLM提取Facts
    Phase 3: 图节点构建 - Trace、Unit、Entity、Fact节点
    Phase 4: 图边构建   - 各类节点间的连接关系
    Phase 5: 持久化     - 保存图文件和缓存
"""
import os
import json
import time
import re
import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
from datetime import datetime

logger = logging.getLogger(__name__)


# =============================================================================
# 工具类
# =============================================================================


# =============================================================================
# 索引构建 Mixin 类
# =============================================================================

class IndexerMixin:
    """
    索引构建相关方法的Mixin类
    
    主要职责:
    - 文档向量化和索引
    - NER实体识别
    - Facts提取
    - 图结构构建
    """
    
    # =========================================================================
    # Phase 1: 数据预处理相关方法
    # =========================================================================
    
    def _parse_traces_metadata(self, traces_with_metadata):
        """
        解析输入文档，提取内容和元数据
        
        Args:
            traces_with_metadata: 输入文档列表
            
        Returns:
            tuple: (traces, trace_metadata)
        """
        traces = []
        trace_metadata = {}
        
        for i, trace_data in enumerate(traces_with_metadata):
            if isinstance(trace_data, dict):
                content = trace_data.get('content', trace_data.get('text', str(trace_data)))
                timestamp = trace_data.get('timestamp', time.time())
                
                # 解析时间戳
                if isinstance(timestamp, str):
                    try:
                        timestamp = datetime.strptime(timestamp, "%Y-%m-%d %H:%M:%S").timestamp()
                    except:
                        try:
                            timestamp = float(timestamp)
                        except:
                            timestamp = time.time()
                            
                session_id = trace_data.get('session_id', trace_data.get('title', f"session_{i}"))
            else:
                content = str(trace_data)
                timestamp = time.time()
                session_id = f"session_{i}"
            
            formatted_date = datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d')
            traces.append(f"[{formatted_date}] {content}")
            trace_metadata[i] = {
                'timestamp': timestamp,
                'session_id': session_id,
                'order_key': i
            }
        
        return traces, trace_metadata

    def check_and_insert_texts(self, embedding_store, texts, store_name):
        """
        检查文本是否已向量化，只对未向量化的文本进行嵌入处理
        
        Args:
            embedding_store: 嵌入存储实例
            texts: 要处理的文本列表
            store_name: 存储名称（用于日志）
        
        Returns:
            tuple: (已处理数量, 新处理数量)
        """
        if not texts:
            return 0, 0
        
        # 过滤空文本
        texts = [t for t in texts if t and str(t).strip()]
        
        existing_hash_ids = set(embedding_store.hash_ids)
        texts_to_process = []
        already_processed_count = 0
        
        for text in texts:
            text_hash_id = embedding_store.text_to_hash_id.get(text)
            if text_hash_id and text_hash_id in existing_hash_ids:
                already_processed_count += 1
            else:
                texts_to_process.append(text)
        
        logger.info(f"  {store_name}向量化状态: 已有 {already_processed_count}, 新增 {len(texts_to_process)}")
        
        if texts_to_process:
            embedding_store.insert_text(texts_to_process)
        
        return already_processed_count, len(texts_to_process)

    # =========================================================================
    # Phase 2: 信息抽取相关方法 (NER + Facts)
    # =========================================================================
    
    def load_existing_data(self, trace_hash_ids):
        """加载已存在的NER结果"""
        self.ner_results_path = os.path.join(self.config.working_dir, self.dataset_name, "ner_results.json")
        
        if os.path.exists(self.ner_results_path):
            existing_ner_results = json.load(open(self.ner_results_path))
            existing_trace_hash_id_to_entities = existing_ner_results["trace_hash_id_to_entities"]
            existing_unit_to_entities = existing_ner_results["unit_to_entities"]
            existing_trace_to_units = existing_ner_results.get("trace_to_units", {})
            existing_trace_hash_ids = set(existing_trace_hash_id_to_entities.keys())
            new_trace_hash_ids = set(trace_hash_ids) - existing_trace_hash_ids
            return existing_trace_hash_id_to_entities, existing_unit_to_entities, existing_trace_to_units, new_trace_hash_ids
        else:
            return {}, {}, {}, trace_hash_ids

    def merge_ner_results(self, existing_trace_hash_id_to_entities, existing_unit_to_entities, 
                          existing_trace_to_units, new_trace_hash_id_to_entities, 
                          new_unit_to_entities, new_trace_to_units):
        """合并新旧NER结果"""
        existing_trace_hash_id_to_entities.update(new_trace_hash_id_to_entities)
        existing_unit_to_entities.update(new_unit_to_entities)
        existing_trace_to_units.update(new_trace_to_units)
        return existing_trace_hash_id_to_entities, existing_unit_to_entities, existing_trace_to_units

    def save_ner_results(self, existing_trace_hash_id_to_entities, existing_unit_to_entities, 
                         existing_trace_to_units):
        """保存NER结果到文件"""
        with open(self.ner_results_path, "w") as f:
            json.dump({
                "trace_hash_id_to_entities": existing_trace_hash_id_to_entities, 
                "unit_to_entities": existing_unit_to_entities,
                "trace_to_units": existing_trace_to_units
            }, f)

    def load_existing_facts(self):
        """加载已存在的Facts结果"""
        facts_results_path = os.path.join(self.config.working_dir, self.dataset_name, "facts_results.json")
        if os.path.exists(facts_results_path):
            existing_data = json.load(open(facts_results_path))
            return existing_data.get("trace_to_facts", {})
        return {}

    def merge_facts_results(self, existing_facts, new_facts):
        """合并并保存Facts结果"""
        existing_facts.update(new_facts)
        
        facts_results_path = os.path.join(self.config.working_dir, self.dataset_name, "facts_results.json")
        os.makedirs(os.path.dirname(facts_results_path), exist_ok=True)
        
        cache_data = {
            "trace_to_facts": existing_facts,
            "timestamp": str(time.time())
        }
        
        with open(facts_results_path, "w") as f:
            json.dump(cache_data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"  Facts结果已保存到: {facts_results_path}")

    def load_facts_ner_results(self):
        """加载已存在的Facts NER结果"""
        facts_ner_path = os.path.join(self.config.working_dir, self.dataset_name, "facts_ner_results.json")
        if os.path.exists(facts_ner_path):
            try:
                data = json.load(open(facts_ner_path))
                # 转换为需要的格式
                fact_to_entities = defaultdict(set)
                entity_to_facts = defaultdict(set)
                trace_fact_entities = defaultdict(set)
                fact_entities = set()
                
                for fact, entities in data.get("fact_to_entities", {}).items():
                    fact_to_entities[fact] = set(entities)
                    fact_entities.update(entities)
                
                for entity, facts in data.get("entity_to_facts", {}).items():
                    entity_to_facts[entity] = set(facts)
                
                for trace_id, entities in data.get("trace_fact_entities", {}).items():
                    trace_fact_entities[trace_id] = set(entities)
                
                processed_facts = set(data.get("processed_facts", []))
                
                logger.info(f"  加载已有Facts NER结果: {len(processed_facts)} 个Facts已处理")
                return fact_entities, fact_to_entities, entity_to_facts, trace_fact_entities, processed_facts
            except Exception as e:
                logger.warning(f"  加载Facts NER结果失败: {e}")
        
        return set(), defaultdict(set), defaultdict(set), defaultdict(set), set()

    def save_facts_ner_results(self, fact_to_entities, entity_to_facts, trace_fact_entities, processed_facts):
        """保存Facts NER结果到文件"""
        facts_ner_path = os.path.join(self.config.working_dir, self.dataset_name, "facts_ner_results.json")
        os.makedirs(os.path.dirname(facts_ner_path), exist_ok=True)
        
        # 转换set为list以便JSON序列化
        cache_data = {
            "fact_to_entities": {k: list(v) for k, v in fact_to_entities.items()},
            "entity_to_facts": {k: list(v) for k, v in entity_to_facts.items()},
            "trace_fact_entities": {k: list(v) for k, v in trace_fact_entities.items()},
            "processed_facts": list(processed_facts),
            "timestamp": str(time.time())
        }
        
        with open(facts_ner_path, "w") as f:
            json.dump(cache_data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"  Facts NER结果已保存到: {facts_ner_path}")


    def extract_facts_from_traces(self, trace_hash_id_to_entities, new_trace_hash_ids, trace_hash_id_metadata):
        """使用LLM从trace中提取Facts"""
        from src.prompt_manager import get_prompt_manager
        
        logger.info("  开始使用LLM提取trace中的Facts...")

        prompt_manager = get_prompt_manager()
        system_prompt = prompt_manager.get_facts_extraction_prompt()

        # 只处理新的trace
        new_traces = {
            trace_hash_id: self.trace_embedding_store.hash_id_to_text[trace_hash_id] 
            for trace_hash_id in new_trace_hash_ids 
            if trace_hash_id in self.trace_embedding_store.hash_id_to_text
        }
        
        logger.info(f"  准备处理 {len(new_traces)} 个新trace")
        
        def extract_facts_for_trace(trace_hash_id):
            """单个trace的Facts提取"""
            try:
                trace_text = self.trace_embedding_store.hash_id_to_text[trace_hash_id]
                prompt_user = f"please extract facts：\n\n{trace_text}\n\n"
                    
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt_user}
                ]
                logger.info(f"  输入trace[{trace_hash_id}]:{trace_text[:500]}...")
                
                result = self.smart_llm_model.infer(messages)
                logger.info(f"  LLM输出[{trace_hash_id}]:{result}")
                
                # 解析JSON结果
                try:
                    json_match = re.search(r'\{.*\}', result, re.DOTALL)
                    if json_match:
                        json_str = json_match.group()
                        parsed_result = json.loads(json_str)
                        return trace_hash_id, parsed_result
                    else:
                        logger.warning(f"  无法从LLM输出中提取JSON: {result}")
                        return trace_hash_id, {"facts": []}
                except json.JSONDecodeError as e:
                    logger.warning(f"  JSON解析失败: {e}, 原始输出: {result}")
                    return trace_hash_id, {"facts": []}
                    
            except Exception as e:
                logger.warning(f"  LLM推理出错: {e}")
                return trace_hash_id, {"facts": []}
        
        # 多线程处理
        trace_facts = {}
        with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
            results = list(tqdm(
                executor.map(extract_facts_for_trace, new_traces.keys()),
                total=len(new_traces),
                desc="  Extracting Facts (Parallel)"
            ))
        
        # 处理结果，添加时间戳
        for trace_hash_id, result in results:
            p_meta = trace_hash_id_metadata.get(trace_hash_id, {})
            trace_timestamp = p_meta.get("timestamp", time.time())
            date_prefix = f"[{datetime.fromtimestamp(trace_timestamp).strftime('%Y-%m-%d')}] "
            
            # 为 Facts 添加日期前缀
            if "facts" in result:
                prefixed_facts = []
                for fact in result["facts"]:
                    if isinstance(fact, str):
                        prefixed_facts.append(f"{date_prefix}{fact}")
                    elif isinstance(fact, dict) and "content" in fact:
                        fact["content"] = f"{date_prefix}{fact['content']}"
                        prefixed_facts.append(fact)
                    else:
                        prefixed_facts.append(f"{date_prefix}{str(fact)}")
                result["facts"] = prefixed_facts
            
            trace_facts[trace_hash_id] = result
        
        # 统计
        total_facts = sum(len(result.get("facts", [])) for result in trace_facts.values())
        
        logger.info(f"  Facts提取完成: {len(trace_facts)} trace, {total_facts} 事实")
        
        return trace_facts

    def extract_nodes_and_edges(self, existing_trace_hash_id_to_entities, existing_unit_to_entities, existing_trace_to_units=None):
        """
        从NER结果中提取节点和边关系
        
        Args:
            existing_trace_hash_id_to_entities: trace级NER结果
            existing_unit_to_entities: unit级NER结果
            existing_trace_to_units: trace到unit的映射（用于将unit中的实体添加到对应的trace）
        """
        entity_nodes = set()
        unit_nodes = set()
        trace_hash_id_to_entities = defaultdict(set)
        entity_to_unit = defaultdict(set)
        unit_to_entity = defaultdict(set)
        
        # 构建unit到trace的反向映射（用于快速查找unit属于哪个trace）
        unit_to_trace = {}
        if existing_trace_to_units:
            for trace_hash_id, units in existing_trace_to_units.items():
                for unit in units:
                    unit_to_trace[unit] = trace_hash_id
        
        # 从trace级NER提取实体
        for trace_hash_id, entities in existing_trace_hash_id_to_entities.items():
            for entity in entities:
                ent_upper = entity.upper()
                entity_nodes.add(ent_upper)
                trace_hash_id_to_entities[trace_hash_id].add(ent_upper)
        
        # 从unit级NER提取实体和关系，并将实体添加到对应的trace
        for unit, entities in existing_unit_to_entities.items():
            unit_nodes.add(unit)
            # 找到该unit所属的trace
            trace_hash_id = unit_to_trace.get(unit)
            
            for entity in entities:
                ent_upper = entity.upper()
                entity_nodes.add(ent_upper)
                entity_to_unit[ent_upper].add(unit)
                unit_to_entity[unit].add(ent_upper)
                
                # 将unit中的实体也添加到对应的trace（如果找到了trace）
                if trace_hash_id:
                    trace_hash_id_to_entities[trace_hash_id].add(ent_upper)
        
        return entity_nodes, unit_nodes, trace_hash_id_to_entities, entity_to_unit, unit_to_entity

    def extract_entities_from_facts(self, existing_trace_to_facts_profiles, trace_hash_id_metadata):
        """
        使用NER从Facts中提取实体
        
        Args:
            existing_trace_to_facts_profiles: trace到facts的映射
            trace_hash_id_metadata: trace元数据
            
        Returns:
            tuple: (fact_entities, fact_to_entities, entity_to_facts, trace_fact_entities)
                - fact_entities: 所有从facts中提取的实体集合
                - fact_to_entities: fact文本 -> 实体集合的映射
                - entity_to_facts: 实体 -> fact文本集合的映射
                - trace_fact_entities: trace_hash_id -> 该tracefacts中的实体集合
        """
        logger.info("  使用NER从Facts中提取实体...")
        
        # 加载已有的Facts NER缓存
        (cached_fact_entities, cached_fact_to_entities, cached_entity_to_facts, 
         cached_trace_fact_entities, processed_facts) = self.load_facts_ner_results()
        
        # 收集所有fact文本，并记录其所属的trace
        fact_to_trace = {}  # fact文本 -> trace_hash_id
        all_facts = []
        for trace_hash_id, facts_data in existing_trace_to_facts_profiles.items():
            for fact in facts_data.get("facts", []):
                if isinstance(fact, str):
                    fact_content = fact
                elif isinstance(fact, dict):
                    fact_content = fact.get("content", str(fact))
                else:
                    fact_content = str(fact)
                if fact_content and fact_content.strip():
                    all_facts.append(fact_content)
                    fact_to_trace[fact_content] = trace_hash_id
        
        if not all_facts:
            logger.info("  没有Facts需要进行NER处理")
            return cached_fact_entities, cached_fact_to_entities, cached_entity_to_facts, cached_trace_fact_entities
        
        # 找出需要新处理的Facts
        new_facts = [f for f in all_facts if f not in processed_facts]
        logger.info(f"  共有 {len(all_facts)} 个Facts，已处理: {len(processed_facts)}，新增: {len(new_facts)}")
        
        # 使用缓存数据初始化结果
        fact_entities = cached_fact_entities
        fact_to_entities = cached_fact_to_entities
        entity_to_facts = cached_entity_to_facts
        trace_fact_entities = cached_trace_fact_entities
        
        # 只对新的Facts进行NER
        if new_facts:
            logger.info(f"  对 {len(new_facts)} 个新Facts执行NER...")
            for fact_content in tqdm(new_facts, desc="  Facts NER处理"):
                # 调用NER模型
                entities = self.spacy_ner.question_ner(fact_content)
                
                # 获取该fact所属的trace
                trace_hash_id = fact_to_trace.get(fact_content)
                
                for entity in entities:
                    ent_upper = entity.upper()
                    if len(ent_upper) >= 2:  # 过滤太短的实体
                        fact_entities.add(ent_upper)
                        fact_to_entities[fact_content].add(ent_upper)
                        entity_to_facts[ent_upper].add(fact_content)
                        # 记录该实体属于哪个trace（用于建立Entity-Trace边）
                        if trace_hash_id:
                            trace_fact_entities[trace_hash_id].add(ent_upper)
                
                # 记录已处理
                processed_facts.add(fact_content)
            
            # 保存更新后的缓存
            self.save_facts_ner_results(fact_to_entities, entity_to_facts, trace_fact_entities, processed_facts)
            logger.info(f"  Facts NER完成: 新处理 {len(new_facts)} 个Facts")
        else:
            logger.info("  所有Facts已在缓存中，无需重新NER")
        
        logger.info(f"  ✅ Facts NER汇总: 共 {len(fact_entities)} 个实体，关联 {len(trace_fact_entities)} 个trace")
        
        return fact_entities, fact_to_entities, entity_to_facts, trace_fact_entities


    # =========================================================================
    # Phase 3: 图节点构建相关方法
    # =========================================================================
    
    def _build_trace_nodes(self, trace_hash_id_to_text, trace_hash_id_metadata):
        """构建trace节点"""
        count = 0
        for p_id, p_text in trace_hash_id_to_text.items():
            if "name" not in self.graph.vertex_attributes() or p_id not in self.graph.vs["name"]:
                p_meta = trace_hash_id_metadata.get(p_id, {})
                ts = p_meta.get("timestamp", time.time())
                
                self.graph.add_vertex(
                    name=p_id,
                    label=p_text[:30] + "..." if len(p_text) > 30 else p_text,
                    content=p_text,
                    type="trace",
                    timestamp=ts,
                    session_id=p_meta.get("session_id", "default")
                )
                count += 1
        return count

    def _build_unit_nodes(self, unit_hash_id_to_text, unit_hash_id_to_timestamp):
        """构建unit节点"""
        count = 0
        for s_id, s_text in unit_hash_id_to_text.items():
            if "name" not in self.graph.vertex_attributes() or s_id not in self.graph.vs["name"]:
                ts = unit_hash_id_to_timestamp.get(s_id, time.time())
                
                self.graph.add_vertex(
                    name=s_id,
                    label=s_id,
                    content=s_text,
                    type="unit",
                    timestamp=ts
                )
                count += 1
        return count

    def _build_entity_nodes(self, entity_hash_id_to_text):
        """构建实体节点"""
        count = 0
        for e_id, e_text in entity_hash_id_to_text.items():
            if "name" not in self.graph.vertex_attributes() or e_id not in self.graph.vs["name"]:
                self.graph.add_vertex(
                    name=e_id,
                    label=e_text,
                    content=e_text,
                    type="entity"
                )
                count += 1
        return count

    def _build_fact_nodes(self, existing_trace_to_facts_profiles, trace_hash_id_metadata):
        """
        构建Fact节点
        
        注意：Fact-Entity的映射关系由 _build_fact_hash_id_mappings 方法使用NER结果构建
        """
        fact_count = 0
        self.fact_to_trace_map = {}
        
        for trace_hash_id, facts_data in existing_trace_to_facts_profiles.items():
            p_ts = trace_hash_id_metadata.get(trace_hash_id, {}).get("timestamp", time.time())
            facts = facts_data.get("facts", [])
            
            for fact in facts:
                # 提取fact内容
                if isinstance(fact, str):
                    fact_content = fact
                elif isinstance(fact, dict):
                    fact_content = fact.get("content", str(fact))
                else:
                    fact_content = str(fact)
                
                # 获取fact的hash_id
                if fact_content in self.fact_embedding_store.text_to_hash_id:
                    fact_hash_id = self.fact_embedding_store.text_to_hash_id[fact_content]
                    
                    # 记录fact到trace的映射
                    if fact_hash_id not in self.fact_to_trace_map:
                        self.fact_to_trace_map[fact_hash_id] = {
                            "trace_id": trace_hash_id,
                            "timestamp": p_ts
                        }
                    
                    # 添加Fact节点
                    if "name" not in self.graph.vertex_attributes() or fact_hash_id not in self.graph.vs["name"]:
                        self.graph.add_vertex(
                            name=fact_hash_id,
                            label=fact_content[:50] + "..." if len(fact_content) > 50 else fact_content,
                            content=fact_content,
                            type="fact",
                            timestamp=p_ts,
                            source_trace=trace_hash_id
                        )
                        fact_count += 1
        
        return fact_count

    def _build_unit_timestamp_map(self, existing_trace_to_units, trace_hash_id_metadata):
        """构建unit到时间戳的映射"""
        trace_ts_map = {
            pid: meta.get("timestamp", time.time()) 
            for pid, meta in trace_hash_id_metadata.items()
        }
        
        unit_hash_id_to_timestamp = {}
        for p_id, sents in existing_trace_to_units.items():
            p_ts = trace_ts_map.get(p_id, time.time())
            for s_text in sents:
                if s_text in self.unit_embedding_store.text_to_hash_id:
                    s_id = self.unit_embedding_store.text_to_hash_id[s_text]
                    if s_id not in unit_hash_id_to_timestamp:
                        unit_hash_id_to_timestamp[s_id] = p_ts
        
        return unit_hash_id_to_timestamp

    def _build_hash_id_mappings(self):
        """构建实体-unit的Hash ID映射"""
        self.entity_hash_id_to_unit_hash_ids = {}
        for entity, unit in self.entity_to_unit.items():
            entity_hash_id = self.entity_embedding_store.text_to_hash_id[entity]
            self.entity_hash_id_to_unit_hash_ids[entity_hash_id] = [
                self.unit_embedding_store.text_to_hash_id[s] for s in unit
            ]
        
        self.unit_hash_id_to_entity_hash_ids = {}
        for unit, entities in self.unit_to_entity.items():
            unit_hash_id = self.unit_embedding_store.text_to_hash_id[unit]
            self.unit_hash_id_to_entity_hash_ids[unit_hash_id] = [
                self.entity_embedding_store.text_to_hash_id[e] for e in entities
            ]

    def _build_fact_hash_id_mappings(self):
        """
        构建Fact-Entity的Hash ID双向映射（类似Unit-Entity的映射关系）
        
        基于NER从Facts中抽取的实体关系建立映射：
        - entity_hash_id_to_fact_hash_ids: 实体 -> 包含该实体的Facts列表
        - fact_hash_id_to_entity_hash_ids: Fact -> 该Fact中包含的实体列表
        """
        self.entity_hash_id_to_fact_hash_ids = defaultdict(list)
        self.fact_hash_id_to_entity_hash_ids = {}
        
        if not hasattr(self, 'fact_to_entities') or not hasattr(self, 'entity_to_facts'):
            logger.warning("  Fact-Entity NER映射数据不存在，跳过映射构建")
            return
        
        # 构建 fact_hash_id -> entity_hash_ids 映射
        for fact_text, entities in self.fact_to_entities.items():
            if fact_text not in self.fact_embedding_store.text_to_hash_id:
                continue
            fact_hash_id = self.fact_embedding_store.text_to_hash_id[fact_text]
            
            entity_hash_ids = []
            for entity in entities:
                if entity in self.entity_embedding_store.text_to_hash_id:
                    entity_hash_id = self.entity_embedding_store.text_to_hash_id[entity]
                    entity_hash_ids.append(entity_hash_id)
            
            if entity_hash_ids:
                self.fact_hash_id_to_entity_hash_ids[fact_hash_id] = entity_hash_ids
        
        # 构建 entity_hash_id -> fact_hash_ids 映射
        for entity, facts in self.entity_to_facts.items():
            if entity not in self.entity_embedding_store.text_to_hash_id:
                continue
            entity_hash_id = self.entity_embedding_store.text_to_hash_id[entity]
            
            for fact_text in facts:
                if fact_text in self.fact_embedding_store.text_to_hash_id:
                    fact_hash_id = self.fact_embedding_store.text_to_hash_id[fact_text]
                    self.entity_hash_id_to_fact_hash_ids[entity_hash_id].append(fact_hash_id)
        
        logger.info(f"  Fact-Entity映射构建完成: {len(self.fact_hash_id_to_entity_hash_ids)} 个Facts, "
                   f"{len(self.entity_hash_id_to_fact_hash_ids)} 个实体")

    def _update_node_index_mappings(self, trace_hash_id_to_text):
        """更新节点索引映射"""
        self.node_name_to_vertex_idx = {
            v["name"]: v.index for v in self.graph.vs if "name" in v.attributes()
        }
        self.vertex_idx_to_node_name = {
            v.index: v["name"] for v in self.graph.vs if "name" in v.attributes()
        }
        
        trace_hash_ids = set(trace_hash_id_to_text.keys())
        self.trace_node_indices = [
            self.node_name_to_vertex_idx[trace_id] 
            for trace_id in trace_hash_ids 
            if trace_id in self.node_name_to_vertex_idx
        ]

    # =========================================================================
    # 主入口方法
    # =========================================================================

    def _check_and_load_existing_index(self):
        """
        检查并加载已存在的索引
        
        Returns:
            bool: 如果成功加载已有索引返回True，否则返回False
        """
        graphml_path = os.path.join(self.config.working_dir, self.dataset_name, "HERO.graphml")
        
        # 检查图文件是否存在
        if not os.path.exists(graphml_path):
            logger.info("  图文件不存在，需要重新构建索引")
            return False
        
        # 检查必要的embedding文件是否存在
        required_files = [
            os.path.join(self.config.working_dir, self.dataset_name, "trace_embedding.parquet"),
            os.path.join(self.config.working_dir, self.dataset_name, "entity_embedding.parquet"),
            os.path.join(self.config.working_dir, self.dataset_name, "unit_embedding.parquet"),
        ]
        
        missing_files = [f for f in required_files if not os.path.exists(f)]
        if missing_files:
            logger.info(f"  缺少必要的embedding文件: {missing_files}，需要重新构建索引")
            return False
        
        # 尝试加载图
        try:
            logger.info("  ✅ 检测到已存在的索引文件，正在加载...")
            import igraph as ig
            self.graph = ig.Graph.Read_GraphML(graphml_path)
            logger.info(f"  ✅ 图加载成功: {len(self.graph.vs)} 个节点, {len(self.graph.es)} 条边")
            
            # 初始化节点映射
            self.node_name_to_vertex_idx = {
                v["name"]: v.index for v in self.graph.vs if "name" in v.attributes()
            }
            self.vertex_idx_to_node_name = {
                v.index: v["name"] for v in self.graph.vs if "name" in v.attributes()
            }
            
            # 初始化trace相关映射
            trace_hash_id_to_text = self.trace_embedding_store.get_hash_id_to_text()
            trace_hash_ids = set(trace_hash_id_to_text.keys())
            self.trace_node_indices = [
                self.node_name_to_vertex_idx[trace_id] 
                for trace_id in trace_hash_ids 
                if trace_id in self.node_name_to_vertex_idx
            ]
            
            # 初始化ordered_trace_hash_ids（按hash_id顺序）
            self.ordered_trace_hash_ids = sorted(trace_hash_ids)
            
            # 🌟 核心修改：不再从 facts_results.json 读取
            # 直接从图节点的属性中重建 Fact-Trace 的映射
            logger.info("  从图节点属性重建 Fact-Trace 映射字典...")
            self.fact_to_trace_map = {}
            for v in self.graph.vs:
                if v.attributes().get("type") == "fact":
                    f_id = v["name"]
                    p_id = v.attributes().get("source_trace")
                    ts = v.attributes().get("timestamp", time.time())
                    if f_id and p_id:
                        self.fact_to_trace_map[f_id] = {
                            "trace_id": p_id,
                            "timestamp": ts
                        }
            
            # 初始化其他必要的映射（从NER结果）
            (existing_trace_hash_id_to_entities, 
             existing_unit_to_entities, 
             existing_trace_to_units, 
             _) = self.load_existing_data(trace_hash_ids)
            
            # 构建entity-unit映射
            (entity_nodes, unit_nodes, trace_hash_id_to_entities, 
             self.entity_to_unit, self.unit_to_entity) = self.extract_nodes_and_edges(
                existing_trace_hash_id_to_entities, existing_unit_to_entities, existing_trace_to_units
            )
            
            # 构建Hash ID映射（如果entity_to_unit存在）
            if self.entity_to_unit and self.unit_to_entity:
                try:
                    self._build_hash_id_mappings()
                except Exception as e:
                    logger.warning(f"  构建Hash ID映射时出错: {e}，将使用空映射")
                    self.entity_hash_id_to_unit_hash_ids = {}
                    self.unit_hash_id_to_entity_hash_ids = {}
            else:
                self.entity_hash_id_to_unit_hash_ids = {}
                self.unit_hash_id_to_entity_hash_ids = {}
            
            # 🌟 核心修改：不再从 facts_ner_results.json 读取
            # 直接从图结构中重建 Fact-Entity 的 Hash ID 映射
            logger.info("  从图结构重建 Fact-Entity 映射关系的快捷检索字典...")
            self.entity_hash_id_to_fact_hash_ids = defaultdict(list)
            self.fact_hash_id_to_entity_hash_ids = defaultdict(list)
            
            # 遍历图中所有类型为 'fact_entity' 的边
            fact_entity_edges = [e for e in self.graph.es if e["type"] == "fact_entity"]
            for edge in fact_entity_edges:
                source_node = self.graph.vs[edge.source]
                target_node = self.graph.vs[edge.target]
                
                # 识别哪个是 Fact，哪个是 Entity
                s_name = source_node["name"]
                t_name = target_node["name"]
                s_type = source_node["type"]
                t_type = target_node["type"]
                
                if s_type == "fact" and t_type == "entity":
                    self.fact_hash_id_to_entity_hash_ids[s_name].append(t_name)
                    self.entity_hash_id_to_fact_hash_ids[t_name].append(s_name)
                elif s_type == "entity" and t_type == "fact":
                    self.entity_hash_id_to_fact_hash_ids[s_name].append(t_name)
                    self.fact_hash_id_to_entity_hash_ids[t_name].append(s_name)
            
            logger.info(f"  ✅ 重建完成: 已从图中恢复 {len(self.entity_hash_id_to_fact_hash_ids)} 个实体的 Fact 关联")
            
            # 初始化其他必要的属性
            self.node_to_node_stats = defaultdict(dict)
            self.entity_to_unit_stats = defaultdict(dict)
            
            logger.info("  ✅ 索引加载完成，所有映射关系已初始化")
            return True
            
        except Exception as e:
            logger.error(f"  ❌ 加载已有索引失败: {e}")
            logger.info("  将重新构建索引...")
            # 恢复空的图
            import igraph as ig
            self.graph = ig.Graph(directed=False)
            return False

    def index(self, traces_with_metadata):
        """
        构建索引主方法
        
        Args:
            traces_with_metadata: List[Dict] -> [{'content': str, 'timestamp': float, 'session_id': str}, ...]
        """
        logger.info("=" * 60)
        logger.info("🚀 开始构建索引")
        logger.info("=" * 60)
        logger.info(f"📥 输入文档数量: {len(traces_with_metadata)}")
        
        # =====================================================================
        # 检查是否已有索引，如果有则直接加载
        # =====================================================================
        logger.info("\n🔍 检查已有索引...")
        if self._check_and_load_existing_index():
            logger.info("\n" + "=" * 60)
            logger.info("✅ 索引已加载（跳过构建流程）")
            logger.info("=" * 60)
            return
        
        # =====================================================================
        # Phase 1: 数据预处理
        # =====================================================================
        logger.info("\n📦 Phase 1: 数据预处理")
        logger.info("-" * 40)
        
        # 1.1 解析输入数据
        logger.info("  [1.1] 解析输入文档...")
        traces, trace_metadata = self._parse_traces_metadata(traces_with_metadata) # 加入了时间戳
        self.ordered_trace_hash_ids = []
        self.node_to_node_stats = defaultdict(dict)
        self.entity_to_unit_stats = defaultdict(dict)
        
        # 1.2 trace向量化
        logger.info("  [1.2] trace向量化...")
        self.check_and_insert_texts(self.trace_embedding_store, traces, "trace")
        hash_id_to_trace = self.trace_embedding_store.get_hash_id_to_text()
        
        # 1.3 构建元数据映射
        trace_hash_id_metadata = {}
        trace_hash_ids_list = list(hash_id_to_trace.keys())
        for i, trace_hash_id in enumerate(trace_hash_ids_list):
            if i < len(trace_metadata):
                trace_hash_id_metadata[trace_hash_id] = trace_metadata[i]
                self.ordered_trace_hash_ids.append(trace_hash_id)
        
        logger.info(f"  ✅ trace处理完成: {len(hash_id_to_trace)} 个")
        
        # =====================================================================
        # Phase 2: 信息抽取 (NER + Facts)
        # =====================================================================
        logger.info("\n🔍 Phase 2: 信息抽取")
        logger.info("-" * 40)
        
        # 2.1 加载现有NER数据
        logger.info("  [2.1] 加载现有NER数据...")
        (existing_trace_hash_id_to_entities, 
         existing_unit_to_entities, 
         existing_trace_to_units, 
         new_trace_hash_ids) = self.load_existing_data(hash_id_to_trace.keys())
        logger.info(f"  已有NER trace: {len(existing_trace_hash_id_to_entities)}, 新trace: {len(new_trace_hash_ids)}")
        
        # 2.2 NER处理
        if len(new_trace_hash_ids) > 0:
            logger.info("  [2.2] 执行NER实体识别...")
            new_hash_id_to_trace = {k: hash_id_to_trace[k] for k in new_trace_hash_ids}
            
            (new_trace_hash_id_to_entities, 
             new_unit_to_entities, 
             new_trace_to_units) = self.spacy_ner.batch_ner(
                new_hash_id_to_trace, self.config.max_workers
            )
            
            total_entities = sum(len(e) for e in new_trace_hash_id_to_entities.values())
            logger.info(f"  NER完成: {len(new_hash_id_to_trace)} trace, {total_entities} 实体")

            # 为所有unit添加日期前缀 (确保 Embedding 包含时间)
            logger.info("  为unit添加日期前缀并更新映射...")
            for p_hash, sents in new_trace_to_units.items():
                p_meta = trace_hash_id_metadata.get(p_hash, {})
                p_ts = p_meta.get("timestamp", time.time())
                date_prefix = f"[{datetime.fromtimestamp(p_ts).strftime('%Y-%m-%d')}] "
                
                prefixed_sents = []
                for s in sents:
                    # Check if the unit already starts with the timestamp (e.g. the first unit of the trace)
                    # date_prefix has a trailing space, so we strip it for the check
                    if s.lstrip().startswith(date_prefix.strip()):
                        new_s = s
                    else:
                        new_s = f"{date_prefix}{s}"
                    
                    prefixed_sents.append(new_s)
                    # 同步更新 unit_to_entities 的 key
                    if s in new_unit_to_entities:
                        entities = new_unit_to_entities.pop(s)
                        new_unit_to_entities[new_s] = entities
                
                new_trace_to_units[p_hash] = prefixed_sents
            
            self.merge_ner_results(
                existing_trace_hash_id_to_entities, existing_unit_to_entities, 
                existing_trace_to_units, new_trace_hash_id_to_entities, 
                new_unit_to_entities, new_trace_to_units
            )
        else:
            logger.info("  [2.2] 无新trace，跳过NER")
        
        # 2.3 Facts提取
        logger.info("  [2.3] LLM提取Facts...")
        existing_trace_to_facts_profiles = self.load_existing_facts()
        
        if len(new_trace_hash_ids) > 0:
            new_trace_facts = self.extract_facts_from_traces(
                existing_trace_hash_id_to_entities, new_trace_hash_ids, trace_hash_id_metadata
            )
            self.merge_facts_results(existing_trace_to_facts_profiles, new_trace_facts)
        
        # 2.4 Facts向量化
        logger.info("  [2.4] Facts向量化...")
        all_fact_texts = []
        all_fact_metas = []
        for p_id, p_fact_data in existing_trace_to_facts_profiles.items():
            p_ts = trace_hash_id_metadata.get(p_id, {}).get("timestamp", time.time())
            for fact in p_fact_data.get("facts", []):
                if isinstance(fact, str):
                    fact_content = fact
                elif isinstance(fact, dict):
                    fact_content = fact.get("content", str(fact))
                else:
                    fact_content = str(fact)
                all_fact_texts.append(fact_content)
                all_fact_metas.append({"timestamp": p_ts, "trace_id": p_id})
        
        if all_fact_texts:
            self.fact_embedding_store.insert_text(all_fact_texts, all_fact_metas)
            logger.info(f"  ✅ Facts向量化完成: {len(all_fact_texts)} 个")
        
        # 2.5 从Facts中提取实体（使用NER）
        logger.info("  [2.5] 从Facts中NER提取实体...")
        (fact_entities, self.fact_to_entities, self.entity_to_facts, trace_fact_entities) = self.extract_entities_from_facts(
            existing_trace_to_facts_profiles, trace_hash_id_metadata
        )
        
        # 2.6 保存NER结果
        logger.info("  [2.6] 保存NER结果...")
        self.save_ner_results(
            existing_trace_hash_id_to_entities, 
            existing_unit_to_entities, 
            existing_trace_to_units
        )
        
        # 2.7 提取entity与unit、trace的关系
        logger.info("  [2.7] 提取entity与unit、trace的关系...")
        (entity_nodes, unit_nodes, trace_hash_id_to_entities, 
         self.entity_to_unit, self.unit_to_entity) = self.extract_nodes_and_edges(
            existing_trace_hash_id_to_entities, existing_unit_to_entities, existing_trace_to_units
        )
        
        # 2.8 将Facts中提取的实体合并到entity_nodes，并更新trace_hash_id_to_entities
        additional_fact_entities = fact_entities - entity_nodes
        entity_nodes.update(fact_entities)
        
        # 将Facts中的实体也加入到trace_hash_id_to_entities，确保能建立Entity-Trace边
        for trace_hash_id, fact_entity_set in trace_fact_entities.items():
            trace_hash_id_to_entities[trace_hash_id].update(fact_entity_set)
        
        logger.info(f"  ✅ 实体提取完成: NER={len(entity_nodes) - len(additional_fact_entities)}, Facts补充={len(additional_fact_entities)}, unit={len(unit_nodes)}")
        
        # 2.10 unit和实体向量化
        logger.info("  [2.10] unit和实体向量化...")
        self.check_and_insert_texts(self.unit_embedding_store, list(unit_nodes), "unit")
        self.check_and_insert_texts(self.entity_embedding_store, list(entity_nodes), "实体")
        
        # 2.11 构建Hash ID映射
        logger.info("  [2.11] 构建Hash ID映射...")
        self._build_hash_id_mappings()
        self._build_fact_hash_id_mappings()  # 构建Fact-Entity双向映射
        
        # =====================================================================
        # Phase 3: 图节点构建
        # =====================================================================
        logger.info("\n🔧 Phase 3: 图节点构建")
        logger.info("-" * 40)
        
        entity_hash_id_to_text = self.entity_embedding_store.get_hash_id_to_text()
        trace_hash_id_to_text = self.trace_embedding_store.get_hash_id_to_text()
        unit_hash_id_to_text = self.unit_embedding_store.get_hash_id_to_text()
        
        # 构建unit时间戳映射
        unit_hash_id_to_timestamp = self._build_unit_timestamp_map(
            existing_trace_to_units, trace_hash_id_metadata
        )
        
        # 3.1 构建各类节点（注：Unit节点不加入图，但保留embedding用于PPR检索）
        logger.info("  [3.1] 构建Trace节点...")
        trace_count = self._build_trace_nodes(trace_hash_id_to_text, trace_hash_id_metadata)
        
        # 注意：Unit节点不加入图，但保留 unit_embedding_store 和映射关系
        # entity_hash_id_to_unit_hash_ids / unit_hash_id_to_entity_hash_ids 用于PPR分数传播
        logger.info("  [3.2] 跳过Unit节点（保留embedding用于PPR检索）")
        
        logger.info("  [3.3] 构建Entity节点...")
        entity_count = self._build_entity_nodes(entity_hash_id_to_text)
        
        logger.info("  [3.4] 构建Fact节点...")
        fact_count = self._build_fact_nodes(existing_trace_to_facts_profiles, trace_hash_id_metadata)
        
        # 更新节点索引映射
        self._update_node_index_mappings(trace_hash_id_to_text)
        
        logger.info(f"  ✅ 节点构建完成:")
        logger.info(f"     - Trace: {len(trace_hash_id_to_text)}")
        logger.info(f"     - Entity: {len(entity_hash_id_to_text)}")
        logger.info(f"     - Fact: {fact_count}")
        logger.info(f"     - 总计: {len(self.node_name_to_vertex_idx)}")
        logger.info(f"     (Unit embedding保留: {len(unit_hash_id_to_text)} 条，用于PPR检索)")
        
        # =====================================================================
        # Phase 4: 图边构建
        # =====================================================================
        logger.info("\n🔗 Phase 4: 图边构建")
        logger.info("-" * 40)
        
        logger.info("  [4.1] Entity-Trace边...")
        self.add_entity_to_trace_edges(trace_hash_id_to_entities, trace_hash_id_metadata)
        
        # 注意：Unit-Entity边不再添加到图中，映射关系保留用于PPR检索
        logger.info("  [4.2] 跳过Unit-Entity边（映射关系保留用于PPR）")
        
        logger.info("  [4.3] Trace相邻边...")
        self.add_adjacent_trace_edges()
        
        logger.info("  [4.4] Fact相关边...")
        self.add_fact_edges(trace_hash_id_metadata)
        
        logger.info("  [4.6] 图结构增强...")
        self.augment_graph(existing_trace_to_facts_profiles, trace_hash_id_metadata)
        
        logger.info(f"  ✅ 边构建完成:")
        logger.info(f"     - 总节点: {len(self.graph.vs)}")
        logger.info(f"     - 总边数: {len(self.graph.es)}")
        
        # 简化图结构
        logger.info("  [4.7] 简化图结构...")
        self.graph.simplify(multiple=True, loops=True, combine_edges={'weight': 'max', 'type': 'first'})
        
        # =====================================================================
        # Phase 5: 持久化
        # =====================================================================
        logger.info("\n💾 Phase 5: 持久化")
        logger.info("-" * 40)
        
        # 5.1 保存GraphML
        logger.info("  [5.1] 保存GraphML文件...")
        output_graphml_path = os.path.join(self.config.working_dir, self.dataset_name, "HERO.graphml")
        os.makedirs(os.path.dirname(output_graphml_path), exist_ok=True)
        self.graph.write_graphml(output_graphml_path)
        logger.info(f"  GraphML已保存: {output_graphml_path}")
        
        # 5.2 保存GEXF
        logger.info("  [5.2] 保存GEXF文件...")
        self.save_graph_as_gexf()
        
        logger.info("\n" + "=" * 60)
        logger.info("✅ 索引构建完成")
        logger.info("=" * 60)
