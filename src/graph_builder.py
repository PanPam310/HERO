"""
图构建模块 - 负责图的构建、增强、导出等
"""
import os
import json
import time
import math
import logging
import numpy as np
import xml.etree.ElementTree as ET
from datetime import datetime
from collections import defaultdict
import networkx as nx

logger = logging.getLogger(__name__)


class GraphBuilderMixin:
    """图构建和导出相关方法的Mixin类"""

    # =========================================================================
    # 时间权重计算方法
    # =========================================================================
    
    def _get_earliest_timestamp(self, trace_hash_id_metadata):
        """
        获取图中最早的时间戳作为基准
        
        Returns:
            float: 最早的时间戳
        """
        if not trace_hash_id_metadata:
            return time.time()
        
        timestamps = [
            meta.get("timestamp", time.time()) 
            for meta in trace_hash_id_metadata.values()
        ]
        return min(timestamps) if timestamps else time.time()
    
    def _calculate_time_weight(self, timestamp, earliest_timestamp, latest_timestamp=None):
        """
        基于相对时间差计算权重，以周为单位，区分度更高
        
        公式: weight = 1.0 / (1 + (weeks_from_latest / half_life_weeks))
        
        设计思路:
        - 使用相对时间（相对于最新时间），而非绝对时间
        - 以周为单位，区分度更明显
        - 半衰期可配置（默认4周）
        
        时间差（从最新）    权重（half_life=4周）
        ─────────────────────────────────────
        0周（最新）         1.0
        4周                 0.5
        8周                 0.33
        12周（3个月）       0.25
        26周（半年）        0.13
        52周（1年）         0.07
        
        Args:
            timestamp: 当前trace的时间戳
            earliest_timestamp: 图中最早的时间戳
            latest_timestamp: 图中最新的时间戳（可选，默认用earliest计算）
            
        Returns:
            float: 计算后的权重 (0, 1]
        """
        if earliest_timestamp is None or timestamp is None:
            return 1.0
        
        # 如果没有提供最新时间戳，从元数据中获取
        if latest_timestamp is None:
            latest_timestamp = time.time()  # 默认用当前时间
        
        # 计算从最新时间到该时间点的时间差（秒）
        time_diff_seconds = abs(latest_timestamp - timestamp)
        
        # 转换为周
        seconds_per_week = 7 * 24 * 3600
        time_diff_weeks = time_diff_seconds / seconds_per_week
        
        # 半衰期（周），可从配置获取
        half_life_weeks = getattr(self.config, 'time_decay_half_life_weeks', 4.0)
        
        # 计算权重
        weight = 1.0 / (1 + time_diff_weeks / half_life_weeks)
        
        return weight
    
    def _calculate_time_weight_stepped(self, timestamp, earliest_timestamp, latest_timestamp):
        """
        分段式时间权重计算（更直观的区分度）
        
        时间范围（从最新）    权重
        ─────────────────────────
        1周内               1.0
        1周-1月             0.8
        1月-3月             0.6
        3月-半年            0.4
        半年-1年            0.2
        1年以上             0.1
        
        Args:
            timestamp: 当前trace的时间戳
            earliest_timestamp: 图中最早的时间戳
            latest_timestamp: 图中最新的时间戳
            
        Returns:
            float: 计算后的权重
        """
        if latest_timestamp is None or timestamp is None:
            return 1.0
        
        time_diff_seconds = abs(latest_timestamp - timestamp)
        time_diff_days = time_diff_seconds / (24 * 3600)
        
        if time_diff_days <= 7:           # 1周内
            return 1.0
        elif time_diff_days <= 30:        # 1周-1月
            return 0.8
        elif time_diff_days <= 90:        # 1月-3月
            return 0.6
        elif time_diff_days <= 180:       # 3月-半年
            return 0.4
        elif time_diff_days <= 365:       # 半年-1年
            return 0.2
        else:                             # 1年以上
            return 0.1

    # =========================================================================
    # 边构建方法
    # =========================================================================

    def add_adjacent_trace_edges(self):
        """基于 index 过程中记录的有序 hash_id 列表建立相邻边，同时确保在同一个 session 内"""
        if not hasattr(self, 'ordered_trace_hash_ids') or len(self.ordered_trace_hash_ids) < 2:
            logger.info("没有足够的有序trace来建立相邻边")
            return
            
        logger.info(f"正在为 {len(self.ordered_trace_hash_ids)} 个trace检查并建立顺序连接...")
        count = 0
        trace_id_to_meta = {v["name"]: v for v in self.graph.vs if v["type"] == "trace"}
        
        for i in range(len(self.ordered_trace_hash_ids) - 1):
            curr_hash_id = self.ordered_trace_hash_ids[i]
            next_hash_id = self.ordered_trace_hash_ids[i + 1]
            
            # 获取两个节点的元数据进行比对
            curr_node = self.graph.vs[self.node_name_to_vertex_idx[curr_hash_id]]
            next_node = self.graph.vs[self.node_name_to_vertex_idx[next_hash_id]]
            
            # 只有当两个trace属于同一个 session 时，才建立顺序连接
            curr_session = curr_node.attributes().get("session_id") if "session_id" in curr_node.attributes() else None
            next_session = next_node.attributes().get("session_id") if "session_id" in next_node.attributes() else None
            
            if curr_session and next_session and curr_session == next_session:
                self.node_to_node_stats[curr_hash_id][next_hash_id] = 1.0
                count += 1
        
        logger.info(f"顺序边添加完成，共建立 {count} 条会话内连接")

    def augment_graph(self, trace_to_facts_profiles=None, trace_hash_id_metadata=None):
        self.add_nodes(trace_to_facts_profiles, trace_hash_id_metadata)
        self.add_edges()

    def add_nodes(self, trace_to_facts_profiles=None, trace_hash_id_metadata=None):
        """添加facts相关属性到现有节点"""
        trace_hash_id_to_text = self.trace_embedding_store.get_hash_id_to_text()
        trace_hash_ids = set(trace_hash_id_to_text.keys())
        
        # 为trace节点添加facts属性
        if trace_to_facts_profiles:
            logger.info("为trace节点添加facts属性...")
            for trace_hash_id, facts_data in trace_to_facts_profiles.items():
                if trace_hash_id in self.node_name_to_vertex_idx:
                    vertex_idx = self.node_name_to_vertex_idx[trace_hash_id]
                    vertex = self.graph.vs[vertex_idx]
                    
                    facts = facts_data.get("facts", [])
                    
                    # 为facts添加时间戳
                    facts_with_timestamp = []
                    trace_timestamp = time.time()
                    if trace_hash_id_metadata and trace_hash_id in trace_hash_id_metadata:
                         trace_timestamp = trace_hash_id_metadata[trace_hash_id].get("timestamp", time.time())
                         
                    for fact in facts:
                        if isinstance(fact, str):
                            facts_with_timestamp.append({"content": fact, "timestamp": trace_timestamp})
                        else:
                            if isinstance(fact, dict):
                                fact["timestamp"] = trace_timestamp
                            facts_with_timestamp.append(fact)
                                
                    # 直接设置属性
                    vertex["facts"] = facts_with_timestamp
                    vertex["facts_count"] = len(facts)
            
            logger.info(f"已完成 {len(trace_to_facts_profiles)} 个trace的facts属性添加")

    def add_unit_relationships(self):
        """添加unit节点与其他节点的边"""
        logger.info("添加unit关系边...")
        count = 0
        added_pairs = set()
        
        for unit_hash_id, entity_hash_ids in self.unit_hash_id_to_entity_hash_ids.items():
            # 确保unit节点存在
            if unit_hash_id not in self.node_name_to_vertex_idx:
                continue
                
            for entity_hash_id in entity_hash_ids:
                if entity_hash_id not in self.node_name_to_vertex_idx:
                    continue
                
                # 添加到 node_to_node_stats 等待统一构建
                self.node_to_node_stats[unit_hash_id][entity_hash_id] = 1.0
                count += 1
                
        logger.info(f"已将 {count} 条unit-实体边加入构建队列")

    def add_fact_edges(self, trace_hash_id_metadata=None):
        """
        添加 Fact 节点与 Trace、Entity 的边
        
        边类型:
        - fact_trace: Fact ↔ Trace (来源关系)
        - fact_entity: Fact ↔ Entity (基于NER抽取的实体关系)
        
        注意：Fact-Entity 边使用 fact_hash_id_to_entity_hash_ids 映射，
        该映射由 NER 从 Facts 中抽取实体后构建（类似 Unit-Entity 的处理方式）
        """
        logger.info("添加Fact相关边...")
        
        if not hasattr(self, 'fact_to_trace_map') or not self.fact_to_trace_map:
            logger.info("没有Fact数据，跳过Fact边构建")
            return
        
        # 获取时间基准
        earliest_ts = self._get_earliest_timestamp(trace_hash_id_metadata)
        latest_ts = max(
            meta.get("timestamp", time.time()) 
            for meta in trace_hash_id_metadata.values()
        ) if trace_hash_id_metadata else time.time()
        
        fact_trace_count = 0
        fact_entity_count = 0
        edges_to_add = []
        edge_attrs = []
        
        # 1. 预计算每个 Trace 关联的 Fact 数量，用于归一化
        trace_fact_counts = defaultdict(int)
        for fact_hash_id, fact_meta in self.fact_to_trace_map.items():
            trace_id = fact_meta.get("trace_id")
            if trace_id:
                trace_fact_counts[trace_id] += 1
                
        # 2. 添加 Fact-Trace 边
        for fact_hash_id, fact_meta in self.fact_to_trace_map.items():
            if fact_hash_id not in self.node_name_to_vertex_idx:
                continue
                
            trace_id = fact_meta.get("trace_id")
            if trace_id and trace_id in self.node_name_to_vertex_idx:
                fact_vertex_idx = self.node_name_to_vertex_idx[fact_hash_id]
                trace_vertex_idx = self.node_name_to_vertex_idx[trace_id]
                
                # 使用归一化权重：基础权重0.5 / 该Trace关联的Fact总数
                # 这样可以防止一个Trace因为提取了太多碎片的Fact而获得过高的累积权重
                num_facts = max(trace_fact_counts.get(trace_id, 1), 1)
                weight = 0.5 / num_facts
                
                edges_to_add.append((fact_vertex_idx, trace_vertex_idx))
                edge_attrs.append({"weight": weight, "type": "fact_trace"})
                fact_trace_count += 1
        
        # 2. 添加 Fact-Entity 边（使用NER抽取的实体映射）
        if hasattr(self, 'fact_hash_id_to_entity_hash_ids') and self.fact_hash_id_to_entity_hash_ids:
            logger.info("  使用NER抽取的Fact-Entity映射构建边...")
            for fact_hash_id, entity_hash_ids in self.fact_hash_id_to_entity_hash_ids.items():
                if fact_hash_id not in self.node_name_to_vertex_idx:
                    continue
                    
                fact_vertex_idx = self.node_name_to_vertex_idx[fact_hash_id]
                
                # 动态计算权重：实体越多，单条边权重越小 (归一化)
                num_entities = len(entity_hash_ids)
                entity_weight = 1.0 / max(num_entities, 1)
                
                for entity_hash_id in entity_hash_ids:
                    if entity_hash_id not in self.node_name_to_vertex_idx:
                        continue
                    
                    entity_vertex_idx = self.node_name_to_vertex_idx[entity_hash_id]
                    
                    # 避免自环
                    if fact_vertex_idx != entity_vertex_idx:
                        edges_to_add.append((fact_vertex_idx, entity_vertex_idx))
                        edge_attrs.append({"weight": entity_weight, "type": "fact_entity"})
                        fact_entity_count += 1
        else:
            logger.warning("  Fact-Entity NER映射不存在，跳过Fact-Entity边构建")
        
        # 批量添加边
        if edges_to_add:
            start_idx = len(self.graph.es)
            self.graph.add_edges(edges_to_add)
            
            # 设置边属性
            for i, attrs in enumerate(edge_attrs):
                edge_idx = start_idx + i
                self.graph.es[edge_idx]["weight"] = attrs["weight"]
                self.graph.es[edge_idx]["type"] = attrs["type"]
        
        logger.info(f"Fact边添加完成:")
        logger.info(f"  - Fact-Trace 边: {fact_trace_count}")
        logger.info(f"  - Fact-Entity 边 (NER): {fact_entity_count}")

    def add_edges(self):
        edges = []
        weights = []
        
        logger.info(f"将 node_to_node_stats 转换为图边...")
        for node_hash_id, node_to_node_stats in self.node_to_node_stats.items():
            for neighbor_hash_id, weight in node_to_node_stats.items():
                if node_hash_id == neighbor_hash_id:
                    continue
                
                # 再次检查节点是否存在
                if node_hash_id in self.node_name_to_vertex_idx and neighbor_hash_id in self.node_name_to_vertex_idx:
                    edges.append((node_hash_id, neighbor_hash_id))
                    weights.append(weight)
        
        if edges:
            # 记录添加前的边数量
            start_idx = len(self.graph.es)
            
            # 批量添加边
            self.graph.add_edges(edges)
            
            # 只为新添加的边设置权重
            new_edge_indices = range(start_idx, start_idx + len(edges))
            self.graph.es[new_edge_indices]['weight'] = weights
            
            # 设置这些边的默认类型
            self.graph.es[new_edge_indices]['type'] = 'structural'
            
            logger.info(f"添加了 {len(edges)} 条结构边")
        else:
            logger.info("没有结构边需要添加")

    def add_entity_to_trace_edges(self, trace_hash_id_to_entities, trace_hash_id_metadata=None):
        """
        添加 Entity-Trace 边
        
        职责: 仅处理 Entity 和 Trace 之间的边关系
        
        实体来源说明:
        - trace_hash_id_to_entities 包含来自多个来源的实体：
          1. trace级NER直接提取的实体
          2. unit级NER提取的实体（通过unit-trace映射添加到对应trace）
          3. Facts中NER提取的实体（通过fact-trace映射添加到对应trace）
        
        边权重计算:
        1. 统计实体在trace文本中的出现次数（如果实体在文本中）
        2. 对于不在trace文本中的实体（如从Facts中提取的），设置为1确保被统计
        3. 归一化: score = count / total_count（所有来源的实体都参与归一化）
        4. 时间衰减: decayed_score = score / (1 + λ * time_diff) (当前未启用)
        """
        trace_to_entity_count = {}
        trace_to_all_score = defaultdict(int)
        
        # 计算实体出现频率
        # 注意：trace_hash_id_to_entities 中包含了所有来源的实体
        # （trace级NER、unit级NER、Facts NER）
        for trace_hash_id, entities in trace_hash_id_to_entities.items():
            if trace_hash_id not in self.trace_embedding_store.hash_id_to_text:
                continue
            trace = self.trace_embedding_store.hash_id_to_text[trace_hash_id]
            
            for entity in entities:
                ent_upper = entity.upper()
                if ent_upper in self.entity_embedding_store.text_to_hash_id:
                    entity_hash_id = self.entity_embedding_store.text_to_hash_id[ent_upper]
                    # 计算实体在trace文本中的出现次数
                    count = trace.upper().count(ent_upper)
                    if count == 0:
                        # 对于不在trace文本中的实体（如从Facts中提取的实体D），
                        # 设置为1确保它们也被统计到频率计算中
                        count = 1
                    trace_to_entity_count[(trace_hash_id, entity_hash_id)] = count
                    trace_to_all_score[trace_hash_id] += count
        
        # 标准化权重并应用时间衰减
        edge_count = 0
        for (trace_hash_id, entity_hash_id), count in trace_to_entity_count.items():
            # 归一化
            if trace_to_all_score[trace_hash_id] > 0:
                score = count / trace_to_all_score[trace_hash_id]
            else:
                score = 1.0
            
            # # 暂时不应用时间衰减因子
            # if trace_hash_id_metadata and trace_hash_id in trace_hash_id_metadata:
            #     trace_timestamp = trace_hash_id_metadata[trace_hash_id].get("timestamp", time.time())
            #     time_diff = abs(time.time() - trace_timestamp)
            #     decayed_score = score / (1 + self.config.time_decay_lambda * time_diff)
            #     self.node_to_node_stats[trace_hash_id][entity_hash_id] = decayed_score
            # else:
            #     self.node_to_node_stats[trace_hash_id][entity_hash_id] = score

            self.node_to_node_stats[trace_hash_id][entity_hash_id] = score
            edge_count += 1
        
        logger.info(f"  Entity-Trace边计算完成: {edge_count} 条")

    def save_graph_as_gexf(self):
        """将图保存为GEXF格式，按节点类型分层保存"""
        logger.info("开始保存GEXF格式图文件...")
        
        # 获取实体和trace的哈希ID集合
        entity_hash_ids = set(self.entity_embedding_store.hash_id_to_text.keys())
        trace_hash_ids = set(self.trace_embedding_store.hash_id_to_text.keys())
        fact_hash_ids = set(self.fact_embedding_store.hash_id_to_text.keys()) if hasattr(self, 'fact_embedding_store') else set()
        
        # 按层次分离节点（注：Unit节点不在图中，但embedding保留用于PPR检索）
        entity_nodes = []
        trace_nodes = []
        fact_nodes = []
        
        # 创建包含所有节点的完整NetworkX图
        logger.info("创建NetworkX完整图...")
        full_graph = nx.Graph()
        
        # 添加所有节点并记录类型
        logger.info("添加所有节点到完整图中...")
        for vertex in self.graph.vs:
            if "name" in vertex.attributes():
                name = vertex["name"]
                content = vertex["content"] if "content" in vertex.attributes() else ""
                
                # 收集所有节点属性
                node_attrs = {"content": content}
                
                # 检查节点自带的属性
                for attr in vertex.attributes():
                    if attr not in ["name", "label"]: 
                        node_attrs[attr] = vertex[attr]

                # 确定节点类型并分类
                if "type" in vertex.attributes():
                    node_type = vertex["type"]
                elif name in entity_hash_ids:
                    node_type = "entity"
                    vertex["type"] = "entity"
                elif name in trace_hash_ids:
                    node_type = "trace"
                    vertex["type"] = "trace"
                elif name in fact_hash_ids:
                    node_type = "fact"
                    vertex["type"] = "fact"
                else:
                    node_type = "unknown"
                
                node_attrs["node_type"] = node_type
                
                # 根据类型加入列表（Unit节点不在图中）
                if node_type == "entity":
                    entity_nodes.append(name)
                elif node_type == "trace":
                    trace_nodes.append(name)
                elif node_type == "fact":
                    fact_nodes.append(name)
                
                # 设置显示用的label
                if "label" in vertex.attributes():
                    label = vertex["label"]
                elif node_type == "entity":
                    label = content[:50] + "..." if len(content) > 50 else content
                elif node_type == "trace":
                    label = content[:30] + "..." if len(content) > 30 else content
                elif node_type == "fact":
                    label = content[:50] + "..." if len(content) > 50 else content
                else:
                    label = name
                
                # 添加到NetworkX图
                full_graph.add_node(name, label=label, **node_attrs)
        
        # 添加所有边
        logger.info("添加所有边到完整图中...")
        for edge in self.graph.es:
            source_name = self.graph.vs[edge.source]["name"]
            target_name = self.graph.vs[edge.target]["name"]
            if source_name in full_graph.nodes and target_name in full_graph.nodes:
                weight = edge["weight"] if "weight" in edge.attributes() else 1.0
                edge_type = edge["type"] if "type" in edge.attributes() else "unknown"
                full_graph.add_edge(source_name, target_name, weight=weight, edge_type=edge_type)
        
        # 保存完整图
        output_dir = os.path.join(self.config.working_dir, self.dataset_name, "gexf_layers")
        os.makedirs(output_dir, exist_ok=True)
        
        full_gexf_path = os.path.join(output_dir, "full_graph.gexf")
        self._write_gexf_safe(full_graph, full_gexf_path)
        logger.info(f"完整图已保存: {full_gexf_path}")
        
        # 层次化导出（Unit层不导出，embedding保留用于PPR检索）
        layers = [
            ("entity", entity_nodes),
            ("trace", trace_nodes),
            ("fact", fact_nodes)
        ]
        
        for layer_name, nodes in layers:
            if nodes:
                logger.info(f"创建{layer_name}层图...")
                layer_graph = self._create_layer_networkx_graph(nodes, layer_name)
                gexf_path = os.path.join(output_dir, f"{layer_name}_layer.gexf")
                self._write_gexf_safe(layer_graph, gexf_path)
                logger.info(f"{layer_name}层图已保存: {gexf_path} (节点数: {len(layer_graph.nodes)})")
        
        # 创建跨层图
        logger.info("创建跨层连接图...")
        cross_layer_graph = self._create_cross_layer_networkx_graph(entity_nodes, trace_nodes, fact_nodes)
        cross_layer_gexf_path = os.path.join(output_dir, "cross_layer.gexf")
        self._write_gexf_safe(cross_layer_graph, cross_layer_gexf_path)
        logger.info(f"跨层连接图已保存: {cross_layer_gexf_path} (节点数: {len(cross_layer_graph.nodes)})")
        
        logger.info(f"GEXF格式图文件保存完成，总共保存了 {len([f for f in os.listdir(output_dir) if f.endswith('.gexf')])} 个文件")

    def _write_gexf_safe(self, graph, filepath):
        """安全地将NetworkX图写入GEXF文件，处理复杂属性"""
        # 创建GEXF根元素
        gexf = ET.Element("gexf")
        gexf.set("xmlns", "http://www.gexf.net/1.2draft")
        gexf.set("xmlns:xsi", "http://www.w3.org/2001/XMLSchema-instance")
        gexf.set("xsi:schemaLocation", "http://www.gexf.net/1.2draft http://www.gexf.net/1.2draft/gexf.xsd")
        gexf.set("version", "1.2")
        
        # 添加元数据
        meta = ET.SubElement(gexf, "meta")
        meta.set("lastmodifieddate", datetime.now().strftime("%Y-%m-%d"))
        creator = ET.SubElement(meta, "creator")
        creator.text = "HERO Generator"
        
        # 创建图元素
        graph_elem = ET.SubElement(gexf, "graph")
        graph_elem.set("defaultedgetype", "undirected")
        graph_elem.set("mode", "static")
        graph_elem.set("name", "HERO Knowledge Graph")
        
        # 收集所有节点属性
        all_node_attrs = {}
        for node, data in graph.nodes(data=True):
            for attr, val in data.items():
                if attr == "label":
                    continue
                if attr not in all_node_attrs:
                    if isinstance(val, bool):
                        attr_type = "boolean"
                    elif isinstance(val, int):
                        attr_type = "integer"
                    elif isinstance(val, float):
                        attr_type = "double"
                    else:
                        attr_type = "string"
                    all_node_attrs[attr] = attr_type
        
        # 添加节点属性定义
        if all_node_attrs:
            attributes_elem = ET.SubElement(graph_elem, "attributes")
            attributes_elem.set("mode", "static")
            attributes_elem.set("class", "node")
            
            for attr_name, attr_type in sorted(all_node_attrs.items()):
                attr_elem = ET.SubElement(attributes_elem, "attribute")
                attr_elem.set("id", attr_name)
                attr_elem.set("title", attr_name)
                attr_elem.set("type", attr_type)
        
        # 添加边属性定义
        edge_attrs_def = {}
        for u, v, data in graph.edges(data=True):
            for attr, val in data.items():
                if attr not in edge_attrs_def:
                    if isinstance(val, bool):
                        attr_type = "boolean"
                    elif isinstance(val, int):
                        attr_type = "integer"
                    elif isinstance(val, float):
                        attr_type = "double"
                    else:
                        attr_type = "string"
                    edge_attrs_def[attr] = attr_type
        
        if edge_attrs_def:
            e_attributes_elem = ET.SubElement(graph_elem, "attributes")
            e_attributes_elem.set("mode", "static")
            e_attributes_elem.set("class", "edge")
            for attr_name, attr_type in sorted(edge_attrs_def.items()):
                attr_elem = ET.SubElement(e_attributes_elem, "attribute")
                attr_elem.set("id", attr_name)
                attr_elem.set("title", attr_name)
                attr_elem.set("type", attr_type)

        # 添加节点
        nodes_elem = ET.SubElement(graph_elem, "nodes")
        for node, data in graph.nodes(data=True):
            node_elem = ET.SubElement(nodes_elem, "node")
            node_elem.set("id", str(node))
            label = data.get("label", str(node))
            node_elem.set("label", str(label))
            
            # 添加节点属性
            attvalues_elem = ET.SubElement(node_elem, "attvalues")
            for attr_name, attr_value in data.items():
                if attr_name == "label":
                    continue
                attvalue_elem = ET.SubElement(attvalues_elem, "attvalue")
                attvalue_elem.set("for", attr_name)
                
                if isinstance(attr_value, (list, dict)):
                    attvalue_elem.set("value", json.dumps(attr_value, ensure_ascii=False))
                elif isinstance(attr_value, bool):
                    attvalue_elem.set("value", "true" if attr_value else "false")
                else:
                    attvalue_elem.set("value", str(attr_value))
        
        # 添加边
        edges_elem = ET.SubElement(graph_elem, "edges")
        for i, (u, v, data) in enumerate(graph.edges(data=True)):
            edge_elem = ET.SubElement(edges_elem, "edge")
            edge_elem.set("source", str(u))
            edge_elem.set("target", str(v))
            edge_elem.set("id", f"e{i}")
            
            if data:
                attvalues_elem = ET.SubElement(edge_elem, "attvalues")
                for attr_name, attr_value in data.items():
                    attvalue_elem = ET.SubElement(attvalues_elem, "attvalue")
                    attvalue_elem.set("for", attr_name)
                    if isinstance(attr_value, (list, dict)):
                        attvalue_elem.set("value", json.dumps(attr_value, ensure_ascii=False))
                    else:
                        attvalue_elem.set("value", str(attr_value))
        
        # 写入文件
        tree = ET.ElementTree(gexf)
        ET.indent(tree, space="  ", level=0)
        tree.write(filepath, encoding="utf-8", xml_declaration=True)

    def _create_layer_networkx_graph(self, node_names, layer_type):
        """创建单层NetworkX图"""
        layer_graph = nx.Graph()
        
        for node_name in node_names:
            try:
                vertex = self.graph.vs.find(name=node_name)
            except ValueError:
                continue
                
            # 获取所有属性
            node_attrs = {}
            for attr in vertex.attributes():
                if attr not in ["name", "label"]:
                    node_attrs[attr] = vertex[attr]
            
            if "type" in node_attrs:
                node_attrs["node_type"] = node_attrs["type"]
            else:
                node_attrs["node_type"] = layer_type
            
            content = node_attrs.get("content", "")
            if "label" in vertex.attributes():
                label = vertex["label"]
            elif layer_type == "entity":
                label = content
            elif layer_type == "trace":
                label = content[:30] + "..." if len(content) > 30 else content
            else:
                label = node_name
                
            layer_graph.add_node(node_name, label=label, **node_attrs)
        
        # 添加节点之间的边
        for edge in self.graph.es:
            source_name = self.graph.vs[edge.source]["name"]
            target_name = self.graph.vs[edge.target]["name"]
            
            if source_name in layer_graph.nodes and target_name in layer_graph.nodes:
                weight = edge["weight"] if "weight" in edge.attributes() else 1.0
                layer_graph.add_edge(source_name, target_name, weight=weight)
        
        return layer_graph

    def _create_cross_layer_networkx_graph(self, entity_nodes, trace_nodes, fact_nodes=None):
        """创建跨层NetworkX连接图（Unit节点不在图中）"""
        cross_layer_graph = nx.Graph()
        fact_nodes = fact_nodes or []
        all_nodes = entity_nodes + trace_nodes + fact_nodes
        
        for node_name in all_nodes:
            try:
                vertex = self.graph.vs.find(name=node_name)
            except ValueError:
                continue
            
            # 确定层类型（Unit节点不在图中）
            if node_name in entity_nodes:
                layer_type = "entity"
            elif node_name in trace_nodes:
                layer_type = "trace"
            elif node_name in fact_nodes:
                layer_type = "fact"
            else:
                layer_type = "unknown"
                
            node_attrs = {}
            for attr in vertex.attributes():
                if attr not in ["name", "label"]:
                    node_attrs[attr] = vertex[attr]
            
            node_attrs["node_type"] = layer_type
            
            content = node_attrs.get("content", "")
            if "label" in vertex.attributes():
                label = vertex["label"]
            elif layer_type == "entity":
                label = content
            elif layer_type == "trace":
                label = content[:30] + "..." if len(content) > 30 else content
            elif layer_type == "fact":
                label = content[:50] + "..." if len(content) > 50 else content
            else:
                label = node_name
                
            cross_layer_graph.add_node(node_name, label=label, **node_attrs)
        
        # 添加跨层边
        for edge in self.graph.es:
            source_name = self.graph.vs[edge.source]["name"]
            target_name = self.graph.vs[edge.target]["name"]
            
            if source_name in cross_layer_graph.nodes and target_name in cross_layer_graph.nodes:
                source_layer = cross_layer_graph.nodes[source_name]["node_type"]
                target_layer = cross_layer_graph.nodes[target_name]["node_type"]
                
                if source_layer != target_layer:
                    weight = edge["weight"] if "weight" in edge.attributes() else 1.0
                    edge_type = edge["type"] if "type" in edge.attributes() else "cross_layer"
                    cross_layer_graph.add_edge(source_name, target_name, weight=weight, edge_type=edge_type)
        
        return cross_layer_graph

    def save_ppr_result_graph(self, question, pagerank_scores, top_n=None):
        """
        保存 PPR 结果图为 GEXF，包含 PPR 分数属性
        
        Args:
            question: 问题文本（用于文件名）
            pagerank_scores: PPR 全局分数数组 (np.array)
            top_n: 保留的 Top-N 节点及其邻居。如果为 None，则使用配置中的 ppr_viz_top_n 或默认 100
        """
        import re
        
        if top_n is None:
            top_n = getattr(self.config, 'ppr_viz_top_n', 100)
            
        logger.info(f"正在保存 PPR 可视化结果图: {question[:50]}...")
        
        # 1. 过滤非法文件名字符
        safe_question = re.sub(r'[\\/*?:"<>|]', "", question)[:100].strip()
        output_dir = os.path.join(self.config.working_dir, self.dataset_name, "ppr_viz")
        os.makedirs(output_dir, exist_ok=True)
        
        # 2. 找到 Top-N 节点
        # 分数可能包含 NaN (如果节点被隔离)，处理一下
        scores_clean = np.where(np.isnan(pagerank_scores), 0, pagerank_scores)
        node_indices = np.argsort(scores_clean)[::-1]
        top_indices = node_indices[:top_n]
        
        # 3. 创建 NetworkX 图
        viz_graph = nx.Graph()
        
        # 记录已添加的节点
        added_nodes = set()
        
        # 4. 添加 Top-N 节点
        for idx in top_indices:
            if idx >= len(self.vertex_idx_to_node_name):
                continue
            node_name = self.vertex_idx_to_node_name[idx]
            if node_name not in viz_graph:
                vertex = self.graph.vs[idx]
                node_attrs = {
                    "ppr_score": float(scores_clean[idx]),
                    "node_type": vertex["type"] if "type" in vertex.attributes() else "unknown",
                    "content": vertex["content"] if "content" in vertex.attributes() else ""
                }
                # 设置 label
                content = node_attrs["content"]
                if node_attrs["node_type"] == "trace":
                    label = content[:30] + "..." if len(content) > 30 else content
                else:
                    label = content[:50] if content else node_name
                
                viz_graph.add_node(node_name, label=label, **node_attrs)
                added_nodes.add(node_name)
        
        # 5. 添加边（仅限 Top-N 节点之间的边，避免图太大）
        for node_name in added_nodes:
            idx = self.node_name_to_vertex_idx[node_name]
            # 获取相邻节点索引
            neighbors = self.graph.neighbors(idx)
            for neighbor_idx in neighbors:
                neighbor_name = self.vertex_idx_to_node_name[neighbor_idx]
                if neighbor_name in added_nodes:
                    # 获取边属性
                    try:
                        eid = self.graph.get_eid(idx, neighbor_idx)
                        edge = self.graph.es[eid]
                        weight = edge["weight"] if "weight" in edge.attributes() else 1.0
                        edge_type = edge["type"] if "type" in edge.attributes() else "structural"
                        viz_graph.add_edge(node_name, neighbor_name, weight=weight, edge_type=edge_type)
                    except:
                        continue
        
        # 6. 保存
        timestamp = datetime.now().strftime("%H%M%S")
        filepath = os.path.join(output_dir, f"{timestamp}_{safe_question}.gexf")
        self._write_gexf_safe(viz_graph, filepath)
        logger.info(f"✅ PPR 可视化图已保存: {filepath} (Top-{top_n} 节点)")
        
        return filepath
