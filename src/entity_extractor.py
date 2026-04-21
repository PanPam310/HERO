from collections import defaultdict
from tqdm import tqdm
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

class LLMNER:
    def __init__(self, llm_model, split_strategy="length", max_length=25):
        self.llm_model = llm_model
        self.split_strategy = split_strategy
        self.max_length = max_length

    def _split_into_sentences(self, text, min_length=15, strategy=None, max_length=None):
        """
        Split text into units based on punctuation and length constraint or speaker turns.
        """
        strategy = strategy or self.split_strategy
        max_length = max_length or self.max_length
        
        if strategy == "speaker":
            # 按照发言人拆分
            # 首先识别所有的 turns，处理跨行的情况
            lines = [s.strip() for s in text.split('\n') if s.strip()]
            turns = []
            # 匹配 "Name said," 或者 "Name said:" 等模式
            speaker_pattern = r'^([^:]+?)\s+said,?\s*'
            
            for line in lines:
                if re.match(speaker_pattern, line):
                    turns.append(line)
                else:
                    if turns:
                        turns[-1] += " " + line
                    else:
                        turns.append(line)
            
            final_segments = []
            for turn in turns:
                if len(turn) <= max_length:
                    final_segments.append(turn)
                else:
                    # 超过长度限制，提取发言人并拆分内容
                    speaker_match = re.match(speaker_pattern, turn)
                    speaker_prefix = ""
                    content = turn
                    if speaker_match:
                        speaker_prefix = speaker_match.group(0)
                        content = turn[len(speaker_prefix):]
                    
                    # 使用标点进行拆分
                    punctuation_pattern = r'(?<=[.!?\u3002\uff01\uff1f])\s+|(?<=[.!?\u3002\uff01\uff1f]\")\s+'
                    sub_segments = re.split(punctuation_pattern, content.strip())
                    
                    current_piece = speaker_prefix
                    for seg in sub_segments:
                        seg = seg.strip()
                        if not seg:
                            continue
                        
                        # 如果加上这一段超过了 max_length，先推入当前积累的trace
                        if len(current_piece) + len(seg) + 1 > max_length and current_piece != speaker_prefix:
                            final_segments.append(current_piece.strip())
                            current_piece = speaker_prefix + seg
                        else:
                            if current_piece == speaker_prefix:
                                current_piece += seg
                            else:
                                current_piece += " " + seg
                    
                    if current_piece and current_piece != speaker_prefix:
                        final_segments.append(current_piece.strip())
                    elif current_piece == speaker_prefix and speaker_prefix and not final_segments:
                        final_segments.append(current_piece.strip())
            return final_segments

        # 增强的分句逻辑，支持中英文标点
        # 在 .!? 以及中文的 。！？ 之后，或者在引号包裹的标点之后，或者在换行符处拆分
        pattern = r'(?<=[.!?\u3002\uff01\uff1f])\s+|(?<=[.!?\u3002\uff01\uff1f]\")\s+|\n+'
        segments = re.split(pattern, text.strip())
        
        units = []
        current_sent = ""
        for seg in segments:
            seg = seg.strip()
            if not seg:
                continue
            if current_sent:
                current_sent += " " + seg
            else:
                current_sent = seg
            
            if len(current_sent) >= min_length:
                units.append(current_sent)
                current_sent = ""
        
        # 处理剩余的trace
        if current_sent:
            if units:
                units[-1] += " " + current_sent
            else:
                units.append(current_sent)
        return units

    def batch_ner(self, hash_id_to_trace, max_workers, batch_size=10, split_strategy=None):
        trace_items = list(hash_id_to_trace.items())
        trace_hash_id_to_entities = {}
        unit_to_entities_global = defaultdict(list)

        print(f"使用 LLM 开始 NER 处理，共 {len(trace_items)} 个trace，批次大小: {batch_size}")

        # 1. 对所有trace进行分句，并记录关系
        trace_to_units = {}
        all_unique_units = set()
        
        for hash_id, trace in trace_items:
            sents = self._split_into_sentences(trace, strategy=split_strategy)
            trace_to_units[hash_id] = sents
            for s in sents:
                all_unique_units.add(s)
        
        unique_units = list(all_unique_units)
        print(f"分unit完成，共 {len(unique_units)} 个唯一unit待处理")

        # 2. 将unit分组，每组 batch_size 个
        unit_batches = [unique_units[i:i + batch_size] for i in range(0, len(unique_units), batch_size)]

        # 3. 定义处理批次unit的函数
        def process_unit_batch(batch):
            # 使用数字 ID 作为 key，避免unit内容过长导致 JSON 解析问题或 LLM 修改 key
            id_to_sent = {str(idx + 1): unit for idx, unit in enumerate(batch)}
            formatted_texts = "\n".join([f"[{idx+1}] {unit}" for idx, unit in enumerate(batch)])
            
            prompt = f"""Extract concise, high-value entities (Nouns) for a Knowledge Graph from each segment.
                    Segments:
                    {formatted_texts}

                    Rules:
                        - **People & Roles **: Names, roles, professions,...
                        - **Organizations**: Companies, institutions, agencies
                        - **Locations**: Geographical places, facilities, regions
                        - **Concepts**: Technical terms, theories, ideas, doctrines
                        - **Products/Objects**: Technologies, items, specific products
                        - **Events**: Occurrences, milestones, conflicts
                        - **Time/Metrics**: Critical dates, numbers with units
                    Output: Return ONLY a valid JSON object (keys are IDs, values are lists). No preamble.
                    Example: {{"1": ["Entity A", "Entity B"]}}

                    JSON:"""
            
            messages = [
                {"role": "system", "content": "You are a specialized Named Entity Recognition (NER) assistant."},
                {"role": "user", "content": prompt}
            ]
            
            batch_results = {unit: [] for unit in batch}
            try:
                response = self.llm_model.infer(messages)
                # 尝试从响应中提取 JSON
                json_match = re.search(r'\{.*\}', response, re.DOTALL)
                if json_match:
                    res_json = json.loads(json_match.group())
                    for sent_id, entities in res_json.items():
                        if sent_id in id_to_sent and isinstance(entities, list):
                            original_sent = id_to_sent[sent_id]
                            batch_results[original_sent] = [str(e).upper() for e in entities if e] # 统一转大写
                else:
                    logger.warning(f"LLM batch NER failed to find JSON in response: {response[:100]}...")
                return batch_results
            except Exception as e:
                logger.error(f"LLM NER error for batch: {e}")
                return batch_results

        # 4. 并行处理批次
        unit_to_results = {}
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = list(tqdm(
                executor.map(process_unit_batch, unit_batches),
                total=len(unit_batches),
                desc="LLM NER 批次化处理"
            ))
            for batch_res in results:
                unit_to_results.update(batch_res)

        # 5. 组装结果
        for hash_id, sents in trace_to_units.items():
            trace_entities = set()
            for unit in sents:
                ents = unit_to_results.get(unit, [])
                if ents:
                    trace_entities.update(ents)
                    unit_to_entities_global[unit].extend(ents)
            trace_hash_id_to_entities[hash_id] = list(trace_entities)


        # 对全局unit实体去重
        for unit in unit_to_entities_global:
            unit_to_entities_global[unit] = list(set(unit_to_entities_global[unit]))

        print(f"LLM NER处理完成，共识别 {sum(len(entities) for entities in trace_hash_id_to_entities.values())} 个实体")
        return trace_hash_id_to_entities, unit_to_entities_global, trace_to_units


    def question_ner(self, question: str):
        prompt = f"""Extract concise, high-value entities (Nouns) for a Knowledge Graph from the question.
                Question: {question}

                Rules:
                    - **People & Roles **: Names, roles, professions,...
                    - **Organizations**: Companies, institutions, agencies
                    - **Locations**: Geographical places, facilities, regions
                    - **Concepts**: Technical terms, theories, ideas, doctrines
                    - **Products/Objects**: Technologies, items, specific products
                    - **Events**: Occurrences, milestones, conflicts
                    - **Time/Metrics**: Critical dates, numbers with units
                Output: Return ONLY a valid JSON list of entities. No preamble.
                Example: ["Entity A", "Entity B"]

                JSON:"""
        
        messages = [
            {"role": "system", "content": "You are a specialized Named Entity Recognition (NER) assistant."},
            {"role": "user", "content": prompt}
        ]
        
        try:
            response = self.llm_model.infer(messages)
            json_match = re.search(r'\[.*\]', response, re.DOTALL)
            if json_match:
                entities = json.loads(json_match.group())
                return {e.upper() for e in entities} # 统一转大写
        except Exception as e:
            logger.error(f"LLM question NER error: {e}")
        
        return set()

    def batch_question_ner(self, texts: list, max_workers=4, batch_size=10):
        """Batch NER over a list of texts (e.g. facts). Returns {text: set(entities)}."""
        batches = [texts[i:i + batch_size] for i in range(0, len(texts), batch_size)]

        def _process_batch(batch):
            id_to_text = {str(idx + 1): t for idx, t in enumerate(batch)}
            formatted = "\n".join(f"[{idx+1}] {t}" for idx, t in enumerate(batch))

            prompt = f"""Extract concise, high-value entities (Nouns) for a Knowledge Graph from each segment.
                    Segments:
                    {formatted}

                    Rules:
                        - **People & Roles **: Names, roles, professions,...
                        - **Organizations**: Companies, institutions, agencies
                        - **Locations**: Geographical places, facilities, regions
                        - **Concepts**: Technical terms, theories, ideas, doctrines
                        - **Products/Objects**: Technologies, items, specific products
                        - **Events**: Occurrences, milestones, conflicts
                        - **Time/Metrics**: Critical dates, numbers with units
                    Output: Return ONLY a valid JSON object (keys are IDs, values are lists). No preamble.
                    Example: {{"1": ["Entity A", "Entity B"]}}

                    JSON:"""

            messages = [
                {"role": "system", "content": "You are a specialized Named Entity Recognition (NER) assistant."},
                {"role": "user", "content": prompt}
            ]

            result = {t: set() for t in batch}
            try:
                response = self.llm_model.infer(messages)
                json_match = re.search(r'\{.*\}', response, re.DOTALL)
                if json_match:
                    res_json = json.loads(json_match.group())
                    for sent_id, entities in res_json.items():
                        if sent_id in id_to_text and isinstance(entities, list):
                            original = id_to_text[sent_id]
                            result[original] = {str(e).upper() for e in entities if e}
                else:
                    logger.warning(f"batch_question_ner: no JSON in response: {response[:100]}...")
            except Exception as e:
                logger.error(f"batch_question_ner error: {e}")
            return result

        all_results = {}
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            for batch_res in tqdm(
                executor.map(_process_batch, batches),
                total=len(batches),
                desc="  Facts NER (batched)"
            ):
                all_results.update(batch_res)

        return all_results