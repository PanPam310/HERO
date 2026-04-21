"""
问答模块 - 负责问答任务和结果解析
"""
import os
import json
import time
import re
import logging
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
from src.prompt_manager import get_prompt_manager

logger = logging.getLogger(__name__)


class QAMixin:
    """问答相关方法的Mixin类"""

    def _extract_timestamp_from_text(self, text):
        """
        从文本中提取时间戳
        
        格式: [2025-10-01 00:01:45] ...
        
        Args:
            text: 包含时间戳的文本
            
        Returns:
            datetime对象，如果无法解析则返回None
        """
        # 匹配格式: [2025-10-01 00:01:45]
        match = re.match(r'\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\]', text)
        if match:
            try:
                timestamp_str = match.group(1)
                return datetime.strptime(timestamp_str, "%Y-%m-%d %H:%M:%S")
            except ValueError:
                return None
        return None

    def _sort_by_timestamp(self, items, reverse=False):
        """
        按时间戳对项目进行排序
        
        Args:
            items: 文本列表，每个文本格式为 [时间戳] 内容
            reverse: 如果True，按时间从晚到早排序；如果False，按时间从早到晚排序
            
        Returns:
            排序后的文本列表
        """
        def get_sort_key(item):
            timestamp = self._extract_timestamp_from_text(item)
            # 如果无法解析时间戳，将其放在最后（或最前，取决于reverse）
            if timestamp is None:
                # 返回一个极值，确保无时间戳的项目排在最后
                return datetime.max if not reverse else datetime.min
            return timestamp
        
        return sorted(items, key=get_sort_key, reverse=reverse)

    def _parse_llm_response(self, response_text):
        """
        解析LLM响应，优先尝试JSON格式，其次尝试Thought/Answer格式
        
        Args:
            response_text: LLM返回的原始文本
            
        Returns:
            parsed_answer: 解析出的答案文本
        """
        if not response_text:
            return ""
            
        response_text = response_text.strip()
        
        # 0. 预处理：去掉 Markdown 的代码块标记
        clean_text = re.sub(r'```json\s*(.*?)\s*```', r'\1', response_text, flags=re.DOTALL)
        if not clean_text.strip(): # 防止正则替换后变为空
            clean_text = response_text
        
        # 1. 尝试 JSON 解析
        try:
            # 寻找最外层的 {}
            start = clean_text.find('{')
            end = clean_text.rfind('}')
            if start != -1 and end != -1:
                json_str = clean_text[start:end+1]
                # 预先处理一些常见的 JSON 错误，如结尾多余的逗号（虽然简单处理不一定完美，但能覆盖大部分情况）
                json_str = re.sub(r',\s*}', '}', json_str)
                data = json.loads(json_str)
                if isinstance(data, dict):
                    # 优先获取字段名不区分大小写
                    for key in ["answer", "Answer", "答案"]:
                        if key in data:
                            return str(data[key]).strip()
        except Exception:
            pass
            
        # 2. 如果 JSON 解析失败，尝试专门针对 JSON 风格的键值对进行提取 (针对 "answer": "..." 格式)
        json_field_match = re.search(r'["\'](?:answer|Answer|答案)["\']\s*[:：]\s*["\'](.*?)(?<!\\)["\']', clean_text, re.DOTALL)
        if json_field_match:
            return json_field_match.group(1).strip()
            
        # 3. 尝试传统的 Thought/Answer 文本格式解析 (Regex)
        match = re.search(r'(?:\*\*Answer\*\*|Answer|答案)\s*[:：]\s*(.*)', clean_text, re.DOTALL | re.IGNORECASE)
        if match:
            content = match.group(1).strip()
            # 如果匹配到的内容看起来还是 JSON 的一部分（例如以引号结尾并跟着花括号），则尝试清理
            content = re.sub(r'["\']\s*\}?$', '', content).strip()
            return content
            
        # 4. 兜底方案：使用分隔符分割
        parts = re.split(r'(?:Answer|答案)\s*[:：]', clean_text, flags=re.IGNORECASE)
        if len(parts) > 1:
            content = parts[-1].strip()
            content = re.sub(r'["\']\s*\}?$', '', content).strip()
            return content
            
        # 5. 如果都无法解析，最后再回滚到最原始的 response_text
        return response_text

    def load_existing_qa_messages(self, questions, result_dir=None):
        """加载已存在的QA消息，避免重复构建提示词"""
        # 如果提供了result_dir，使用result_dir；否则使用原来的路径
        if result_dir:
            qa_messages_path = os.path.join(result_dir, "qa_messages.json")
        else:
            qa_messages_path = os.path.join(self.config.working_dir, self.dataset_name, "qa_messages.json")
        
        if os.path.exists(qa_messages_path):
            existing_data = json.load(open(qa_messages_path))
            existing_questions = existing_data.get("questions", [])
            existing_all_messages = existing_data.get("all_messages", [])
            
            # 检查问题是否完全匹配
            if len(existing_questions) == len(questions):
                questions_match = True
                for i, question_info in enumerate(questions):
                    if isinstance(question_info, dict):
                        current_question = question_info.get("question", "")
                    else:
                        current_question = str(question_info)
                    
                    if i < len(existing_questions):
                        existing_question = existing_questions[i].get("question", "") if isinstance(existing_questions[i], dict) else str(existing_questions[i])
                    else:
                        questions_match = False
                        break
                    
                    if current_question != existing_question:
                        questions_match = False
                        break
                
                if questions_match:
                    logger.info("检测到相同的QA消息缓存，直接使用已有结果")
                    return existing_all_messages, True
        
        return [], False

    def check_completed_qa(self, questions, import_dir=None, result_dir=None):
        """
        检查是否已经完成QA过程
        
        Args:
            questions: 问题列表
            import_dir: 导入目录，用于检查qa_messages.json
            result_dir: 结果目录，用于检查predictions.json
            
        Returns:
            (bool, str): (是否已完成, 如果已完成则返回predictions.json路径，否则返回None)
        """
        # 检查import_dir中是否存在qa_messages.json
        if import_dir:
            qa_messages_path = os.path.join(import_dir, "qa_messages.json")
            if os.path.exists(qa_messages_path):
                logger.info(f"检测到qa_messages.json: {qa_messages_path}")
                # 检查问题是否匹配
                try:
                    with open(qa_messages_path, "r", encoding="utf-8") as f:
                        existing_data = json.load(f)
                    existing_questions = existing_data.get("questions", [])
                    
                    # 检查问题是否完全匹配
                    if len(existing_questions) == len(questions):
                        questions_match = True
                        for i, question_info in enumerate(questions):
                            if isinstance(question_info, dict):
                                current_question = question_info.get("question", "")
                            else:
                                current_question = str(question_info)
                            
                            if i < len(existing_questions):
                                existing_question = existing_questions[i].get("question", "") if isinstance(existing_questions[i], dict) else str(existing_questions[i])
                            else:
                                questions_match = False
                                break
                            
                            if current_question != existing_question:
                                questions_match = False
                                break
                        
                        if questions_match:
                            # 检查result_dir中是否存在predictions.json
                            if result_dir:
                                predictions_path = os.path.join(result_dir, "predictions.json")
                                if os.path.exists(predictions_path):
                                    logger.info(f"检测到predictions.json: {predictions_path}")
                                    return True, predictions_path
                                else:
                                    logger.warning(f"qa_messages.json存在但predictions.json不存在，将跳过QA过程")
                                    # 即使predictions.json不存在，如果用户要求跳过QA，我们也返回True
                                    # 但返回None表示predictions.json路径不存在
                                    return True, None
                except Exception as e:
                    logger.warning(f"读取qa_messages.json失败: {e}")
                    return False, None
        
        return False, None

    def qa_from_cached_messages(self, questions, import_dir=None, result_dir=None):
        """
        从缓存的qa_messages.json执行QA过程（只执行LLM推理部分）
        
        Args:
            questions: 问题列表
            import_dir: 导入目录，用于加载qa_messages.json
            result_dir: 结果保存目录
            
        Returns:
            retrieval_results: 包含预测答案的结果列表
        """
        logger.info("=== 从缓存执行问答处理 ===")
        logger.info(f"需要处理的问题数量: {len(questions)}")
        
        # 从import_dir加载qa_messages.json
        if not import_dir:
            logger.error("import_dir未提供，无法加载qa_messages.json")
            return []
        
        qa_messages_path = os.path.join(import_dir, "qa_messages.json")
        if not os.path.exists(qa_messages_path):
            logger.error(f"qa_messages.json不存在: {qa_messages_path}")
            return []
        
        logger.info(f"从缓存加载QA消息: {qa_messages_path}")
        with open(qa_messages_path, "r", encoding="utf-8") as f:
            qa_data = json.load(f)
        
        all_messages = qa_data.get("all_messages", [])
        # 使用qa_messages.json中的questions，因为它们包含完整的答案信息
        cached_questions = qa_data.get("questions", questions)
        
        if len(all_messages) != len(cached_questions):
            logger.error(f"消息数量({len(all_messages)})与问题数量({len(cached_questions)})不匹配")
            return []
        
        logger.info(f"成功加载 {len(all_messages)} 个QA消息和 {len(cached_questions)} 个问题")
        
        logger.info("步骤1: 并行调用LLM进行问答...")
        logger.info(f"使用 {self.config.max_workers} 个工作线程")
        
        def safe_llm_infer(messages):
            """安全的LLM推理函数，处理各种错误情况"""
            try:
                return self.llm_model.infer(messages)
            except Exception as e:
                error_msg = str(e)
                # 检查是否是内容审核错误
                if "data_inspection_failed" in error_msg or "inappropriate content" in error_msg.lower():
                    logger.warning(f"LLM输出被内容审核拦截，返回空答案: {error_msg}")
                    return ""
                # 检查是否是请求参数错误
                elif "BadRequestError" in error_msg or "400" in error_msg:
                    logger.warning(f"LLM请求参数错误，返回空答案: {error_msg}")
                    return ""
                # 其他未知错误
                else:
                    logger.warning(f"LLM推理出错，返回空答案: {error_msg}")
                    return ""
        
        with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
            all_qa_results = list(tqdm(
                executor.map(safe_llm_infer, all_messages),
                total=len(all_messages),
                desc="QA Reading (Parallel)"
            ))
        
        logger.info("步骤2: 解析LLM回答...")
        
        # 构建retrieval_results格式的结果
        retrieval_results = []
        success_count = 0
        empty_count = 0
        
        for i, (qa_result, question_info) in enumerate(zip(all_qa_results, cached_questions)):
            # 构建retrieval_result格式
            if isinstance(question_info, dict):
                retrieval_result = question_info.copy()
                question = question_info.get("question", "")
            else:
                retrieval_result = {"question": str(question_info)}
                question = str(question_info)
            
            # 确保gold_answer字段存在（从answer字段转换）
            if "gold_answer" not in retrieval_result:
                if "answer" in retrieval_result:
                    retrieval_result["gold_answer"] = retrieval_result["answer"]
                else:
                    retrieval_result["gold_answer"] = ""
            
            if qa_result == "":
                # LLM返回空的情况
                pred_ans = ""
                empty_count += 1
                logger.warning(f"问题 {i+1}: LLM返回空答案，可能由于内容审核或请求错误")
            else:
                # 使用统一的解析函数
                pred_ans = self._parse_llm_response(qa_result)
                success_count += 1
                
                # 如果返回了整段文本，且文本很长，可能解析失败了，记录一下
                if pred_ans == qa_result and len(qa_result) > 100:
                    logger.warning(f"问题 {i+1}: 无法解析回答格式，使用原始回答")
            
            retrieval_result["pred_answer"] = pred_ans
            # 添加一些默认字段以保持格式一致
            if "sorted_trace" not in retrieval_result:
                retrieval_result["sorted_trace"] = []
            if "sorted_trace_scores" not in retrieval_result:
                retrieval_result["sorted_trace_scores"] = []
            
            retrieval_results.append(retrieval_result)
        
        logger.info(f"问答处理完成: {success_count}/{len(cached_questions)} 个问题成功解析答案，{empty_count} 个问题返回空答案")
        logger.info("=== 从缓存执行问答处理完成 ===")
        
        return retrieval_results

    def save_qa_messages(self, questions, all_messages, result_dir=None):
        """保存QA消息到缓存文件"""
        # 如果提供了result_dir，使用result_dir；否则使用原来的路径
        if result_dir:
            qa_messages_path = os.path.join(result_dir, "qa_messages.json")
            os.makedirs(result_dir, exist_ok=True)
        else:
            qa_messages_path = os.path.join(self.config.working_dir, self.dataset_name, "qa_messages.json")
            os.makedirs(os.path.dirname(qa_messages_path), exist_ok=True)
        
        cache_data = {
            "questions": questions,
            "all_messages": all_messages,
            "timestamp": str(time.time())
        }
        
        with open(qa_messages_path, "w") as f:
            json.dump(cache_data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"QA消息已缓存到: {qa_messages_path}")

    def qa(self, questions, result_dir=None,import_dir=None):
        """
        执行问答任务
        
        Args:
            questions: 问题列表
            result_dir: 结果保存目录，如果提供，qa_messages.json将保存到此目录；否则保存到默认路径
        """
        logger.info("=== 开始问答处理 ===")
        logger.info(f"需要处理的问题数量: {len(questions)}")
        
        
        logger.info("步骤2: 检查QA消息缓存...")
        # all_messages, has_cached_messages = self.load_existing_qa_messages(questions, result_dir=result_dir)
        all_messages, has_cached_messages = self.load_existing_qa_messages(questions, result_dir=import_dir)
        print(f"import_dir: {import_dir}，has_cached_messages: {has_cached_messages}")
        
        if not has_cached_messages:
            logger.info("步骤1: 执行文档检索（并发）...")
            retrieval_results = self.retrieve(questions)
            num_retrieved = len(retrieval_results)
            logger.info(f"检索完成，获取到 {num_retrieved} 个检索结果")
            logger.info("步骤3: 构建LLM提示词...")
            # 使用提示词管理器获取系统提示词
            prompt_manager = get_prompt_manager()
            system_prompt = prompt_manager.get_qa_system_prompt()
            is_personamem = prompt_manager.is_personamem()
            
            logger.info(f"  数据集类型: {'PersonaMem (选择题)' if is_personamem else '通用'}")
            
            for i, retrieval_result in enumerate(retrieval_results):
                question_info = questions[i] if i < len(questions) else {}
                question = retrieval_result["question"]
                sorted_trace = retrieval_result["sorted_trace"]
                sorted_trace_scores = retrieval_result.get("sorted_trace_scores", [])
                
                logger.info(f"问题 {i+1}: {question[:50]}...")
                logger.info(f"  检索到 {len(sorted_trace)} 个相关trace")
                
                # 根据配置选择排序方式
                trace_sort_mode = getattr(self.config, 'trace_sort_mode', 'similarity').lower()
                if trace_sort_mode == 'similarity' and sorted_trace_scores and len(sorted_trace_scores) > 0:
                    # 按相似度顺序排序（相似度低的在前）
                    # sorted_trace 和 sorted_trace_scores 已经按相似度从高到低排序，需要反转
                    sorted_traces = list(reversed(sorted_trace))
                    sorted_trace_scores = list(reversed(sorted_trace_scores))
                    # 安全地格式化最低分，确保是数字类型
                    try:
                        score_value = float(sorted_trace_scores[0])
                        lowest_score = f"{score_value:.4f}"
                    except (ValueError, TypeError, IndexError):
                        lowest_score = str(sorted_trace_scores[0]) if sorted_trace_scores else 'N/A'
                    logger.info(f"  使用相似度排序（顺序），最低分: {lowest_score}")
                else:
                    # 按时间排序（从早到晚）
                    sorted_traces = self._sort_by_timestamp(sorted_trace, reverse=False)
                    logger.info(f"  使用时间排序（从早到晚）")
                
                # 构建 traces 文本
                traces_text = ""
                for trace in sorted_traces:
                    traces_text += f"{trace}\n"
                
                # 构建 facts 文本
                facts_text = ""
                retrieved_facts = retrieval_result.get("retrieved_facts", [])
                if retrieved_facts:
                    # 根据配置选择排序方式
                    fact_sort_mode = getattr(self.config, 'fact_sort_mode', 'similarity').lower()
                    if fact_sort_mode == 'similarity':
                        # Facts 在检索时已经按相似度从高到低排序，保持原顺序即可
                        sorted_facts = retrieved_facts
                        logger.info(f"  使用相似度排序（facts，倒序）")
                    else:
                        # 按时间排序（从早到晚）
                        sorted_facts = self._sort_by_timestamp(retrieved_facts, reverse=False)
                        logger.info(f"  使用时间排序（facts，从早到晚）")
                    
                    for fact_info in sorted_facts:
                        facts_text += f"{fact_info}\n"
                
                

                # 构建选项文本（PersonaMem 专用）
                options_text = ""
                if is_personamem:
                    all_options = question_info.get("all_options", {})
                    if isinstance(all_options, dict):
                        for key, value in sorted(all_options.items()):
                            options_text += f"{key} {value}\n"
                    elif isinstance(all_options, list):
                        for opt in all_options:
                            options_text += f"{opt}\n"
                    elif isinstance(all_options, str):
                        options_text = all_options
                
                # 使用提示词管理器格式化用户提示词
                prompt_user = prompt_manager.format_qa_user_prompt(
                    traces=traces_text,
                    question=question,
                    facts_section=facts_text,
                    options=options_text
                )
                
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt_user}
                ]
                all_messages.append(messages)
            
            # 保存QA消息到缓存
            self.save_qa_messages(questions, all_messages, result_dir=result_dir)
            logger.info("步骤4: 并行调用LLM进行问答...")
        else:
            logger.info("使用缓存的QA消息，跳过提示词构建步骤")
            logger.info("步骤3: 并行调用LLM进行问答...")
            # 当使用缓存消息时，需要从questions构建retrieval_results格式
            retrieval_results = []
            for question_info in questions:
                if isinstance(question_info, dict):
                    retrieval_result = question_info.copy()
                else:
                    retrieval_result = {"question": str(question_info)}
                # 添加一些默认字段以保持格式一致
                if "sorted_trace" not in retrieval_result:
                    retrieval_result["sorted_trace"] = []
                if "sorted_trace_scores" not in retrieval_result:
                    retrieval_result["sorted_trace_scores"] = []
                retrieval_results.append(retrieval_result)
        
        logger.info(f"使用 {self.config.max_workers} 个工作线程")
        
        def safe_llm_infer(messages):
            """安全的LLM推理函数，处理各种错误情况"""
            try:
                # return "没有调用LLM，我注释掉了"
                return self.llm_model.infer(messages)
            except Exception as e:
                error_msg = str(e)
                # 检查是否是内容审核错误
                if "data_inspection_failed" in error_msg or "inappropriate content" in error_msg.lower():
                    logger.warning(f"LLM输出被内容审核拦截，返回空答案: {error_msg}")
                    return ""
                # 检查是否是请求参数错误
                elif "BadRequestError" in error_msg or "400" in error_msg:
                    logger.warning(f"LLM请求参数错误，返回空答案: {error_msg}")
                    return ""
                # 其他未知错误
                else:
                    logger.warning(f"LLM推理出错，返回空答案: {error_msg}")
                    return ""
        
        with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
            all_qa_results = list(tqdm(
                executor.map(safe_llm_infer, all_messages),
                total=len(all_messages),
                desc="QA Reading (Parallel)"
            ))
        
        logger.info("步骤4: 解析LLM回答...")
        success_count = 0
        empty_count = 0
        for qa_result, question_info in zip(all_qa_results, retrieval_results):
            if qa_result == "":
                # LLM返回空的情况
                pred_ans = ""
                empty_count += 1
                logger.warning(f"LLM返回空答案，可能由于内容审核或请求错误")
            else:
                # 使用统一的解析函数
                pred_ans = self._parse_llm_response(qa_result)
                success_count += 1
                
                # 如果返回了整段文本，且文本很长，可能解析失败了，记录一下
                if pred_ans == qa_result and len(qa_result) > 100:
                    logger.warning(f"无法解析回答格式，使用原始回答")
            question_info["pred_answer"] = pred_ans
        
        logger.info(f"问答处理完成: {success_count}/{len(questions)} 个问题成功解析答案，{empty_count} 个问题返回空答案")
        logger.info("=== 问答处理完成 ===")
        
        return retrieval_results
