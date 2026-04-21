import json
import os
import re
import math
import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from src.utils import (
    normalize_answer,
    setup_logging
)
from dotenv import load_dotenv
from src.utils import LLM_Model
from src.evaluation_utils import (
    analyze_aggregated_metrics, 
    calculate_locomo_f1, 
    calculate_bleu1_score
)
from src.prompt_manager import get_prompt_manager

load_dotenv()
logger = logging.getLogger(__name__)

class Evaluator:
    def __init__(self, llm_model, predictions_path,dataset_name=None):
        self.llm_model = llm_model
        self.predictions_path = predictions_path
        self.prediction_results = self.load_predictions()
        self.prompt_manager = get_prompt_manager()
        self.dataset_root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset")
        # 先设置 dataset_name，因为 load_questions_map() 会用到它
        if dataset_name is not None:
            self.dataset_name = dataset_name
        else:
            self.dataset_name = None
        self.questions_map = self.load_questions_map()
    def determine_dataset_name_from_path(self):
        """
        Attempt to extract dataset name from predictions path.
        Assumes structure: .../results/<dataset_name>/<timestamp>/predictions.json
        """
        if self.dataset_name is not None:
            return self.dataset_name
        else:
            try:
                # Split path parts
                parts = self.predictions_path.split(os.sep)
                # Find 'results' index and look after it
                if 'results' in parts:
                    idx = parts.index('results')
                    # Assuming dataset name can be nested (e.g. locomo/locomo_conv-26_128)
                    # And ends before the timestamp directory (which is the parent of predictions.json)
                    # predictions.json is at index -1, timestamp at -2
                    # dataset parts are from idx+1 to -2
                    dataset_parts = parts[idx+1:-2]
                    return os.path.join(*dataset_parts)
            except Exception as e:
                logger.warning(f"Could not determine dataset name from path: {e}")
            return None

    def load_questions_map(self):
        """
        Load questions.json to get ground truth evidence.
        Returns a dictionary mapping question text to evidence list.
        If questions.json is not found, returns empty dict and evaluation will continue without retrieval metrics.
        """
        dataset_name = self.determine_dataset_name_from_path()
        if not dataset_name:
            logger.info("Dataset name could not be determined, skipping retrieval metrics. Evaluation will continue normally.")
            return {}

        # Construct potential paths for questions.json
        # Handle cases where dataset_name might be 'locomo/locomo_conv-26_128'
        # questions.json should be in dataset/locomo/locomo_conv-26_128/questions.json
        
        # We need to handle the absolute path correctly
        # The script is in src/, so project root is ../
        # dataset_root is computed in __init__
        
        questions_path = os.path.join(self.dataset_root, dataset_name, "questions.json")
        
        if not os.path.exists(questions_path):
             # questions.json is optional - evaluation can continue without it
             logger.info(f"questions.json not found at {questions_path}. Evaluation will continue without retrieval metrics.")
             return {}
             
        try:
            with open(questions_path, 'r', encoding='utf-8') as f:
                questions_data = json.load(f)
            
            # Create map: question_text -> detail_evidence (list of strings)
            q_map = {}
            for q in questions_data:
                # Normalize question text as key to avoid mismatch due to minor spacing
                q_text = q.get('question', '').strip()
                evidence = q.get('detail_evidence', [])
                if q_text:
                    q_map[q_text] = evidence
            
            logger.info(f"Loaded {len(q_map)} questions for retrieval evaluation.")
            return q_map
        except Exception as e:
            logger.warning(f"Error loading questions.json: {e}. Evaluation will continue without retrieval metrics.")
            return {}

    def calculate_retrieval_at_k(self, retrieved_traces, evidence_texts, k):
        """
        Check if any evidence text is contained in the top k retrieved traces.
        """
        if not evidence_texts:
            return 0.0
            
        top_k = retrieved_traces[:k]
        
        for evidence in evidence_texts:
            evidence_norm = evidence.lower().strip()
            # If evidence is very short, be careful, but usually it's a unit
            if not evidence_norm:
                continue
                
            for trace in top_k:
                trace_norm = trace.lower().strip()
                if evidence_norm in trace_norm:
                    return 1.0
        
        return 0.0


    def load_predictions(self):
        with open(self.predictions_path, "r", encoding="utf-8") as f:
            return json.load(f)
    
    def extract_choice_from_answer(self, answer: str) -> str:
        """
        从答案中提取选项字母 (a)/(b)/(c)/(d)
        
        Args:
            answer: 模型生成的答案
        
        Returns:
            提取的选项，如 "(a)"，如果未找到则返回空字符串
        """
        if not answer:
            return ""
        
        answer_lower = answer.lower()
        
        # 尝试多种匹配模式
        # 1. 匹配 (a), (b), (c), (d) 格式
        match = re.search(r'\(([a-d])\)', answer_lower)
        if match:
            return f"({match.group(1)})"
        
        # 2. 匹配 "Answer: a" 或 "答案: a" 格式
        match = re.search(r'(?:answer|答案)\s*[:：]\s*\(?([a-d])\)?', answer_lower)
        if match:
            return f"({match.group(1)})"
        
        # 3. 匹配独立的 a/b/c/d（通常在末尾）
        match = re.search(r'\b([a-d])\b\s*$', answer_lower.strip())
        if match:
            return f"({match.group(1)})"
        
        # 4. 匹配 "选择 a" 或 "choose a" 格式
        match = re.search(r'(?:选择|choose|select)\s*\(?([a-d])\)?', answer_lower)
        if match:
            return f"({match.group(1)})"
        
        return ""
    
    def calculate_exact_match_accuracy(self, pre_answer: str, gold_ans: str) -> float:
        """
        计算选择题的 Exact Match 准确率（PersonaMem 专用）
        
        Args:
            pre_answer: 模型生成的答案
            gold_ans: 金标准答案，如 "(a)"
        
        Returns:
            1.0 如果匹配，否则 0.0
        """
        if not pre_answer or not gold_ans:
            return 0.0
        
        # 从预测答案中提取选项
        predicted_choice = self.extract_choice_from_answer(pre_answer)
        
        # 标准化金标准答案
        gold_choice = gold_ans.lower().strip()
        if not gold_choice.startswith("("):
            gold_choice = f"({gold_choice})"
        
        # 比较
        is_correct = predicted_choice == gold_choice
        
        if is_correct:
            logger.debug(f"选择题匹配成功: 预测={predicted_choice}, 标准={gold_choice}")
        else:
            logger.debug(f"选择题匹配失败: 预测={predicted_choice}, 标准={gold_choice}, 原答案={pre_answer[:100]}")
        
        return 1.0 if is_correct else 0.0
    
    def _parse_default_eval_response(self, response: str) -> float:
        """解析默认风格 (CORRECT/WRONG JSON) 的评估响应"""
        try:
            json_str = response.strip()
            if "```json" in json_str:
                json_str = json_str.split("```json")[-1].split("```")[0].strip()
            elif "{" in json_str:
                json_str = json_str[json_str.find("{"):json_str.rfind("}")+1]
            
            result = json.loads(json_str)
            label = result.get("label", "WRONG")
        except:
            if "CORRECT" in response.upper() and "WRONG" not in response.upper():
                label = "CORRECT"
            else:
                label = "WRONG"

        return 1.0 if label.strip().upper() == "CORRECT" else 0.0

    def _parse_lightmem_eval_response(self, response: str) -> float:
        """解析 lightmem 风格 (yes/no) 的评估响应"""
        response_lower = response.strip().lower()
        if "yes" in response_lower and "no" not in response_lower:
            return 1.0
        elif "no" in response_lower and "yes" not in response_lower:
            return 0.0
        # 如果同时包含 yes 和 no，或都不包含，取最后出现的
        last_yes = response_lower.rfind("yes")
        last_no = response_lower.rfind("no")
        if last_yes > last_no:
            return 1.0
        elif last_no > last_yes:
            return 0.0
        return 0.0

    def calculate_llm_accuracy(self, question, pre_answer, gold_ans):
        """
        计算 LLM Judge 准确率
        根据数据集类型自动选择评估方式：
        - PersonaMem: 使用 Exact Match
        - 其他数据集: 使用 LLM Judge
        支持 eval_prompt_style: "default" (CORRECT/WRONG) 或 "lightmem" (yes/no)
        """
        if not pre_answer:
            return 0.0
        
        # 检查是否使用 LLM Judge
        if not self.prompt_manager.use_llm_judge():
            # PersonaMem: 使用 Exact Match
            return self.calculate_exact_match_accuracy(pre_answer, gold_ans)
        
        # 其他数据集: 使用 LLM Judge
        system_prompt = self.prompt_manager.get_evaluate_system_prompt()
        user_prompt = self.prompt_manager.format_evaluate_prompt(
            question=question,
            gold_answer=gold_ans,
            generated_answer=pre_answer
        )
        
        try:
            response = self.llm_model.infer([
                {"role": "system", "content": system_prompt}, 
                {"role": "user", "content": user_prompt}
            ])
            logger.info(f"system_prompt:{system_prompt}")
            logger.info(f"user_prompt:{user_prompt}")
            logger.info(f"response:{response}")
            
            eval_style = self.prompt_manager.get_eval_prompt_style()
            if eval_style == "lightmem":
                return self._parse_lightmem_eval_response(response)
            else:
                return self._parse_default_eval_response(response)
        except Exception as e:
            logger.error(f"LLM evaluation failed: {e}")
            return 0.0

    def evaluate_sig_sample(self, idx, prediction):
        # Support multiple field name formats for compatibility
        # Try pred_answer first, then answer (for different result formats)
        pre_answer = str(prediction.get("pred_answer", prediction.get("answer", "")))
        # Try gold_answer first, then golden_answer (for different result formats)
        gold_ans = str(prediction.get("gold_answer", prediction.get("golden_answer", "")))
        question = prediction.get("question", "")
        # Support both 'category' and 'question_type'; keep string names as-is, only parse digit strings to int
        category = prediction.get('category', prediction.get('question_type', 'unknown'))
        if isinstance(category, str) and category.isdigit():
            category = int(category)
        elif category is None or (isinstance(category, str) and not category.strip()):
            category = 'unknown'
        
        # 1. LLM Judge Accuracy
        llm_acc = self.calculate_llm_accuracy(question, pre_answer, gold_ans)
        
        # 2. LoCoMo style F1 (uses category-specific logic)
        f1 = calculate_locomo_f1(pre_answer, gold_ans, category)
        
        # 3. BLEU-1
        bleu1 = calculate_bleu1_score(pre_answer, gold_ans)
        
        # 4. Retrieval Accuracy (Recall@K)
        retrieval_metrics = {}
        if self.questions_map:
            q_text = question.strip()
            evidence_texts = self.questions_map.get(q_text, [])
            sorted_traces = prediction.get("sorted_trace", [])
            
            if evidence_texts and sorted_traces:
                retrieval_metrics['recall_at_5'] = self.calculate_retrieval_at_k(sorted_traces, evidence_texts, 5)
                retrieval_metrics['recall_at_10'] = self.calculate_retrieval_at_k(sorted_traces, evidence_texts, 10)
                retrieval_metrics['recall_at_20'] = self.calculate_retrieval_at_k(sorted_traces, evidence_texts, 20)
            else:
                retrieval_metrics['recall_at_5'] = 0.0
                retrieval_metrics['recall_at_10'] = 0.0
                retrieval_metrics['recall_at_20'] = 0.0
        
        return idx, llm_acc, f1, bleu1, retrieval_metrics

    def evaluate(self, max_workers=10):
        total = len(self.prediction_results)
        if total == 0:
            logger.warning("No prediction results to evaluate.")
            return 0.0, 0.0

        print(f"Starting evaluation of {total} samples...")
        if not self.questions_map:
            print("Note: questions.json not found. Retrieval metrics (Recall@K) will be skipped, but other metrics (LLM Accuracy, F1, BLEU-1) will be calculated normally.")
        
        sample_details = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(self.evaluate_sig_sample, idx, pred): idx 
                for idx, pred in enumerate(self.prediction_results)
            }

            pbar = tqdm(total=total, desc="Evaluating", unit="sample")
            results_in_order = [None] * total

            for future in as_completed(futures):
                idx, llm_acc, f1, bleu1, retrieval_metrics = future.result()
                
                prediction = self.prediction_results[idx]
                
                # Enrichment - support multiple field name formats
                # Get category; keep string names as-is, only parse digit strings to int
                category = prediction.get("category", prediction.get("question_type", "unknown"))
                if isinstance(category, str) and category.isdigit():
                    category = int(category)
                elif category is None or (isinstance(category, str) and not category.strip()):
                    category = "unknown"
                
                detail = {
                    "question": prediction.get("question", ""),
                    "category": category,
                    "question_type": category,
                    "predicted_answer": prediction.get("pred_answer", prediction.get("answer", "")),
                    "gold_answer": prediction.get("gold_answer", prediction.get("golden_answer", "")),
                    "llm_accuracy": llm_acc,
                    "f1_score": f1,
                    "bleu1_score": bleu1,
                }
                if retrieval_metrics:
                    detail.update(retrieval_metrics)
                results_in_order[idx] = detail
                pbar.update(1)
            pbar.close()

        # Aggregate Metrics
        # Only include retrieval metrics if questions_map is available
        metric_keys = ['f1_score', 'bleu1_score', 'llm_accuracy']
        if self.questions_map:
            metric_keys.extend(['recall_at_5', 'recall_at_10', 'recall_at_20'])
        
        summary = analyze_aggregated_metrics(
            results_in_order, 
            metric_keys=metric_keys
        )

        final_output = {
            "summary": summary,
            "samples": results_in_order
        }

        # Save results
        res_dir = os.path.dirname(self.predictions_path)
        output_path = os.path.join(res_dir, "evaluation_results.json")
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(final_output, f, ensure_ascii=False, indent=4)
        
        logger.info(f"Evaluation complete. Results saved to {output_path}")
        logger.info(f"Overall F1: {summary['overall'].get('f1_score', 0):.4f}")
        logger.info(f"Overall LLM Acc: {summary['overall'].get('llm_accuracy', 0):.4f}")
        if 'recall_at_5' in summary['overall']:
            logger.info(f"Recall@5: {summary['overall'].get('recall_at_5', 0):.4f}")
            logger.info(f"Recall@10: {summary['overall'].get('recall_at_10', 0):.4f}")
            logger.info(f"Recall@20: {summary['overall'].get('recall_at_20', 0):.4f}")

        return summary['overall'].get('llm_accuracy', 0), summary['overall'].get('f1_score', 0)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions_path", type=str, required=True, help="Path to the predictions.json file")
    parser.add_argument("--llm_model", type=str, default=os.getenv('LLM_MODEL', 'gpt-3.5-turbo'), help="LLM model for evaluation")
    args = parser.parse_args()
    
    setup_logging("./evaluate.log")
    llm_model = LLM_Model(args.llm_model)
    evaluator = Evaluator(llm_model=llm_model, predictions_path=args.predictions_path)
    evaluator.evaluate()
