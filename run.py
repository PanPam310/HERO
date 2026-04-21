import argparse
import json
from src.config import HEROConfig
from src.hero import HERO
import os
import warnings
from src.evaluate import Evaluator
from src.utils import LLM_Model, APIEmbeddingModel, APIRerankModel
from src.utils import setup_logging
from src.prompt_manager import init_prompt_manager, get_prompt_manager
from datetime import datetime
from dotenv import load_dotenv
import re
import logging
import time
from dataclasses import asdict, fields

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
warnings.filterwarnings('ignore')
load_dotenv()

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def extract_user_names(chunks):
    """从chunks中提取所有user_XXX名字"""
    user_names = set()
    pattern = re.compile(r'^(user_\w+)\s+said', re.IGNORECASE)
    
    if isinstance(chunks, dict):
        for key, item in chunks.items():
            if isinstance(item, dict) and 'text' in item:
                text = item['text']
                match = pattern.match(text.strip())
                if match:
                    user_names.add(match.group(1))
    elif isinstance(chunks, list):
        for chunk in chunks:
            if isinstance(chunk, dict) and 'text' in chunk:
                text = chunk['text']
                match = pattern.match(text.strip())
                if match:
                    user_names.add(match.group(1))
    
    return list(user_names)

def serialize_config(config: HEROConfig):
    """
    将 HEROConfig 序列化为可保存的字典格式
    处理 LLM_Model 等不可直接序列化的对象
    """
    config_dict = {}
    
    for field in fields(config):
        field_name = field.name
        field_value = getattr(config, field_name)
        
        # 处理 LLM_Model 对象
        if isinstance(field_value, LLM_Model):
            if field_value.models:
                config_dict[field_name] = {
                    'type': 'LLM_Model',
                    'target_type': field_value.target_type,
                    'available_models': field_value.get_available_models(),
                    'current_model': field_value.get_current_model() if hasattr(field_value, 'get_current_model') else None
                }
            else:
                config_dict[field_name] = {
                    'type': 'LLM_Model',
                    'target_type': field_value.target_type,
                    'available_models': [],
                    'current_model': None,
                    'note': '未找到匹配的模型配置'
                }
        # 处理 APIEmbeddingModel 对象
        elif isinstance(field_value, APIEmbeddingModel):
            if hasattr(field_value, 'models') and field_value.models:
                current_model = field_value.models[field_value.current_model_index]['model'] if field_value.current_model_index < len(field_value.models) else None
                config_dict[field_name] = {
                    'type': 'APIEmbeddingModel',
                    'available_models': [m['model'] for m in field_value.models],
                    'current_model': current_model
                }
            else:
                config_dict[field_name] = {
                    'type': 'APIEmbeddingModel',
                    'note': '模型配置信息不可用'
                }
        # 处理 APIRerankModel 对象
        elif isinstance(field_value, APIRerankModel):
            config_dict[field_name] = {
                'type': 'APIRerankModel',
                'model_name': getattr(field_value, 'model_name', 'N/A'),
                'base_url': getattr(field_value, 'base_url', 'N/A'),
                'is_local': getattr(field_value, 'is_local', False)
            }
        # 处理其他对象类型
        elif field_value is None:
            config_dict[field_name] = None
        elif isinstance(field_value, (str, int, float, bool)):
            config_dict[field_name] = field_value
        elif isinstance(field_value, (list, dict)):
            config_dict[field_name] = field_value
        else:
            # 对于其他对象类型，尝试获取其字符串表示
            try:
                config_dict[field_name] = {
                    'type': type(field_value).__name__,
                    'repr': str(field_value)
                }
            except:
                config_dict[field_name] = f'<{type(field_value).__name__} object>'
    
    return config_dict

def save_config_to_log(config: HEROConfig, log_dir: str):
    """
    将配置保存到日志文件和 JSON 文件
    """
    logger = logging.getLogger(__name__)
    
    # 序列化配置
    config_dict = serialize_config(config)
    
    # 保存到 JSON 文件
    config_json_path = os.path.join(log_dir, "config.json")
    try:
        with open(config_json_path, "w", encoding="utf-8") as f:
            json.dump(config_dict, f, ensure_ascii=False, indent=2)
        logger.info(f"配置已保存到: {config_json_path}")
        print(f"✓ 配置已保存到: {config_json_path}")
    except Exception as e:
        logger.error(f"保存配置到 JSON 文件失败: {str(e)}")
        print(f"✗ 保存配置到 JSON 文件失败: {str(e)}")
    
    # 保存到日志文件
    logger.info("=" * 80)
    logger.info("HERO 配置信息")
    logger.info("=" * 80)
    
    for field_name, field_value in config_dict.items():
        if isinstance(field_value, dict) and 'type' in field_value:
            if field_value['type'] == 'LLM_Model':
                logger.info(f"{field_name}:")
                logger.info(f"  - 类型: {field_value.get('target_type', 'N/A')}")
                logger.info(f"  - 可用模型: {', '.join(field_value.get('available_models', []))}")
                if field_value.get('current_model'):
                    logger.info(f"  - 当前模型: {field_value.get('current_model')}")
                if field_value.get('note'):
                    logger.info(f"  - 备注: {field_value.get('note')}")
            elif field_value['type'] == 'APIEmbeddingModel':
                logger.info(f"{field_name}:")
                logger.info(f"  - 类型: API嵌入模型")
                if field_value.get('available_models'):
                    logger.info(f"  - 可用模型: {', '.join(field_value.get('available_models', []))}")
                if field_value.get('current_model'):
                    logger.info(f"  - 当前模型: {field_value.get('current_model')}")
                if field_value.get('note'):
                    logger.info(f"  - 备注: {field_value.get('note')}")
            elif field_value['type'] == 'APIRerankModel':
                logger.info(f"{field_name}:")
                logger.info(f"  - 类型: API重排序模型")
                logger.info(f"  - 模型名称: {field_value.get('model_name', 'N/A')}")
                logger.info(f"  - API地址: {field_value.get('base_url', 'N/A')}")
                logger.info(f"  - 本地模型: {field_value.get('is_local', False)}")
            else:
                logger.info(f"{field_name}: {field_value.get('repr', str(field_value))}")
        else:
            logger.info(f"{field_name}: {field_value}")
    
    logger.info("=" * 80)

def replace_first_person_pronouns(question, user_name):
    """将问题中的第一人称代词替换为user_name"""
    if not user_name:
        return question
    
    # 定义需要替换的第一人称代词及其替换规则
    replacements = [
        # 主格
        (r'\bI\b', user_name),
        (r'\bi\b', user_name),
        # 宾格
        (r'\bme\b', user_name),
        (r'\bMe\b', user_name),
        # 所有格
        (r'\bmy\b', f"{user_name}'s"),
        (r'\bMy\b', f"{user_name}'s"),
        (r'\bmine\b', f"{user_name}'s"),
        (r'\bMine\b', f"{user_name}'s"),
        # 反身代词
        (r'\bmyself\b', user_name),
        (r'\bMyself\b', user_name),
    ]
    
    result = question
    for pattern, replacement in replacements:
        result = re.sub(pattern, replacement, result)
    
    return result

def process_questions_for_longmemeval(questions, chunks):
    """为longmemeval数据集处理问题，替换第一人称代词"""
    user_names = extract_user_names(chunks)
    
    if not user_names:
        print("警告: 未在chunks中找到任何user名字")
        return questions
    
    # 使用第一个user名字（如果有多个user，可以根据实际需求调整）
    user_name = user_names[0]
    print(f"找到 {len(user_names)} 个用户名，使用: {user_name}")
    
    processed_questions = []
    for q in questions:
        processed_q = q.copy()
        original_question = q.get('question', '')
        processed_question = replace_first_person_pronouns(original_question, user_name)
        processed_q['question'] = processed_question
        
        if original_question != processed_question:
            print(f"问题替换: '{original_question}' -> '{processed_question}'")
        
        processed_questions.append(processed_q)
    
    return processed_questions

def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, default="novel", help="The dataset to use")
    parser.add_argument("--llm_model", type=str, default=os.getenv('LLM_MODEL', 'gpt-3.5-turbo'), help="The LLM model to use")
    parser.add_argument("--max_workers", type=int, default=16, help="The max number of workers to use")
    parser.add_argument("--max_iterations", type=int, default=3, help="The max number of iterations to use")
    parser.add_argument("--iteration_threshold", type=float, default=0.4, help="The threshold for iteration")
    parser.add_argument("--trace_ratio", type=float, default=2, help="The ratio for trace")
    parser.add_argument("--top_k_unit", type=int, default=10, help="The top k unit to use")
    parser.add_argument("--retrieval_top_k", type=int, default=10, help="The top k unit to use")
    parser.add_argument("--embedding_api_key", type=str, default=os.getenv("EMBEDDING_API_KEY"), help="API key for embedding service")
    parser.add_argument("--embedding_api_url", type=str, default=os.getenv("EMBEDDING_API_URL", "https://api.openai.com/v1"), help="Base URL for embedding service")
    parser.add_argument("--embedding_api_model", type=str, default=os.getenv("EMBEDDING_API_MODEL", "text-embedding-3-small"), help="Model name for embedding service")
    parser.add_argument("--rerank_api", type=str2bool, default=True, help="Use API for reranking")
    parser.add_argument("--rerank_api_key", type=str, default=os.getenv("RERANK_API_KEY"), help="API key for rerank service")
    parser.add_argument("--rerank_api_url", type=str, default=os.getenv("RERANK_API_URL"), help="Base URL for rerank service")
    parser.add_argument("--rerank_api_model", type=str, default=os.getenv("RERANK_API_MODEL"), help="Model name for rerank service")
    parser.add_argument("--eval_prompt_style", type=str, default="default", choices=["default", "lightmem"],
                        help="Evaluation prompt style: 'default' (CORRECT/WRONG JSON) or 'lightmem' (yes/no)")
    parser.add_argument(
        "--log_mode",
        type=str,
        default=os.getenv("LOG_MODE", "full"),
        choices=["full", "silent"],
        help="Logging mode: 'full' writes detailed file logs, 'silent' disables Python logging."
    )
    return parser.parse_args()


def load_dataset(dataset_name): 
    print(f"正在加载数据集: {dataset_name}")
    
    # 规范化路径分隔符，支持子目录
    dataset_path = dataset_name.replace('/', os.sep).replace('\\', os.sep)
    
    questions_path = os.path.join("dataset", dataset_path, "questions.json")
    print(f"读取问题文件: {questions_path}")
    with open(questions_path, "r", encoding="utf-8") as f:
        questions = json.load(f)
        print(questions[0])
    print(f"成功加载 {len(questions)} 个问题")
    
    chunks_path = os.path.join("dataset", dataset_path, "chunks.json")
    print(f"读取文档块文件: {chunks_path}")
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    print(f"成功加载 {len(chunks)} 个文档块")
    
    print("正在构建trace...")
    if isinstance(chunks, dict):
        traces = []
        # 按键排序以保证稳定性
        sorted_keys = sorted(chunks.keys(), key=lambda x: int(x) if x.isdigit() else x)
        for key in sorted_keys:
            item = chunks[key]
            if isinstance(item, dict):
                # 这里的 item 已经是字典格式，包含 text, title, timestamp 等
                traces.append(item)
            else:
                traces.append(f"{key}:{item}")
    else:
        # 原有的列表格式
        traces = [f'{idx}:{chunk}' for idx, chunk in enumerate(chunks)]
    print(f"trace构建完成，共 {len(traces)} 个trace")
    
    return questions, traces, chunks

def load_embedding_model(api_key=None, api_url=None, api_model=None):
    print("使用API嵌入模型...")
    # 如果没有通过命令行传递，则尝试从环境变量获取
    api_key = api_key or os.getenv("EMBEDDING_API_KEY")
    raw_api_url = api_url or os.getenv("EMBEDDING_API_URL", "https://api.openai.com/v1")
    api_url = raw_api_url
    if api_url.endswith("/embeddings"):
        api_url = api_url.replace("/embeddings", "")
        
    api_model = api_model or os.getenv("EMBEDDING_API_MODEL", "text-embedding-3-small")
    
    if not api_key:
        print("警告: EMBEDDING_API_KEY 未设置")
        
    api_id = os.getenv("EMBEDDING_APP_ID")
    app_key = os.getenv("EMBEDDING_APP_KEY")
    
    print(f"  - API地址: {api_url}")
    print(f"  - API模型: {api_model}")
    print(f"  - API密钥: {'已设置' if api_key else '未设置'}")
    print(f"  - App ID: {'已设置' if api_id else '未设置'}")
    
    model = APIEmbeddingModel(api_key=api_key, base_url=api_url, model_name=api_model, app_id=api_id, app_key=app_key)
    print("✓ API嵌入模型初始化完成")
    
    print("正在测试API嵌入模型...")
    try:
        test_emb = model.encode(["test session"], normalize_embeddings=True)
        print(f"✓ API嵌入模型测试成功，向量维度: {test_emb.shape}")
    except Exception as e:
        print(f"✗ API嵌入模型测试失败: {str(e)}")
        raise e
        
    return model

def load_rerank_model(use_rerank_api, api_key=None, api_url=None, api_model=None):
    if not use_rerank_api:
        return None
        
    print(f"正在加载 Rerank 模型...")
    api_key = api_key or os.getenv("RERANK_API_KEY")
    api_url = api_url or os.getenv("RERANK_API_URL")
    api_model = api_model or os.getenv("RERANK_API_MODEL")
    
    if not api_key or not api_url or not api_model:
        print("警告: Rerank API 配置不完整，将不使用 Rerank")
        return None
        
    print(f"  - API地址: {api_url}")
    print(f"  - API模型: {api_model}")
    
    app_id = os.getenv("RERANK_APP_ID")
    app_key = os.getenv("RERANK_APP_KEY")
    
    model = APIRerankModel(api_key=api_key, base_url=api_url, model_name=api_model, app_id=app_id, app_key=app_key)
    print("✓ Rerank 模型初始化完成")
    
    print("正在测试 Rerank 模型...")
    try:
        # 使用简单的测试数据验证连接和返回格式
        test_query = "What is HERO?"
        test_texts = ["HERO is an advanced RAG system.", "This is an unrelated text."]
        test_scores = model.compute_score(test_query, test_texts)
        if len(test_scores) == len(test_texts):
            print(f"✓ Rerank 模型测试成功，返回分数: {test_scores}")
        else:
            print(f"⚠️ Rerank 模型测试返回数量不匹配: 期望 {len(test_texts)}, 实际 {len(test_scores)}")
    except Exception as e:
        print(f"✗ Rerank 模型测试失败: {str(e)}")
        print("请检查 Rerank API 配置或网络连接")
        # 验证失败时，我们可以选择返回 None 以避免后续运行出错
        return None
        
    return model

def main():
    run_datetime = datetime.now()
    time_str = run_datetime.strftime("%Y-%m-%d_%H-%M-%S")
    args = parse_arguments()
    
    print("=== HERO 开始运行 ===")
    print(f"时间戳: {time_str}")
    print(f"配置参数:")
    print(f"  - dataset_name: {args.dataset_name}")
    print(f"  - llm_model: {args.llm_model}")
    print(f"  - max_workers: {args.max_workers}")
    print(f"  - max_iterations: {args.max_iterations}")
    print(f"  - iteration_threshold: {args.iteration_threshold}")
    print(f"  - trace_ratio: {args.trace_ratio}")
    print(f"  - top_k_unit: {args.top_k_unit}")
    print(f"  - embedding_api_url: {args.embedding_api_url}")
    print(f"  - embedding_api_model: {args.embedding_api_model}")
    print(f"  - eval_prompt_style: {args.eval_prompt_style}")
    print(f"  - log_mode: {args.log_mode}")
    print("=" * 50)
    
    print("步骤0: 初始化提示词管理器...")
    prompt_manager = init_prompt_manager(args.dataset_name, eval_prompt_style=args.eval_prompt_style)
    print(f"✓ 提示词管理器初始化完成，数据集类型: {prompt_manager.get_dataset_type()}, 评估风格: {prompt_manager.get_eval_prompt_style()}")
    
    print("步骤1: 加载嵌入模型...")
    embedding_model = load_embedding_model(
        api_key=args.embedding_api_key,
        api_url=args.embedding_api_url,
        api_model=args.embedding_api_model
    )
    print("✓ 嵌入模型加载完成")
    
    print("步骤2: 加载数据集...")
    questions, traces, chunks = load_dataset(args.dataset_name)
    print(f"✓ 数据集加载完成:")
    print(f"  - 问题数量: {len(questions)}")
    print(f"  - trace数量: {len(traces)}")
    if traces:
        example = traces[0]
        example_text = example.get('text', example.get('content', str(example))) if isinstance(example, dict) else str(example)
        print(f"  - 文档示例: {example_text[:100]}...")
    else:
        print("  - 无trace")
    
    print("步骤3: 设置日志系统...")
    # 规范化数据集路径
    dataset_path = args.dataset_name.replace('/', os.sep).replace('\\', os.sep)
    log_path = os.path.join("results", dataset_path, time_str, "log.txt")
    if args.log_mode == "silent":
        logging.disable(logging.CRITICAL)
        print("✓ 日志系统设置完成: silent 模式（不写入 Python 日志文件）")
    else:
        setup_logging(log_path)
        print(f"✓ 日志系统设置完成: {log_path}")
    
    print("步骤4: 初始化LLM模型...")
    llm_model = LLM_Model(args.llm_model, target_type='basic')
    fast_llm_model = LLM_Model(args.llm_model, target_type='fast')
    smart_llm_model = LLM_Model(args.llm_model, target_type='smart')
    
    # 如果没找到 basic 类型的模型，可能用户配置没带 type，这时尝试默认加载
    if not llm_model.models:
        llm_model = LLM_Model(args.llm_model)
    
    # 如果没找到 fast 类型的模型，回退到 basic 模型
    if not fast_llm_model.models:
        print("💡 未发现 fast 类型模型配置，实体抽取将使用 basic 模型")
        fast_llm_model = llm_model
    else:
        print(f"✓ 快速 LLM 模型初始化完成: {fast_llm_model.get_available_models()}")
        try:
            test_messages = [{"role": "user", "content": "请回复'连接成功'"}]
            test_response = fast_llm_model.infer(test_messages)
            print(f"✓ 快速 LLM 测试成功，响应: {test_response}")
        except Exception as e:
            print(f"✗ 快速 LLM 测试失败: {str(e)}")
            print("请检查API密钥、网络连接或模型配置")
            return
    
    # 如果没找到 smart 类型的模型，回退到 basic 模型
    if not smart_llm_model.models:
        print("💡 未发现 smart 类型模型配置，将使用 basic 模型")
        smart_llm_model = llm_model
    else:
        print(f"✓ 智能 LLM 模型初始化完成: {smart_llm_model.get_available_models()}")
        try:
            test_messages = [{"role": "user", "content": "请回复'连接成功'"}]
            test_response = smart_llm_model.infer(test_messages)
            print(f"✓ 智能 LLM 测试成功，响应: {test_response}")
        except Exception as e:
            print(f"✗ 智能 LLM 测试失败: {str(e)}")
            print("请检查API密钥、网络连接或模型配置")
            return
       
    print(f"✓ 主 LLM 模型初始化完成: {llm_model.get_available_models()}")
    
    print("步骤4.5: 测试LLM连接...")
    try:
        test_messages = [{"role": "user", "content": "请回复'连接成功'"}]
        test_response = llm_model.infer(test_messages)
        print(f"✓ 主 LLM 测试成功，响应: {test_response}")
    except Exception as e:
        print(f"✗ 主 LLM 测试失败: {str(e)}")
        print("请检查API密钥、网络连接或模型配置")
        return
    
    print("步骤5: 配置HERO...")
    # 提前创建结果目录，用于保存配置
    dataset_path = args.dataset_name.replace('/', os.sep).replace('\\', os.sep)
    result_dir = os.path.join("results", dataset_path, time_str)
    os.makedirs(result_dir, exist_ok=True)
    
    config = HEROConfig(
        dataset_name=args.dataset_name,
        embedding_model=embedding_model,
        max_workers=args.max_workers,
        llm_model=llm_model,
        fast_llm_model=fast_llm_model,
        smart_llm_model=smart_llm_model,
        max_iterations=args.max_iterations,
        iteration_threshold=args.iteration_threshold,
        trace_ratio=args.trace_ratio,
        top_k_unit=args.top_k_unit,
        retrieval_top_k=args.retrieval_top_k,
        rerank_model=load_rerank_model(
            args.rerank_api,
            api_key=args.rerank_api_key,
            api_url=args.rerank_api_url,
            api_model=args.rerank_api_model
        ),
    )
    
    # 保存配置到日志和 JSON 文件
    print("步骤5.5: 保存配置信息...")
    save_config_to_log(config, result_dir)
    
    rag_model = HERO(global_config=config)
    print("✓ HERO配置完成")
    
    print("步骤6: 构建文档索引...")
    print("开始对文档进行索引构建...")
    rag_model.index(traces)
    print(f"✓ 索引构建完成，共索引 {len(traces)} 个trace")
    
    predictions_path = os.path.join(result_dir, "predictions.json")
    import_dir = os.path.join("workspace", dataset_path)
    
    # 检查是否已经完成QA过程
    has_completed_qa, existing_predictions_path = rag_model.check_completed_qa(
        questions, import_dir=import_dir, result_dir=result_dir
    )
    
    if has_completed_qa:
        if existing_predictions_path and os.path.exists(existing_predictions_path):
            print("步骤7: 检测到已存在qa_messages.json和predictions.json，跳过问答任务...")
            print(f"正在加载已有结果: {existing_predictions_path}")
            with open(existing_predictions_path, "r", encoding="utf-8") as f:
                questions = json.load(f)
            print(f"✓ 成功加载已有结果，共 {len(questions)} 个答案")
        elif os.path.exists(predictions_path):
            print("步骤7: 检测到已存在predictions.json，跳过问答任务...")
            print(f"正在加载已有结果: {predictions_path}")
            with open(predictions_path, "r", encoding="utf-8") as f:
                questions = json.load(f)
            print(f"✓ 成功加载已有结果，共 {len(questions)} 个答案")
        else:
            print("步骤7: 检测到已存在qa_messages.json，但predictions.json不存在")
            print("将从qa_messages.json加载消息并执行LLM推理生成predictions.json...")
            
            # 从qa_messages.json加载问题信息
            qa_messages_path = os.path.join(import_dir, "qa_messages.json")
            if os.path.exists(qa_messages_path):
                try:
                    with open(qa_messages_path, "r", encoding="utf-8") as f:
                        qa_data = json.load(f)
                    questions = qa_data.get("questions", questions)
                    print(f"✓ 从qa_messages.json加载了 {len(questions)} 个问题")
                except Exception as e:
                    print(f"⚠️  无法从qa_messages.json加载问题: {e}")
                    print("⚠️  将使用原始问题列表")
            
            # 从缓存的qa_messages.json执行QA过程（只执行LLM推理部分）
            print("开始从缓存执行LLM推理...")
            questions = rag_model.qa_from_cached_messages(
                questions, import_dir=import_dir, result_dir=result_dir
            )
            num_qa = len(questions)
            print(f"✓ 从缓存执行问答任务完成，问题数: {num_qa}")
            
            print("步骤8: 保存结果...")
            with open(predictions_path, "w", encoding="utf-8") as f:
                json.dump(questions, f, ensure_ascii=False, indent=4)
            print(f"✓ 结果保存完成: {predictions_path}")
    elif os.path.exists(predictions_path):
        print("步骤7: 检测到已存在predictions.json，跳过问答任务...")
        print(f"正在加载已有结果: {predictions_path}")
        with open(predictions_path, "r", encoding="utf-8") as f:
            questions = json.load(f)
        print(f"✓ 成功加载已有结果，共 {len(questions)} 个答案")
    else:
        print("步骤7: 执行问答任务...")
        
        # 如果是longmemeval数据集，处理问题中的第一人称代词
        if 'longmemeval' or 'personamem' in args.dataset_name.lower():
            print("检测到longmemeval数据集，开始替换问题中的第一人称代词...")
            questions = process_questions_for_longmemeval(questions, chunks)
            print("✓ 问题处理完成")
        
        num_qa = len(questions)
        print(f"开始处理 {num_qa} 个问题...")
        print(f"import_dir: {import_dir}")
        questions = rag_model.qa(questions, result_dir=result_dir, import_dir=import_dir)
        print(f"✓ 问答任务完成，问题数: {num_qa}")
        
        print("步骤8: 保存结果...")
        with open(predictions_path, "w", encoding="utf-8") as f:
            json.dump(questions, f, ensure_ascii=False, indent=4)
        print(f"✓ 结果保存完成: {predictions_path}")
    
    # print("步骤9: 评估结果...")
    # evaluator = Evaluator(llm_model=smart_llm_model, predictions_path=predictions_path)
    # print("开始评估问答结果...")
    # evaluator.evaluate(max_workers=args.max_workers)
    # print("✓ 评估完成")
    
    print("=" * 50)
    print(f"=== HERO 运行完成 ===")
    print(f"所有结果已保存到: {result_dir}")
    print("=" * 50)
if __name__ == "__main__":
    main()