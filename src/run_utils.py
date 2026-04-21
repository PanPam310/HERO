"""
运行辅助工具模块
将 run.py 中的重复逻辑提取到这里，使代码更加模块化和易于维护
"""
import json
import os
from typing import Tuple, List, Dict, Any
from src.utils import LLM_Model, APIEmbeddingModel, APIRerankModel
import warnings

warnings.filterwarnings('ignore')


class ModelLoader:
    """模型加载器"""
    
    @staticmethod
    def load_embedding_model(api_key: str = None, api_url: str = None, 
                            api_model: str = None):
        """
        加载嵌入模型（仅支持API）
        
        Args:
            api_key: API 密钥
            api_url: API 地址
            api_model: API 模型名称
            
        Returns:
            嵌入模型实例
        """
        print("使用API嵌入模型...")
        # 如果没有通过参数传递，则尝试从环境变量获取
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
        
        model = APIEmbeddingModel(
            api_key=api_key, 
            base_url=api_url, 
            model_name=api_model, 
            app_id=api_id, 
            app_key=app_key
        )
        print("✓ API嵌入模型初始化完成")
        
        # 测试模型
        print("正在测试API嵌入模型...")
        try:
            test_emb = model.encode(["test session"], normalize_embeddings=True)
            print(f"✓ API嵌入模型测试成功，向量维度: {test_emb.shape}")
        except Exception as e:
            print(f"✗ API嵌入模型测试失败: {str(e)}")
            raise e
            
        return model
    
    @staticmethod
    def load_rerank_model(use_rerank_api: bool, api_key: str = None, 
                         api_url: str = None, api_model: str = None):
        """
        加载 Rerank 模型
        
        Args:
            use_rerank_api: 是否使用 API
            api_key: API 密钥
            api_url: API 地址
            api_model: API 模型名称
            
        Returns:
            Rerank 模型实例或 None
        """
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
        
        model = APIRerankModel(
            api_key=api_key, 
            base_url=api_url, 
            model_name=api_model, 
            app_id=app_id, 
            app_key=app_key
        )
        print("✓ Rerank 模型初始化完成")
        
        # 测试模型
        print("正在测试 Rerank 模型...")
        try:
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
            return None
            
        return model
    
    @staticmethod
    def load_llm_models(llm_model_name: str) -> Tuple[LLM_Model, LLM_Model]:
        """
        加载 LLM 模型（主模型和快速模型）
        
        Args:
            llm_model_name: LLM 模型名称
            
        Returns:
            (主 LLM 模型, 快速 LLM 模型)
        """
        print("正在初始化 LLM 模型...")
        llm_model = LLM_Model(llm_model_name, target_type='basic')
        fast_llm_model = LLM_Model(llm_model_name, target_type='fast')
        
        # 如果没找到 basic 类型的模型，尝试默认加载
        if not llm_model.models:
            llm_model = LLM_Model(llm_model_name)
        
        # 如果没找到 fast 类型的模型，回退到 basic 模型
        if not fast_llm_model.models:
            print("💡 未发现 fast 类型模型配置，实体抽取将使用 basic 模型")
            fast_llm_model = llm_model
        else:
            print(f"✓ 快速 LLM 模型初始化完成: {fast_llm_model.get_available_models()}")
            # 测试快速模型
            try:
                test_messages = [{"role": "user", "content": "请回复'连接成功'"}]
                test_response = fast_llm_model.infer(test_messages)
                print(f"✓ 快速 LLM 测试成功，响应: {test_response}")
            except Exception as e:
                print(f"✗ 快速 LLM 测试失败: {str(e)}")
                print("请检查API密钥、网络连接或模型配置")
                raise e
        
        print(f"✓ 主 LLM 模型初始化完成: {llm_model.get_available_models()}")
        
        # 测试主模型
        print("正在测试主 LLM 连接...")
        try:
            test_messages = [{"role": "user", "content": "请回复'连接成功'"}]
            test_response = llm_model.infer(test_messages)
            print(f"✓ 主 LLM 测试成功，响应: {test_response}")
        except Exception as e:
            print(f"✗ 主 LLM 测试失败: {str(e)}")
            print("请检查API密钥、网络连接或模型配置")
            raise e
        
        return llm_model, fast_llm_model


class DatasetLoader:
    """数据集加载器"""
    
    @staticmethod
    def load_dataset(dataset_name: str) -> Tuple[List[Dict], List[Any]]:
        """
        加载数据集（支持子目录）
        
        Args:
            dataset_name: 数据集名称（可以包含子目录，如 "locomo/locomo_conv-26"）
            
        Returns:
            (问题列表, trace列表)
        """
        print(f"正在加载数据集: {dataset_name}")
        
        # 规范化路径分隔符
        dataset_path = dataset_name.replace('/', os.sep).replace('\\', os.sep)
        
        questions_path = os.path.join("dataset", dataset_path, "questions.json")
        print(f"读取问题文件: {questions_path}")
        with open(questions_path, "r", encoding="utf-8") as f:
            questions = json.load(f)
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
        
        return questions, traces
    
    @staticmethod
    def validate_dataset(dataset_name: str) -> bool:
        """
        验证数据集是否存在且有效（支持子目录）
        
        Args:
            dataset_name: 数据集名称（可以包含子目录）
            
        Returns:
            数据集是否有效
        """
        # 规范化路径分隔符
        dataset_path = dataset_name.replace('/', os.sep).replace('\\', os.sep)
        
        questions_path = os.path.join("dataset", dataset_path, "questions.json")
        chunks_path = os.path.join("dataset", dataset_path, "chunks.json")
        
        if not os.path.exists(questions_path):
            print(f"错误: 问题文件不存在: {questions_path}")
            return False
        
        if not os.path.exists(chunks_path):
            print(f"错误: 文档块文件不存在: {chunks_path}")
            return False
        
        return True


class ResultManager:
    """结果管理器"""
    
    @staticmethod
    def setup_result_directory(dataset_name: str, timestamp: str) -> str:
        """
        设置结果目录（支持子目录）
        
        Args:
            dataset_name: 数据集名称（可以包含子目录）
            timestamp: 时间戳
            
        Returns:
            结果目录路径
        """
        # 规范化路径分隔符
        dataset_path = dataset_name.replace('/', os.sep).replace('\\', os.sep)
        result_dir = os.path.join("results", dataset_path, timestamp)
        os.makedirs(result_dir, exist_ok=True)
        return result_dir
    
    @staticmethod
    def get_predictions_path(dataset_name: str, timestamp: str) -> str:
        """
        获取预测结果文件路径（支持子目录）
        
        Args:
            dataset_name: 数据集名称（可以包含子目录）
            timestamp: 时间戳
            
        Returns:
            预测结果文件路径
        """
        # 规范化路径分隔符
        dataset_path = dataset_name.replace('/', os.sep).replace('\\', os.sep)
        return os.path.join("results", dataset_path, timestamp, "predictions.json")
    
    @staticmethod
    def save_predictions(predictions: List[Dict], predictions_path: str):
        """
        保存预测结果
        
        Args:
            predictions: 预测结果列表
            predictions_path: 保存路径
        """
        print(f"正在保存结果到: {predictions_path}")
        with open(predictions_path, "w", encoding="utf-8") as f:
            json.dump(predictions, f, ensure_ascii=False, indent=4)
        print(f"✓ 结果保存完成: {predictions_path}")
    
    @staticmethod
    def load_predictions(predictions_path: str) -> List[Dict]:
        """
        加载预测结果
        
        Args:
            predictions_path: 预测结果文件路径
            
        Returns:
            预测结果列表
        """
        print(f"正在加载已有结果: {predictions_path}")
        with open(predictions_path, "r", encoding="utf-8") as f:
            predictions = json.load(f)
        print(f"✓ 成功加载已有结果，共 {len(predictions)} 个答案")
        return predictions
    
    @staticmethod
    def check_existing_results(predictions_path: str) -> bool:
        """
        检查是否已有结果
        
        Args:
            predictions_path: 预测结果文件路径
            
        Returns:
            是否存在结果
        """
        return os.path.exists(predictions_path)


def print_separator(char="=", length=80):
    """打印分隔线"""
    print(char * length)


def print_step(step_num: int, description: str):
    """打印步骤信息"""
    print(f"\n步骤{step_num}: {description}")


def print_config(config_dict: dict, title: str = "配置参数"):
    """打印配置信息"""
    print(f"\n{title}:")
    for key, value in config_dict.items():
        print(f"  - {key}: {value}")
