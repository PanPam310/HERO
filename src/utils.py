import hashlib
import json
import base64
import math
import uuid
import time
import re
import string
import logging
import numpy as np
import os
import httpx
from openai import OpenAI, DefaultHttpxClient
from dotenv import load_dotenv
from collections import defaultdict
import multiprocessing as mp
from typing import List

def getUUID():
    return "".join(str(uuid.uuid4()).split("-"))

def authentication_header(URL, APPID, APPKey):
    appid = APPID
    appKey = APPKey
    u_id = getUUID()

    try:
        appName = URL.split('/')[3]
    except IndexError:
        appName = "default"
        
    for i in range(24 - len(appName)):
        appName += "0"
    capabilityname = appName
    csid = appid + capabilityname + u_id
    tmp_xServerParam = {
        "appid": appid,
        "csid": csid
    }
    xCurTime = str(math.floor(time.time()))
    xServerParam = str(base64.b64encode(json.dumps(tmp_xServerParam).encode('utf-8')), encoding="utf8")

    xCheckSum = hashlib.md5(bytes(appKey + xCurTime + xServerParam, encoding="utf8")).hexdigest()
    header = {
        "appKey": appKey,
        "X-Server-Param": xServerParam,
        "X-CurTime": xCurTime,
        "X-CheckSum": xCheckSum,
    }

    return header

def compute_mdhash_id(content: str, prefix: str = "") -> str:
    return prefix + hashlib.md5(content.encode()).hexdigest()


def _llm_unrecognized_extra_param_error(exc: Exception) -> bool:
    """OpenAI 兼容网关若不支持 vLLM 的 extra_body/enable_thinking，会返回 400 且提示未知参数。"""
    text = str(exc).lower()
    if "unrecognized request argument" in text:
        return True
    if "unrecognized request arguments" in text:
        return True
    if "invalid_request_error" in text and "extra_body" in text:
        return True
    if "invalid_request_error" in text and "enable_thinking" in text:
        return True
    return False


def _vllm_chat_thinking_extra_body() -> dict:
    """部分本地部署（vLLM 等）需要在请求体里关闭 thinking；标准 OpenAI 兼容 API 会拒绝这些字段。"""
    return {
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        "enable_thinking": False,
    }


class LLM_Model:
    def __init__(self, preferred_model=None, target_type=None):
        """
        初始化 LLM 模型连接池。
        :param preferred_model: 优先选择的模型名称
        :param target_type: 目标模型类型（如 'basic', 'fast', 'thinking' 等），对应环境变量中的 LLM_MODEL_TYPE
        """
        load_dotenv()
        self.target_type = target_type
        self.models = self._load_model_configs()
        self.current_model_index = 0
        
        # 如果指定了首选模型，尝试将其设为当前模型
        if preferred_model and self.models:
            for i, config in enumerate(self.models):
                if config['model'] == preferred_model:
                    self.current_model_index = i
                    break
        
        # 标准网关：设 LLM_OMIT_VLLM_THINKING_BODY=1 则从不带 vLLM 扩展字段，避免首请求 400
        omit = os.getenv("LLM_OMIT_VLLM_THINKING_BODY", "").lower() in ("1", "true", "yes")
        self._omit_extra_body = omit
        self._force_vllm_extra_body = os.getenv("LLM_FORCE_VLLM_THINKING_BODY", "").lower() in (
            "1",
            "true",
            "yes",
        )

        # Token usage tracking
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_calls = 0

        # 只有在找到匹配模型时才初始化客户端
        if self.models:
            self._init_current_client()
        else:
            self.openai_client = None
            self.llm_config = {}
    
    def _load_model_configs(self):
        """
        从环境变量加载所有模型配置。
        支持无限扩展模型类型，只需在 .env 中设置 LLM_MODEL_TYPE_N 为任意字符串即可。
        """
        models = []
        index = 1
        
        while True:
            # 尝试获取当前索引的配置
            if index > 1:
                api_key = os.getenv(f"OPENAI_API_KEY_{index}")
                base_url = os.getenv(f"OPENAI_BASE_URL_{index}")
                model_name = os.getenv(f"LLM_MODEL_{index}")
                app_id = os.getenv(f"LLM_APP_ID_{index}")
                app_key = os.getenv(f"LLM_APP_KEY_{index}")
                model_type = os.getenv(f"LLM_MODEL_TYPE_{index}", "basic")
            else:
                api_key = os.getenv(f"OPENAI_API_KEY")
                base_url = os.getenv(f"OPENAI_BASE_URL") 
                model_name = os.getenv(f"LLM_MODEL")
                app_id = os.getenv(f"LLM_APP_ID")
                app_key = os.getenv(f"LLM_APP_KEY")
                model_type = os.getenv(f"LLM_MODEL_TYPE", "basic")
            
            # 如果找不到配置，停止加载
            if not api_key or not base_url or not model_name:
                if index == 1:  # 至少需要第一个模型的配置
                    raise ValueError("Missing required environment variables for primary model")
                break

            # 如果指定了 target_type，则只加载匹配的模型
            if self.target_type and model_type != self.target_type:
                index += 1
                continue
            
            models.append({
                'api_key': api_key,
                'base_url': base_url,
                'model': model_name,
                'app_id': app_id,
                'app_key': app_key,
                'model_type': model_type,
                'http_client': httpx.Client(timeout=60.0, trust_env=False)
            })
            
            index += 1
        
        if not models:
            # 如果没找到匹配 target_type 的模型，且不是 index 1，可能说明没配置对应的类型
            # 这种情况下，如果 index > 1 说明已经试过其他模型了
            pass
            
        return models

    def _default_llm_generation_kwargs(self, model_name: str) -> dict:
        cfg = {
            "model": model_name,
            "max_tokens": 2000,
            "temperature": 0,
        }
        if self._force_vllm_extra_body:
            cfg["extra_body"] = _vllm_chat_thinking_extra_body()
        elif not getattr(self, "_omit_extra_body", False):
            cfg["extra_body"] = _vllm_chat_thinking_extra_body()
        return cfg

    def _init_current_client(self):
        """初始化当前模型的客户端"""
        current_config = self.models[self.current_model_index]
        model_name = current_config['model']
        
        # 处理本地模型前缀
        is_local = False
        if model_name.startswith("Local/"):
            model_name = model_name[6:]  # 去掉 "Local/"
            is_local = True
            
        if is_local and current_config.get('app_id') and current_config.get('app_key'):
            # 使用本地鉴权方式
            headers = authentication_header(current_config['base_url'], current_config['app_id'], current_config['app_key'])
            self.openai_client = OpenAI(
                api_key=current_config['api_key'],
                base_url=current_config['base_url'],
                http_client=DefaultHttpxClient(headers=headers)
            )
        else:
            self.openai_client = OpenAI(
                api_key=current_config['api_key'],
                base_url=current_config['base_url'],
                http_client=current_config['http_client']
            )

        self.llm_config = self._default_llm_generation_kwargs(model_name)
    
    def _try_next_model(self):
        """尝试切换到下一个可用模型"""
        original_index = self.current_model_index
        
        # 尝试所有其他模型
        for _ in range(len(self.models) - 1):
            self.current_model_index = (self.current_model_index + 1) % len(self.models)
            
            if self.current_model_index == original_index:
                break  # 已经绕了一圈，回到原点
                
            try:
                self._init_current_client()
                return True
            except Exception:
                continue
        
        # 所有模型都尝试失败，恢复原始设置
        self.current_model_index = original_index
        self._init_current_client()
        return False
    
    def _track_usage(self, response):
        """Accumulate token usage from API response."""
        usage = getattr(response, "usage", None)
        if usage:
            self.total_prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
            self.total_completion_tokens += getattr(usage, "completion_tokens", 0) or 0
        self.total_calls += 1

    def get_token_usage(self):
        """Return accumulated token usage stats."""
        return {
            "llm_calls": self.total_calls,
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
        }

    def reset_token_usage(self):
        """Reset token counters."""
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_calls = 0

    def snapshot_token_usage(self):
        """Return a snapshot (copy) of current counters for computing deltas."""
        return {
            "llm_calls": self.total_calls,
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
        }

    @staticmethod
    def token_usage_delta(before: dict, after: dict) -> dict:
        """Compute the difference between two snapshots."""
        return {
            "llm_calls": after["llm_calls"] - before["llm_calls"],
            "prompt_tokens": after["prompt_tokens"] - before["prompt_tokens"],
            "completion_tokens": after["completion_tokens"] - before["completion_tokens"],
            "total_tokens": after["total_tokens"] - before["total_tokens"],
        }

    def infer(self, messages):
        """推理方法，支持自动模型切换"""
        last_exception = None

        # 最多尝试所有模型
        for attempt in range(len(self.models)):
            try:
                response = self.openai_client.chat.completions.create(
                    **self.llm_config, messages=messages
                )
                self._track_usage(response)
                return response.choices[0].message.content
            except Exception as e:
                # 严格 OpenAI 兼容网关不接受 extra_body / enable_thinking；去掉后重试一次，并记住以免切换模型后再发
                if (
                    not self._force_vllm_extra_body
                    and "extra_body" in self.llm_config
                    and _llm_unrecognized_extra_param_error(e)
                ):
                    self._omit_extra_body = True
                    self.llm_config = self._default_llm_generation_kwargs(self.llm_config["model"])
                    logging.info(
                        "LLM gateway rejected vLLM-only fields (extra_body/enable_thinking); "
                        "retrying without them. For strict APIs only, set LLM_OMIT_VLLM_THINKING_BODY=1."
                    )
                    try:
                        response = self.openai_client.chat.completions.create(
                            **self.llm_config, messages=messages
                        )
                        self._track_usage(response)
                        return response.choices[0].message.content
                    except Exception as e2:
                        last_exception = e2
                else:
                    last_exception = e

                current_model = self.models[self.current_model_index]['model']
                logging.warning(f"Model {current_model} failed: {str(last_exception)}")

                if not self._try_next_model():
                    logging.error("All models failed")
                    break
                else:
                    new_model = self.models[self.current_model_index]['model']
                    logging.info(f"Switched to model: {new_model}")

        # 所有模型都失败了
        raise last_exception or Exception("All models failed to respond")
    
    def get_current_model(self):
        """获取当前使用的模型名称"""
        return self.models[self.current_model_index]['model']
    
    def get_available_models(self):
        """获取所有可用模型列表"""
        return [config['model'] for config in self.models]

class APIEmbeddingModel:
    def __init__(self, preferred_model=None, **kwargs):
        load_dotenv()
        self.models = self._load_model_configs()
        self.current_model_index = 0
        
        # Determine the target model from positional argument or keyword argument
        target_model = preferred_model or kwargs.get('model_name')
        
        # 如果指定了首选模型，尝试将其设为当前模型
        if target_model:
            for i, config in enumerate(self.models):
                if config['model'] == target_model:
                    self.current_model_index = i
                    break
        
        self._init_current_client()

    def _load_model_configs(self):
        """从环境变量加载所有嵌入模型配置"""
        models = []
        index = 1
        
        while True:
            # 尝试获取当前索引的配置
            if index > 1:
                api_key = os.getenv(f"EMBEDDING_API_KEY_{index}")
                # 兼容 .env 中的可能的拼写错误 (UR_2L) 或标准命名 (URL_2)
                base_url = os.getenv(f"EMBEDDING_API_URL_{index}") or os.getenv(f"EMBEDDING_API_UR_{index}L")
                model_name = os.getenv(f"EMBEDDING_API_MODEL_{index}")
                app_id = os.getenv(f"EMBEDDING_APP_ID_{index}")
                app_key = os.getenv(f"EMBEDDING_APP_KEY_{index}")
            else:
                api_key = os.getenv(f"EMBEDDING_API_KEY")
                base_url = os.getenv(f"EMBEDDING_API_URL")
                model_name = os.getenv(f"EMBEDDING_API_MODEL")
                app_id = os.getenv(f"EMBEDDING_APP_ID")
                app_key = os.getenv(f"EMBEDDING_APP_KEY")
            
            # 如果找不到配置，停止加载
            if not api_key or not base_url or not model_name:
                if index == 1:
                    break
                break
            
            models.append({
                'api_key': api_key,
                'base_url': base_url,
                'model': model_name,
                'app_id': app_id,
                'app_key': app_key,
                'http_client': httpx.Client(timeout=60.0, trust_env=False)
            })
            
            index += 1
            
        if not models:
            logging.warning("No embedding model configurations found in environment variables")
            
        return models

    def _init_current_client(self):
        """初始化当前模型的客户端"""
        if not self.models:
            raise ValueError("No valid embedding model configurations available")
            
        current_config = self.models[self.current_model_index]
        model_name = current_config['model']
        
        # 处理本地模型前缀
        self.is_local = False
        if model_name.startswith("Local/"):
            model_name = model_name[6:]  # 去掉 "Local/"
            self.is_local = True
            
        self.headers = {"Content-Type": "application/json"}
        if self.is_local and current_config.get('app_id') and current_config.get('app_key'):
            # 使用本地鉴权方式
            self.headers.update(authentication_header(current_config['base_url'], current_config['app_id'], current_config['app_key']))
            self.client = OpenAI(
                api_key=current_config['api_key'],
                base_url=current_config['base_url'],
                http_client=DefaultHttpxClient(headers=self.headers)
            )
        else:
            if current_config['api_key'] and current_config['api_key'] != "EMPTY":
                self.headers["Authorization"] = f"Bearer {current_config['api_key']}"
            self.client = OpenAI(
                api_key=current_config['api_key'],
                base_url=current_config['base_url'],
                http_client=current_config['http_client']
            )
        self.raw_http_client = current_config['http_client']
        self.model_name = model_name

    def _try_next_model(self):
        """尝试切换到下一个可用模型"""
        original_index = self.current_model_index
        
        # 尝试所有其他模型
        for _ in range(len(self.models) - 1):
            self.current_model_index = (self.current_model_index + 1) % len(self.models)
            
            if self.current_model_index == original_index:
                break
                
            try:
                self._init_current_client()
                return True
            except Exception:
                continue
        
        # 所有模型都尝试失败，恢复原始设置
        self.current_model_index = original_index
        self._init_current_client()
        return False

    def encode(self, units, batch_size=10, show_progress_bar=False, normalize_embeddings=True, **kwargs):
        """
        与 SentenceTransformer.encode 接口兼容的 API 调用方法，支持自动模型切换
        """
        is_single_string = False
        if isinstance(units, str):
            units = [units]
            is_single_string = True

        all_embeddings = []
        batch_size = min(batch_size, 10)
        
        iterator = range(0, len(units), batch_size)
        if show_progress_bar:
            from tqdm import tqdm
            iterator = tqdm(iterator, desc="API Embeddings")

        for i in iterator:
            batch = [s for s in units[i : i + batch_size] if s and str(s).strip()]
            if not batch:
                continue
            
            last_exception = None
            success = False
            
            # 最多尝试所有模型配置
            for attempt in range(len(self.models)):
                try:
                    # 对于本地模型，尝试兼容 docx 中的自定义格式
                    if self.is_local:
                        payload = {
                            "model": self.model_name,
                            "input": batch
                        }
                        # 使用 httpx 直接调用以处理可能的非 OpenAI 响应格式
                        current_url = self.models[self.current_model_index]['base_url']
                        resp = self.raw_http_client.post(
                            f"{current_url.rstrip('/')}/embeddings", 
                            json=payload,
                            headers=self.headers
                        )
                        resp.raise_for_status()
                        result = resp.json()
                        
                        # 兼容 docx 中的 {"code": 200, "data": [[...]]} 格式
                        if isinstance(result, dict) and "data" in result and isinstance(result["data"], list):
                            if len(result["data"]) > 0 and isinstance(result["data"][0], list):
                                batch_embeddings = result["data"]
                            elif "choices" in result: # 可能是 OpenAI 格式但通过 httpx 调用
                                batch_embeddings = [item.get("embedding", []) for item in result.get("data", [])]
                            else:
                                # 尝试 OpenAI 标准解析
                                batch_embeddings = [item["embedding"] for item in result["data"] if isinstance(item, dict) and "embedding" in item]
                        else:
                            raise ValueError(f"Unexpected local API response format: {result}")
                    else:
                        # 非本地模型使用标准 OpenAI 客户端
                        response = self.client.embeddings.create(
                            model=self.model_name,
                            input=batch,
                            encoding_format="float"
                        )
                        
                        if not response or response.data is None:
                            raise ValueError(f"API returned null data for model {self.model_name}")
                            
                        batch_embeddings = [item.embedding for item in response.data]
                    
                    all_embeddings.extend(batch_embeddings)
                    success = True
                    break
                except Exception as e:
                    last_exception = e
                    logging.warning(f"Embedding model {self.model_name} failed: {str(e)}")
                    
                    if not self._try_next_model():
                        logging.error("All embedding models failed")
                        break
                    else:
                        logging.info(f"Switched to embedding model: {self.model_name}")
            
            if not success:
                raise last_exception or Exception("All embedding models failed to respond")

        if not all_embeddings:
            return np.array([])

        embeddings_array = np.array(all_embeddings)

        if normalize_embeddings:
            norms = np.linalg.norm(embeddings_array, axis=1, keepdims=True)
            # 避免除以零
            norms[norms == 0] = 1.0
            embeddings_array = embeddings_array / norms

        if is_single_string:
            return embeddings_array[0]
            
        return embeddings_array

    def get_current_model(self):
        """获取当前使用的模型名称"""
        return self.models[self.current_model_index]['model']
    
    def get_available_models(self):
        """获取所有可用模型列表"""
        return [config['model'] for config in self.models]


class APIRerankModel:
    def __init__(self, api_key: str, base_url: str, model_name: str, app_id: str = None, app_key: str = None):
        self.api_key = api_key
        self.base_url = base_url
        self.model_name = model_name
        self.app_id = app_id
        self.app_key = app_key
        
        # 处理本地模型前缀
        self.is_local = False
        if self.model_name.startswith("Local/"):
            self.model_name = self.model_name[6:]  # 去掉 "Local/"
            self.is_local = True
            
        self.client = httpx.Client(timeout=60.0, trust_env=False)

    def compute_score(self, query: str, texts: List[str]) -> List[float]:
        """
        与 rerank 模型接口兼容的方法，支持本地部署模型的自定义格式
        """
        if not texts:
            return []

        try:
            # 确定 API URL
            url = self.base_url
            
            # 阿里云 DashScope 特殊处理
            is_dashscope = "dashscope.aliyuncs.com" in url
            if is_dashscope:
                # 阿里云兼容模式 URL 逻辑
                if not any(url.endswith(x) for x in ["/rerank", "/reranks"]):
                    if "compatible-mode" in url:
                        url = url.rstrip("/") + "/rerank"
                    else:
                        url = url.rstrip("/") + "/reranks"
            else:
                # 通用逻辑
                if "/v1/rerank" in url:
                    pass
                elif not url.endswith("/rerank"):
                    url = url.rstrip("/") + "/rerank"

            # 根据是否是本地模型构造不同的 Payload
            if self.is_local:
                # 本地部署模型通常采用 1-to-1 配对方式，即 queries 和 documents 长度一致
                payload = {
                    "queries": [query] * len(texts),
                    "documents": texts,
                    "task": "Given a web search query, retrieve relevant traces that answer the query"
                }
                # 如果有 model 字段也可以加上
                if self.model_name:
                    payload["model"] = self.model_name
            else:
                # 常见 Rerank API 格式 (如 BGE, Cohere, DashScope 等)
                payload = {
                    "model": self.model_name,
                    "query": query,
                    "documents": texts,
                    "top_n": len(texts)
                }
            
            headers = {
                "Content-Type": "application/json"
            }
            
            # 如果配置了本地鉴权，则添加鉴权头
            if self.is_local and self.app_id and self.app_key:
                auth_headers = authentication_header(url, self.app_id, self.app_key)
                headers.update(auth_headers)
            else:
                # 标准 API 使用 Bearer Token
                if self.api_key:
                    headers["Authorization"] = f"Bearer {self.api_key}"
            
            response = self.client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            
            result = response.json()
            
            # 解析分数。初始化为全 0
            scores = [0.0] * len(texts)
            
            # 1. 兼容本地 docx 格式: {"code": 200, "data": [0.98, 0.99]}
            if self.is_local and "data" in result and isinstance(result["data"], list):
                scores = result["data"]
            
            # 2. 兼容阿里云 DashScope 格式: {"output": {"results": [{"index": 0, "relevance_score": 0.9}, ...]}}
            elif "output" in result and isinstance(result["output"], dict) and "results" in result["output"]:
                for item in result["output"]["results"]:
                    idx = item.get("index")
                    if idx is not None and idx < len(scores):
                        scores[idx] = float(item["relevance_score"])
            
            # 3. 兼容标准格式1 (如 Cohere/BGE): {"results": [{"relevance_score": 0.8, "index": 0}, ...]}
            elif "results" in result and isinstance(result["results"], list):
                # 如果有 index，则按 index 填回原序
                if len(result["results"]) > 0 and "index" in result["results"][0]:
                    for item in result["results"]:
                        idx = item.get("index")
                        if idx is not None and idx < len(scores):
                            scores[idx] = float(item["relevance_score"])
                else:
                    # 如果没 index，假设按输入顺序返回 (虽然不推荐)
                    scores = [float(item["relevance_score"]) for item in result["results"]]
            
            # 4. 兼容标准格式2: {"data": {"results": [...]}}
            elif "data" in result and isinstance(result["data"], dict) and "results" in result["data"]:
                for item in result["data"]["results"]:
                    idx = item.get("index")
                    if idx is not None and idx < len(scores):
                        scores[idx] = float(item["relevance_score"])
            else:
                # 最后的兜底尝试
                logging.warning(f"Unexpected Rerank API response format: {result}")
                # 如果返回的是列表，可能直接是分数
                if isinstance(result, list):
                    scores = [float(s) for s in result]
                
            return scores
            
        except Exception as e:
            logging.error(f"Rerank API call failed: {e}")
            # 出错时回退到 0 分，确保流程不中断
            return [0.0] * len(texts)



def normalize_answer(s):
    if s is None:
        return ""
    if not isinstance(s, str):
        s = str(s) 
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)
    def white_space_fix(text):
        return " ".join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def setup_logging(log_file):
    log_format = '%(asctime)s - %(levelname)s - %(message)s'
    
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    handlers = [logging.FileHandler(log_file, mode='a', encoding='utf-8')]  
    handlers.append(logging.FileHandler(log_file, mode='a', encoding='utf-8'))
    logging.basicConfig(
        level=logging.INFO,
        format=log_format,
        handlers=handlers,
        force=True
    )
    # Suppress noisy HTTP request logs (e.g., 401 Unauthorized) from httpx/openai
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)

def min_max_normalize(x):
    min_val = np.min(x)
    max_val = np.max(x)
    range_val = max_val - min_val
    
    # Handle the case where all values are the same (range is zero)
    if range_val == 0:
        return np.ones_like(x)  # Return an array of ones with the same shape as x
    
    return (x - min_val) / range_val

class BM25Okapi:
    """A simple implementation of BM25Okapi for keyword search."""
    def __init__(self, corpus, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus)
        self.avgdl = sum(len(doc) for doc in corpus) / self.corpus_size
        self.doc_freqs = []
        self.idf = {}
        self.doc_len = []
        self._initialize(corpus)

    def _initialize(self, corpus):
        nd = {}  # word -> number of documents containing the word
        for document in corpus:
            self.doc_len.append(len(document))
            frequencies = {}
            for word in document:
                frequencies[word] = frequencies.get(word, 0) + 1
            self.doc_freqs.append(frequencies)
            for word in frequencies:
                nd[word] = nd.get(word, 0) + 1

        for word, freq in nd.items():
            self.idf[word] = math.log(1 + (self.corpus_size - freq + 0.5) / (freq + 0.5))

    def get_batch_scores(self, query, indices):
        scores = np.zeros(len(indices))
        for i, idx in enumerate(indices):
            doc_freq = self.doc_freqs[idx]
            for word in query:
                if word in doc_freq:
                    freq = doc_freq[word]
                    denominator = freq + self.k1 * (1 - self.b + self.b * self.doc_len[idx] / self.avgdl)
                    scores[i] += self.idf.get(word, 0) * freq * (self.k1 + 1) / denominator
        return scores

def reciprocal_rank_fusion(results_list: List[List[tuple]], k: int = 60) -> List[tuple]:
    """
    RRF fusion of multiple retrieval results.
    results_list: List of [ (item, score), ... ]
    """
    if not results_list:
        return []
    
    fused_scores = defaultdict(float)
    item_map = {}
    
    for results in results_list:
        for rank, (item, _) in enumerate(results):
            # Use item name/id or hash as key
            item_id = str(item) # fallback
            if isinstance(item, str):
                item_id = item
            elif hasattr(item, 'get') and item.get('id'):
                item_id = item.get('id')
            
            item_map[item_id] = item
            fused_scores[item_id] += 1.0 / (k + rank + 1)
            
    sorted_items = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
    return [(item_map[item_id], score) for item_id, score in sorted_items]


# =============================================================================
# EmbeddingStore - 向量存储与缓存
# =============================================================================

class EmbeddingStore:
    def __init__(self, embedding_model, db_filename, batch_size, namespace):
        self.embedding_model = embedding_model
        self.db_filename = db_filename
        self.batch_size = batch_size
        self.namespace = namespace
        
        self.hash_ids = []
        self.texts = []
        self.embeddings = []
        self.metadata = []
        self.hash_id_to_text = {}
        self.hash_id_to_idx = {}
        self.text_to_hash_id = {}
        self.hash_id_to_metadata = {}
        
        self._load_data()
    
    def _load_data(self):
        import os
        import pandas as pd
        if os.path.exists(self.db_filename):
            df = pd.read_parquet(self.db_filename)
            self.hash_ids = df["hash_id"].values.tolist()
            self.texts = df["text"].values.tolist()
            self.embeddings = df["embedding"].values.tolist()
            if "metadata" in df.columns:
                self.metadata = df["metadata"].values.tolist()
            else:
                self.metadata = [None] * len(self.hash_ids)
            
            self.hash_id_to_idx = {h: idx for idx, h in enumerate(self.hash_ids)}
            self.hash_id_to_text = {h: t for h, t in zip(self.hash_ids, self.texts)}
            self.text_to_hash_id = {t: h for t, h in zip(self.texts, self.hash_ids)}
            self.hash_id_to_metadata = {h: m for h, m in zip(self.hash_ids, self.metadata)}
            print(f"[{self.namespace}] Loaded {len(self.hash_ids)} records from {self.db_filename}")
        
    def insert_text(self, text_list, metadata_list=None):
        if metadata_list is None:
            metadata_list = [None] * len(text_list)
            
        nodes_dict = {}
        for text, meta in zip(text_list, metadata_list):
            h_id = compute_mdhash_id(text, prefix=self.namespace + "-")
            nodes_dict[h_id] = {'content': text, 'metadata': meta}
        
        all_hash_ids = list(nodes_dict.keys())
        
        existing = set(self.hash_ids)
        missing_ids = [h for h in all_hash_ids if h not in existing]
        
        if not missing_ids:
            return
            
        texts_to_encode = [nodes_dict[hash_id]["content"] for hash_id in missing_ids]
        metas_to_store = [nodes_dict[hash_id]["metadata"] for hash_id in missing_ids]
        all_embeddings = self.embedding_model.encode(texts_to_encode, normalize_embeddings=True, show_progress_bar=False, batch_size=self.batch_size)
        
        self._upsert(missing_ids, texts_to_encode, all_embeddings, metas_to_store)

    def _upsert(self, hash_ids, texts, embeddings, metadata=None):
        if metadata is None:
            metadata = [None] * len(hash_ids)
            
        self.hash_ids.extend(hash_ids)
        self.texts.extend(texts)
        self.embeddings.extend(embeddings)
        self.metadata.extend(metadata)
        
        self.hash_id_to_idx = {h: idx for idx, h in enumerate(self.hash_ids)}
        self.hash_id_to_text = {h: t for h, t in zip(self.hash_ids, self.texts)}
        self.text_to_hash_id = {t: h for t, h in zip(self.texts, self.hash_ids)}
        self.hash_id_to_metadata = {h: m for h, m in zip(self.hash_ids, self.metadata)}
        
        self._save_data()

    def _save_data(self):
        import os
        import pandas as pd
        data_to_save = pd.DataFrame({
            "hash_id": self.hash_ids,
            "text": self.texts,
            "embedding": self.embeddings,
            "metadata": self.metadata
        })
        os.makedirs(os.path.dirname(self.db_filename), exist_ok=True)
        data_to_save.to_parquet(self.db_filename, index=False)
      
    def get_hash_id_to_text(self):
        from copy import deepcopy
        return deepcopy(self.hash_id_to_text)
    
    def encode_texts(self, texts):
        return self.embedding_model.encode(texts, normalize_embeddings=True, show_progress_bar=False, batch_size=self.batch_size)
    
    def get_embeddings(self, hash_ids):
        import numpy as np
        if not hash_ids:
            return np.array([])
        indices = np.array([self.hash_id_to_idx[h] for h in hash_ids], dtype=np.intp)
        embeddings = np.array(self.embeddings)[indices]
        return embeddings
