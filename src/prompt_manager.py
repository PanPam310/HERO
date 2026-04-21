"""
提示词管理器 - 根据数据集类型加载对应的提示词配置
"""
import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional


class PromptManager:
    """提示词管理器，支持根据数据集类型加载不同的提示词"""
    
    _instance = None
    _prompts = None
    _dataset_type = "default"
    _eval_prompt_style = "default"
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if self._prompts is None:
            self._load_prompts()
    
    def _load_prompts(self):
        """加载提示词配置文件"""
        # 查找配置文件路径
        current_file = Path(__file__)
        config_path = current_file.parent.parent / "config" / "prompts.yaml"
        
        if not config_path.exists():
            raise FileNotFoundError(f"提示词配置文件未找到: {config_path}")
        
        with open(config_path, "r", encoding="utf-8") as f:
            self._prompts = yaml.safe_load(f)
    
    def set_dataset_type(self, dataset_name: str):
        """
        根据数据集名称设置数据集类型
        
        Args:
            dataset_name: 数据集名称，如 "personamem", "locomo_conv-41", "longmemeval/locomo_0_128"
        """
        dataset_name_lower = dataset_name.lower()
        
        if "personamem" in dataset_name_lower:
            self._dataset_type = "personamem"
        else:
            self._dataset_type = "default"
        
        print(f"📝 提示词类型设置为: {self._dataset_type} (数据集: {dataset_name})")
    
    def set_eval_prompt_style(self, style: str):
        """
        设置评估提示词风格
        
        Args:
            style: "default" 使用原始 CORRECT/WRONG JSON 风格,
                   "lightmem" 使用 yes/no 风格
        """
        valid_styles = ("default", "lightmem")
        if style not in valid_styles:
            raise ValueError(f"无效的 eval_prompt_style: {style}, 可选值: {valid_styles}")
        self._eval_prompt_style = style
        print(f"📝 评估提示词风格设置为: {self._eval_prompt_style}")
    
    def get_eval_prompt_style(self) -> str:
        """获取当前评估提示词风格"""
        return self._eval_prompt_style
    
    def get_dataset_type(self) -> str:
        """获取当前数据集类型"""
        return self._dataset_type
    
    def is_personamem(self) -> bool:
        """判断当前是否为 PersonaMem 数据集"""
        return self._dataset_type == "personamem"
    
    def get_qa_system_prompt(self) -> str:
        """获取 QA 系统提示词"""
        return self._prompts[self._dataset_type]["qa"]["system_prompt"].strip()
    
    def get_qa_user_template(self) -> str:
        """获取 QA 用户提示词模板"""
        return self._prompts[self._dataset_type]["qa"]["user_template"].strip()
    
    def format_qa_user_prompt(
        self, 
        traces: str, 
        question: str, 
        facts_section: str = "",
        options: str = ""
    ) -> str:
        """
        格式化 QA 用户提示词
        
        Args:
            traces: 检索到的trace
            question: 用户问题
            facts_section: 相关 Facts（可选）
            options: 选项（PersonaMem 专用）
        
        Returns:
            格式化后的用户提示词
        """
        template = self.get_qa_user_template()
        
        # 处理 facts_section
        if facts_section:
            facts_section = f"Relevant Facts:\n{facts_section}"
        
        # 格式化模板
        formatted = template.format(
            traces=traces,
            question=question,
            facts_section=facts_section,
            options=options if options else ""
        )
        
        return formatted.strip()
    
    def get_evaluate_config(self) -> Dict[str, Any]:
        """获取评估配置"""
        return self._prompts[self._dataset_type]["evaluate"]
    
    def use_llm_judge(self) -> bool:
        """是否使用 LLM Judge 进行评估"""
        return self._prompts[self._dataset_type]["evaluate"].get("use_llm_judge", True)
    
    def get_evaluate_system_prompt(self) -> str:
        """获取评估系统提示词（仅当 use_llm_judge=True 时使用）"""
        if not self.use_llm_judge():
            return ""
        eval_config = self._prompts[self._dataset_type]["evaluate"]
        if self._eval_prompt_style != "default" and self._eval_prompt_style in eval_config:
            return eval_config[self._eval_prompt_style]["system_prompt"].strip()
        return eval_config["system_prompt"].strip()
    
    def get_evaluate_user_prompt(self) -> str:
        """获取评估用户提示词模板（仅当 use_llm_judge=True 时使用）"""
        if not self.use_llm_judge():
            return ""
        eval_config = self._prompts[self._dataset_type]["evaluate"]
        if self._eval_prompt_style != "default" and self._eval_prompt_style in eval_config:
            return eval_config[self._eval_prompt_style]["user_prompt"].strip()
        return eval_config["user_prompt"].strip()
    
    def format_evaluate_prompt(
        self, 
        question: str, 
        gold_answer: str, 
        generated_answer: str
    ) -> str:
        """格式化评估提示词"""
        template = self.get_evaluate_user_prompt()
        return template.format(
            question=question,
            gold_answer=gold_answer,
            generated_answer=generated_answer
        )
    
    # ========== 共享提示词 ==========
    
    def get_query_rewrite_prompt(self, question: str) -> str:
        """获取查询改写提示词"""
        template = self._prompts["shared"]["query_rewrite"]["prompt"]
        return template.format(question=question).strip()
    
    def get_ner_batch_prompts(self, formatted_texts: str) -> tuple:
        """获取批量 NER 提示词"""
        system = self._prompts["shared"]["ner"]["batch_system_prompt"].strip()
        user = self._prompts["shared"]["ner"]["batch_user_prompt"].format(
            formatted_texts=formatted_texts
        ).strip()
        return system, user
    
    def get_ner_question_prompts(self, question: str) -> tuple:
        """获取问题 NER 提示词"""
        system = self._prompts["shared"]["ner"]["question_system_prompt"].strip()
        user = self._prompts["shared"]["ner"]["question_user_prompt"].format(
            question=question
        ).strip()
        return system, user
    
    def get_intent_analysis_prompts(self, question: str, categories: str) -> tuple:
        """获取意图分析提示词"""
        system = self._prompts["shared"]["intent_analysis"]["system_prompt"].strip()
        user = self._prompts["shared"]["intent_analysis"]["user_prompt"].format(
            question=question,
            categories=categories
        ).strip()
        return system, user
    
    def get_facts_extraction_prompt(self) -> str:
        """获取 Facts 提取系统提示词"""
        return self._prompts["shared"]["facts_extraction"]["system_prompt_without_profile"].strip()

    def get_query_intent_classification_prompt(self, question: str) -> str:
        """
        获取 Query 意图分类提示词
        
        Args:
            question: 用户问题
            
        Returns:
            格式化后的意图分类提示词
        """
        template = self._prompts["shared"]["query_intent_classification"]["user_prompt"]
        return template.format(question=question).strip()


# 全局实例
_prompt_manager: Optional[PromptManager] = None


def get_prompt_manager() -> PromptManager:
    """获取全局 PromptManager 实例"""
    global _prompt_manager
    if _prompt_manager is None:
        _prompt_manager = PromptManager()
    return _prompt_manager


def init_prompt_manager(dataset_name: str, eval_prompt_style: str = "default") -> PromptManager:
    """
    初始化提示词管理器并设置数据集类型
    
    Args:
        dataset_name: 数据集名称
        eval_prompt_style: 评估提示词风格，"default" 或 "lightmem"
    
    Returns:
        PromptManager 实例
    """
    pm = get_prompt_manager()
    pm.set_dataset_type(dataset_name)
    if eval_prompt_style != "default":
        pm.set_eval_prompt_style(eval_prompt_style)
    return pm
