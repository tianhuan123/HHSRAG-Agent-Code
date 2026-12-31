import os
import re
from pathlib import Path
from typing import Dict, List

from loguru import logger
from enum import Enum

# 定义一个进度指示符列表，用于显示处理进度的动画效果
Process_tickers = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]

# 定义默认的文本分隔符列表，包括段落分隔符、换行符、句子结束标点、空白字符和特殊字符等
Default_text_separator = [
    # Paragraph separators
    "\n\n",
    "\r\n\r\n",
    # Line breaks
    "\n",
    "\r\n",
    # Sentence ending punctuation
    "。",  # Chinese period
    "．",  # Full-width dot
    ".",  # English period
    "！",  # Chinese exclamation mark
    "!",  # English exclamation mark
    "？",  # Chinese question mark
    "?",  # English question mark
    # Whitespace characters
    " ",  # Space
    "\t",  # Tab
    "\u3000",  # Full-width space
    # Special characters
    "\u200b",  # Zero-width space (used in some Asian languages)
]

# 获取当前工作目录作为包根目录的函数
def get_package_root():
    package_root = Path(__file__).resolve().parents[2]
    return package_root

# 获取项目根目录的函数
def get_root():
    """Get the project root directory."""
    # 检查环境变量中是否指定了项目根目录
    project_root_env = os.getenv("METAGPT_PROJECT_ROOT")
    if project_root_env:
        project_root = Path(project_root_env)
        logger.info(f"PROJECT_ROOT set from environment variable to {str(project_root)}")
    else:
        # 如果环境变量未设置，则回退到包根目录
        project_root = get_package_root()

    return project_root

# 获取项目根目录并赋值给 GRAPHRAG_ROOT 变量
GRAPHRAG_ROOT = get_root()

# 定义配置文件根目录，为用户主目录下的 "Option" 文件夹
CONFIG_ROOT = Path.home() / "Option"

# 定义超时相关的配置
# 使用 llm.timeout 配置，当前设置为 0
USE_CONFIG_TIMEOUT = 0
# LLM API 的超时时间，设置为 300 秒
LLM_API_TIMEOUT = 300

# 定义用于分割 tokens 的分隔符
GRAPH_FIELD_SEP = "<SEP>"

# 定义默认的实体类型列表
DEFAULT_ENTITY_TYPES = ["organization", "person", "geo", "event"]
# 定义默认的元组分隔符
DEFAULT_TUPLE_DELIMITER = "<|>"
# 定义默认的记录分隔符
DEFAULT_RECORD_DELIMITER = "##"
# 定义默认的完成分隔符
DEFAULT_COMPLETION_DELIMITER = "<|COMPLETE|>"

# 定义被忽略的消息 ID
IGNORED_MESSAGE_ID = "0"

# 用于内存相关的配置
# 消息路由的 "发送者" 字段名
MESSAGE_ROUTE_FROM = "sent_from"
# 消息路由的 "接收者" 字段名
MESSAGE_ROUTE_TO = "send_to"
# 消息路由的 "原因" 字段名
MESSAGE_ROUTE_CAUSE_BY = "cause_by"
# 消息元数据的 "角色" 字段名
MESSAGE_META_ROLE = "role"
# 消息路由到所有接收者的特殊标识
MESSAGE_ROUTE_TO_ALL = "<all>"
# 消息路由到无接收者的特殊标识
MESSAGE_ROUTE_TO_NONE = "<none>"

# 用于 Medical-Graph-RAG 相关的配置
# 节点模式的正则表达式，用于匹配节点信息
NODE_PATTERN = r"Node\(id='(.*?)', type='(.*?)'\)"
# 关系模式的正则表达式，用于匹配关系信息
REL_PATTERN  = r"Relationship\(subj=Node\(id='(.*?)', type='(.*?)'\), obj=Node\(id='(.*?)', type='(.*?)'\), type='(.*?)'\)"

# Relationship(subj=Node(id=\'Scott Derrickson\', type=\'Person\'), obj=Node(id=\'Deliver Us From Evil\', type=\'Film\')

# 用于 wiki-link 的 GCUBE_TOKEN
GCUBE_TOKEN = '07e1bd33-c0f5-41b0-979b-4c9a859eec3f-843339462'

# 定义一个十六进制颜色码，并将其转换为 RGB 值和 ANSI 颜色码
hex_color = "#ea6eaf"
r = int(hex_color[1:3], 16)
g = int(hex_color[3:5], 16)
b = int(hex_color[5:7], 16)
ANSI_COLOR = f"\033[38;2;{r};{g};{b}m"

# 定义 token 与字符的比例
TOKEN_TO_CHAR_RATIO = 4

# 关系别名映射
# RELATION_ALIAS_MAPPING = {
#     "has occupation": "occupation",
#     "born": "place of birth",
# }
RELATION_ALIAS_MAPPING: dict[str, list[str]] = {
    "occupation": ["has occupation", "works as", "job","occupation"],
    "place of birth": ["born", "birthplace","place of birth"],
}

#关系边映射机制 _resolve_relation_name 同时返回 标准名 + 相似度
def resolve_relation_name_with_score(rel_name, alias_map, threshold=0.5):
    # 构造反向映射（支持一个标准名多个别名）,即从「任意别名」快速找到其标准名称
    def build_reverse_alias_map(alias_map):
        reverse = {}
        for std_name, aliases in alias_map.items():
            all_names = ([std_name]
                         + (aliases if isinstance(aliases, list) else []))
            for name in all_names:
                reverse[name.lower()] = std_name
        return reverse
    #分词函数，把文本拆成词的集合，方便后续计算相似度
    def tokenize(text):
        return set(re.findall(r'\w+', text.lower()))

    # jaccard_similarity计算
    def jaccard_similarity(a, b):
        return len(a & b) / len(a | b) if a and b else 0.0
    #把alias_map 转成别名->标准名的快速查找字典
    reverse_alias = build_reverse_alias_map(alias_map)
    rel_name_lower = rel_name.lower()

    #映射命中，返回标准名与相似分数
    if rel_name_lower in reverse_alias:
        return reverse_alias[rel_name_lower], 1.0
    #映射未命中
    rel_tokens = tokenize(rel_name)
    best_match, best_score = None, 0.0

    for alias_name in reverse_alias:
        score = jaccard_similarity(rel_tokens, tokenize(alias_name))
        # 找到相似度最高的那个标准名
        if score > best_score:
            best_match = reverse_alias[alias_name]
            best_score = score
    #相似分数大于设定阈值，返回最佳标准名与分数
    if best_score >= threshold:
        return best_match, best_score
    else:
        return rel_name, 0.0  # 保持原始名称，表示无有效匹配

#normalize_relation()只返回标准化的关系名,用于结构标准化，匹配到则替换
def normalize_relation(relation: str, threshold=0.5) -> str:
    """
    将关系名标准化为预定义形式。优先使用精确匹配，其次用 Jaccard 相似度模糊匹配。

    参数：
    - relation: 原始关系名
    - threshold: Jaccard 相似度匹配阈值

    返回：
    - 标准化后的关系名，若无匹配则返回原名
    """

    def build_reverse_alias_map(alias_map):
        reverse = {}
        for std_name, aliases in alias_map.items():
            all_names = [std_name] + (aliases if isinstance(aliases, list) else [])
            for name in all_names:
                reverse[name.lower()] = std_name
        return reverse

    def tokenize(text):
        return set(re.findall(r'\w+', text.lower()))

    def jaccard_similarity(a, b):
        return len(a & b) / len(a | b) if a and b else 0.0

    rel_lower = relation.lower()
    reverse_map = build_reverse_alias_map(RELATION_ALIAS_MAPPING)

    # 精确匹配优先
    if rel_lower in reverse_map:
        return reverse_map[rel_lower]

    # 模糊匹配（交并比）
    rel_tokens = tokenize(rel_lower)
    best_match, best_score = None, 0.0

    for alias in reverse_map:
        score = jaccard_similarity(rel_tokens, tokenize(alias))
        if score > best_score:
            best_match = reverse_map[alias]
            best_score = score

    return best_match if best_score >= threshold else relation




# 定义一个枚举类 Retriever，表示检索器的类型
class Retriever(Enum):
    ENTITY = "entity"
    RELATION = "relationship"
    CHUNK = "chunk"
    COMMUNITY = "community"
    SUBGRAPH = "subgraph"