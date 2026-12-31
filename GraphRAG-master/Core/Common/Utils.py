import csv
import io
import numbers
import re
import shutil
from hashlib import md5
from itertools import chain
from typing import Any, Dict, Iterable, List, Tuple, Union

import numpy as np
import tiktoken
from scipy.sparse import csr_matrix
from tenacity import RetryCallState

from Core.Common.Constants import GRAPH_FIELD_SEP
from Core.Common.Logger import logger


# 单例模式装饰器，确保一个类只有一个实例
def singleton(cls):
    instances = {}

    def get_instance(*args, **kwargs):
        if cls not in instances:
            instances[cls] = cls(*args, **kwargs)
        return instances[cls]

    return get_instance


# 计算字符串的 MD5 哈希值，并添加前缀
def mdhash_id(content, prefix: str = ""):
    return prefix + md5(content.encode()).hexdigest()


# 清理字符串，去除 HTML 转义字符、控制字符和其他不需要的字符
# def clean_str(input: Any) -> str:
#     """Clean an input string by removing HTML escapes, control characters, and other unwanted characters."""
#     # 如果输入不是字符串，直接返回输入
#     if not isinstance(input, str):
#         return input
#
#     result = html.unescape(input.strip())
#     # https://stackoverflow.com/questions/4324790/removing-control-characters-from-a-string-in-python
#     result = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", result)
#
#     # 去除非字母数字字符并转换为小写
#     return re.sub('[^A-Za-z0-9 ]', ' ', result.lower()).strip()

def clean_str(input: Any) -> str:
    """Clean an input string by removing unwanted characters and HTML escapes."""
    # 如果输入是列表，将其转换为字符串
    if isinstance(input, list):
        input = ''.join(input)

    # 如果输入不是字符串，直接返回空字符串
    if not isinstance(input, str):
        return ""

    # 移除控制字符和多余的空白字符
    cleaned = input.strip()

    # 其他清理操作，可以根据需求进行修改
    # 例如，移除HTML转义字符（如果有的话）
    cleaned = re.sub(r"&[a-zA-Z0-9#]+;", "", cleaned)  # 移除 HTML 转义字符

    # 移除不需要的字符，可以自定义
    cleaned = re.sub(r"[^\w\s]", "", cleaned)  # 只保留字母、数字和空格

    return cleaned


# 使用多个分隔符分割字符串
def split_string_by_multi_markers(
        text: str, delimiters: list[str]
) -> list[str]:
    """
    Split a string by multiple delimiters.

    Args:
        text (str): The string to split. 要分割的字符串
        delimiters (list[str]): A list of delimiter strings. 分隔符字符串列表

    Returns:
        list[str]: A list of strings, split by the delimiters. 按分隔符分割后的字符串列表
    """
    if not delimiters:
        return [text]
    split_pattern = "|".join(re.escape(delimiter) for delimiter in delimiters)
    segments = re.split(split_pattern, text)
    return [segment.strip() for segment in segments if segment.strip()]


# 检查字符串是否匹配浮点数的正则表达式
def is_float_regex(value: str) -> bool:
    """
    Check if a string matches the regular expression for a float.

    Args:
        value (str): The string to check. 要检查的字符串

    Returns:
        bool: Whether the string matches the regular expression. 字符串是否匹配正则表达式
    """
    return bool(re.match(r"^[-+]?[0-9]*\.?[0-9]+$", value))


# Json 操作

import json
import os


# 将 JSON 对象写入文件
def write_json(json_obj, file_name):
    with open(file_name, "w", encoding="utf-8") as f:
        json.dump(json_obj, f, indent=2, ensure_ascii=False)


# 从文件加载 JSON 对象
def load_json(file_name):
    if not os.path.exists(file_name):
        return None
    with open(file_name, encoding="utf-8") as f:
        return json.load(f)


# 从解析后的 JSON 输出生成社区报告字符串
def community_report_from_json(parsed_output: dict) -> str:
    """Generate a community report string from parsed JSON output.

    Args:
        parsed_output (dict): A dictionary containing keys 'title','summary', and 'findings'.
                              'findings' is expected to be a list of dictionaries or strings.
                              包含 'title'、'summary' 和 'findings' 键的字典，'findings' 预计是字典或字符串的列表

    Returns:
        str: A formatted string representing the community report. 表示社区报告的格式化字符串
    """
    title = parsed_output.get("title", "Report")
    summary = parsed_output.get("summary", "")
    findings = parsed_output.get("findings", [])

    report_sections = []
    for finding in findings:
        if isinstance(finding, str):
            report_sections.append(f"## {finding}\n")
        elif isinstance(finding, dict):
            summary = finding.get("summary", "")
            explanation = finding.get("explanation", "")
            report_sections.append(f"## {summary}\n\n{explanation}")

    return f"# {title}\n\n{summary}\n\n" + "\n\n".join(report_sections)


# 将列表的列表转换为带引号的 CSV 格式字符串
def list_to_quoted_csv_string(data: List[List[Any]]) -> str:
    """Converts a list of lists into a CSV formatted string with quoted values."""

    def enclose_string_with_quotes(content: Any) -> str:
        if isinstance(content, numbers.Number):
            return str(content)
        content = str(content).strip().strip("'").strip('"')
        return f'"{content}"'

    return "\n".join(
        [
            ",\t".join([enclose_string_with_quotes(data_dd) for data_dd in data_d])
            for data_d in data
        ]
    )


# 从字符串解析值，尝试将其转换为适当的类型
def parse_value_from_string(value: str):
    """
    Parse a value from a string, attempting to convert it into the appropriate type.

    Args:
        value: The string value to parse. 要解析的字符串值

    Returns:
        The value converted to its appropriate type (e.g., int, float, bool, str).
        转换为适当类型的值（例如，int、float、bool、str）
    """
    try:
        if value.lower() == 'true':
            return True
        elif value.lower() == 'false':
            return False
        elif value.isdigit():
            return int(value)
        else:
            return float(value) if '.' in value else value.strip('"')
    except ValueError:
        return value

from typing import Union, Optional
import json, ast, re

def parse_value_from_string_diy(value: str) -> Union[str, float, int, bool, None]:
    value = value.strip().strip('"').strip("'")
    if value.lower() in {"null", "none"}:
        return None
    elif value.lower() in {"true", "false"}:
        return value.lower() == "true"
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value

def convert_set_triple_to_dict(triple_str: str) -> Optional[dict]:
    """将 {"a", "b", "c"} 格式的字符串转换为 {"subject": ..., "predicate": ..., "object": ...}"""
    match = re.match(
        r'^\{[ \n]*"?([^,"]+)"?[ \n]*,[ \n]*"?([^,"]+)"?[ \n]*,[ \n]*"?([^,"}]+)"?[ \n]*\}$',
        triple_str.strip()
    )
    if match:
        return {
            "subject": match.group(1).strip(),
            "predicate": match.group(2).strip(),
            "object": match.group(3).strip()
        }
    return None

# def sanitize_json_string(s):
#     # 替换单引号为双引号
#     s = re.sub(r"(?<!\\)'", '"', s)
#     # 尝试将大写字段名小写化（可选）
#     s = re.sub(r'"([A-Z][a-zA-Z0-9_]*)"\s*:', lambda m: f'"{m.group(1).lower()}"' + ':', s)
#     return s
def sanitize_json_string(text: str) -> str:
    """
    将 Python 风格的 dict 字符串（使用单引号）转换为合法的 JSON 字符串（双引号）
    """
    try:
        # 用 ast 解析成对象再 dump 成 JSON（确保兼容性）
        obj = ast.literal_eval(text)
        return json.dumps(obj)
    except Exception:
        return text  # 返回原文本，让上层 json.loads 尝试或报错

def prase_json_from_response(response: str) -> Union[dict, list, None]:
    """
    尽可能从 response 字符串中提取 JSON 数据。
    优先使用标准 JSON 解析，失败则 fallback 到 ast、集合转列表或正则提取。
    """

    stack = []
    first_json_start = None

    # 1. 使用大括号提取标准 JSON 块
    for i, char in enumerate(response):
        if char == '{':
            stack.append(i)
            if first_json_start is None:
                first_json_start = i
        elif char == '}':
            if stack:
                stack.pop()
                if not stack and first_json_start is not None:
                    first_json_str = response[first_json_start:i + 1].strip()

                    # ✅ 优先判断是否是集合三元组形式
                    triple_dict = convert_set_triple_to_dict(first_json_str)
                    if triple_dict:
                        return triple_dict

                    # 处理 Python 风格的 dict 格式 (单引号) → 转换为合法的 JSON 格式
                    first_json_str = sanitize_json_string(first_json_str)

                    try:
                        return json.loads(first_json_str.replace("\n", ""))
                    except json.JSONDecodeError as e:
                        logger.warning(f"[JSON] decoding failed: {e}. Attempted string: {first_json_str[:100]}...")
                    finally:
                        first_json_start = None

    # 2. fallback: 尝试 ast.literal_eval
    try:
        result = ast.literal_eval(response)
        if isinstance(result, (dict, list)):
            return result
    except Exception as e:
        logger.warning(f"[prase_json_from_response] ast fallback 失败: {e}")

    # 3. fallback: 纯集合 {"a", "b", "c"} 形式 → list
    if response.strip().startswith("{") and response.strip().endswith("}"):
        try:
            converted = ast.literal_eval(response.replace("null", "None"))
            if isinstance(converted, set):
                return list(converted)
        except Exception as e:
            logger.warning(f"[prase_json_from_response] 集合转列表失败: {e}")

        # fallback: 检查是否是三元组
        triple_dict = convert_set_triple_to_dict(response.strip())
        if triple_dict:
            return triple_dict

    # 4. fallback: 正则提取 key-value 结构
    # regex_pattern = r'(?P<key>"?\w+"?)\s*:\s*(?P<value>{[^}]*}|".*?"|[^,}]+)'
    regex_pattern = r'["\']?(?P<key>\w+)["\']?\s*:\s*(?P<value>"[^"]*"|\'[^\']*\'|\{.*?\}|[^,}\n]+)'
    extracted_values = {}

    for match in re.finditer(regex_pattern, response, re.DOTALL):
        key = match.group('key').strip('"')
        value = match.group('value').strip()

        if value.startswith('{') and value.endswith('}'):
            nested = prase_json_from_response(value)
            extracted_values[key] = nested
        else:
            extracted_values[key] = parse_value_from_string_diy(value)

    if not extracted_values:
        logger.warning("[prase_json_from_response] fallback 提取失败")
        return None

    logger.info("[prase_json_from_response] fallback 提取成功")
    return extracted_values


def is_valid_triple(triple) -> bool:
    return isinstance(triple, (list, tuple)) and len(triple) == 3 and all(triple)

from transformers import AutoTokenizer
tokenizer_path = r"D:\Program Files (x86)\deepseek-tokenizer\r1ByApi"
#tokenizer_path = r"/root/autodl-tmp/deepseek-tokenizer/r1ByApi"
Tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)

def encode_string_by_tiktoken(content: str, model_name: str = "cl100k_base", tokenizer=None):
    """
    根据模型名称编码文本，优先使用 transformers.Tokenizer，其次使用 tiktoken。
    """
    try:
        if tokenizer:
            return tokenizer.encode(content, add_special_tokens=False)
        elif tokenizer_path and os.path.isdir(tokenizer_path):
            tokenizer = Tokenizer
            return tokenizer.encode(content, add_special_tokens=False)
    except Exception as e1:
        logger.warning(f"[encode_string_by_tiktoken] Transformers 加载失败: {e1}")

    try:
        ENCODER = tiktoken.get_encoding(model_name)
        return ENCODER.encode(content)
    except Exception as e2:
        logger.warning(f"[encode_string_by_tiktoken] tiktoken 加载失败，fallback 为字符编码: {e2}")
        return [ord(c) for c in content]  # fallback 最简单方式

def decode_string_by_tiktoken(tokens: list[int], model_name: str = "cl100k_base"):
    """
    根据模型名称解码 token，优先使用 transformers.Tokenizer，其次使用 tiktoken。
    """
    try:
        tokenizer = Tokenizer
        return tokenizer.decode(tokens, skip_special_tokens=True)
    except Exception as e1:
        logger.warning(f"[decode_string_by_tiktoken] Transformers 加载失败，尝试使用 tiktoken: {e1}")

    try:
        import tiktoken
        ENCODER = tiktoken.get_encoding(model_name)
        return ENCODER.decode(tokens)
    except Exception as e2:
        logger.warning(f"[decode_string_by_tiktoken] tiktoken 解码失败，fallback 为字符拼接: {e2}")
        return "".join(chr(t) for t in tokens if isinstance(t, int))


# 根据 token 大小截断字符串
def truncate_str_by_token_size(input_str: str, max_token_size: int, tokenizer=Tokenizer, model_name: str = "cl100k_base"):
    """
    根据最大 token 数截断字符串，兼容 transformers、tiktoken，支持 fallback。

    Args:
        input_str (str): 要截断的字符串
        max_token_size (int): 最大允许的 token 数
        tokenizer: 可选的 transformers tokenizer 实例
        model_name (str): tokenizer 模型名称（默认为 tiktoken 的 cl100k_base）

    Returns:
        str: 截断后的字符串
    """
    if max_token_size <= 0:
        return ""

    try:
        if tokenizer:
            tokens = tokenizer.encode(input_str, add_special_tokens=False)
            return tokenizer.decode(tokens[:max_token_size])
        else:
            import tiktoken
            enc = tiktoken.get_encoding(model_name)
            tokens = enc.encode(input_str)
            return enc.decode(tokens[:max_token_size])
    except Exception as e:
        logger.warning(f"[truncate_str_by_token_size] fallback 使用字符截断: {e}")
        return input_str[:max_token_size * 4]  # 估算 1 token ~ 4 chars


def truncate_list_by_token_size(list_data: list, key: callable = lambda x: str(x),
                                 max_token_size: int = 512, tokenizer=Tokenizer, model_name: str = "cl100k_base"):
    """
    根据 token 限制截断列表，支持 transformers / tiktoken / fallback。

    Args:
        list_data (list): 要处理的列表数据
        key (callable): 从列表元素提取文本的函数，默认为 str(x)
        max_token_size (int): 最大允许的 token 数
        tokenizer: 可选的 transformers tokenizer 实例
        model_name (str): fallback 用的 tiktoken 模型名（默认 cl100k_base）

    Returns:
        list: 截断后的列表
    """
    if max_token_size <= 0:
        return []

    total_tokens = 0
    result = []

    for item in list_data:
        text = key(item)

        try:
            if tokenizer:
                token_count = len(tokenizer.encode(text, add_special_tokens=False))
            else:
                import tiktoken
                enc = tiktoken.get_encoding(model_name)
                token_count = len(enc.encode(text))
        except Exception as e:
            logger.warning(f"[truncate_list_by_token_size] fallback 使用字符估算: {e}")
            token_count = max(1, len(text) // 4)

        if total_tokens + token_count > max_token_size:
            break

        total_tokens += token_count
        result.append(item)

    return result


# 对列表值进行最小-最大归一化
def min_max_normalize(x):
    """
    Min-max normalization of a list of values.

    Args:
        x (list): A list of values to normalize. 要归一化的值列表
        Returns: A list of normalized values. 归一化后的值列表
    """
    return (x - np.min(x)) / (np.max(x) - np.min(x))


# 获取类名
def get_class_name(cls) -> str:
    """Return class name"""
    return f"{cls.__module__}.{cls.__name__}"


# 将任意类型转换为字符串，返回类名或对象的类名，或者如果是字符串类型则返回自身
def any_to_str(val: Any) -> str:
    """Return the class name or the class name of the object, or 'val' if it's a string type."""
    if isinstance(val, str):
        return val
    elif not callable(val):
        return get_class_name(type(val))
    else:
        return get_class_name(val)


# 记录日志并重新抛出异常
def log_and_reraise(retry_state: RetryCallState):
    logger.error(f"Retry attempts exhausted. Last exception: {retry_state.outcome.exception()}")
    logger.warning(
        """
Recommend going to https://deepwisdom.feishu.cn/wiki/MsGnwQBjiif9c3koSJNcYaoSnu4#part-XdatdVlhEojeAfxaaEZcMV3ZniQ
See FAQ 5.8
"""
    )
    raise retry_state.outcome.exception()


# 将任意类型转换为字符串集合
def any_to_str_set(val) -> set:
    """Convert any type to string set."""
    res = set()

    # 检查值是否可迭代，但不是字符串（因为字符串在技术上也是可迭代的）
    if isinstance(val, (dict, list, set, tuple)):
        # 对字典进行特殊处理，迭代值
        if isinstance(val, dict):
            val = val.values()

        for i in val:
            res.add(any_to_str(i))
    else:
        res.add(any_to_str(val))

    return res


# 构建用于合并的数据
def build_data_for_merge(data: dict) -> dict:
    """
    Build data for merge.

    Args:
        data (dict): A dictionary containing data to be merged. 包含要合并数据的字典

    Returns:
        A dictionary containing data to be merged. 包含要合并数据的字典
    """

    res = {}
    for k, v in data.items():
        if isinstance(v, str):
            res[k] = split_string_by_multi_markers(v, [GRAPH_FIELD_SEP])
        elif isinstance(v, float):
            res[k] = [v]
    return res


# 从边的列表创建 CSR 矩阵
def csr_from_indices(edges: List[List[int]], shape: Tuple[int, int]) -> csr_matrix:
    """Create a CSR matrix from a list of lists."""
    # 提取行和列索引
    row_indices = [edge[0] for edge in edges]
    col_indices = [edge[1] for edge in edges]

    values = np.ones(len(edges))
    # 创建 CSR 矩阵
    return csr_matrix((values, (row_indices, col_indices)), shape=shape)


# 从列表的列表创建 CSR 矩阵
def csr_from_indices_list(data: List[List[int]], shape: Tuple[int, int]) -> csr_matrix:
    """Create a CSR matrix from a list of lists."""
    num_rows = len(data)

    # 展平列表的列表并创建相应的行索引
    row_indices = np.repeat(np.arange(num_rows), [len(row) for row in data])
    col_indices = np.concatenate(data) if num_rows > 0 else np.array([], dtype=np.int64)

    # 数据值（在这种情况下全为 1）
    values = np.broadcast_to(1, len(row_indices))

    # 创建 CSR 矩阵
    return csr_matrix((values, (row_indices, col_indices)), shape=shape)


# 清理存储路径，删除文件或目录
def clean_storage(path):
    try:
        if os.path.exists(path):
            if os.path.isfile(path):
                os.remove(path)
                #print(f"File {path} has been deleted.")
            elif os.path.isdir(path):
                shutil.rmtree(path)
                #print(f"Directory {path} and its contents have been deleted.")
            else:
                print(f"The path {path} exists but is not a file or directory.")
        else:
            print(f"The path {path} does not exist.")
    except Exception as e:
        print(f"An error occurred while deleting {path}: {e}")


# 将 CSV 字符串转换为列表的列表
def csv_string_to_list(csv_string: str) -> List[List[str]]:
    output = io.StringIO(csv_string)
    reader = csv.reader(output)
    return [row for row in reader]


# 处理合并上下文，合并和去重
def process_combine_contexts(hl, ll):
    header = None
    list_hl = csv_string_to_list(hl.strip())
    list_ll = csv_string_to_list(ll.strip())

    if list_hl:
        header = list_hl[0]
        list_hl = list_hl[1:]
    if list_ll:
        header = list_ll[0]
        list_ll = list_ll[1:]
    if header is None:
        return ""

    if list_hl:
        list_hl = [",".join(item[1:]) for item in list_hl if item]
    if list_ll:
        list_ll = [",".join(item[1:]) for item in list_ll if item]

    combined_sources = []
    seen = set()

    for item in list_hl + list_ll:
        if item and item not in seen:
            combined_sources.append(item)
            seen.add(item)

    combined_sources_result = [",\t".join(header)]

    for i, item in enumerate(combined_sources, start=1):
        combined_sources_result.append(f"{i},\t{item}")

    combined_sources_result = "\n".join(combined_sources_result)

    return combined_sources_result


# 合并实体、关系和源的上下文
# 合并和去重源
def combine_contexts(entities, relationships, sources):
    # Function to extract entities, relationships, and sources from context strings
    hl_entities, ll_entities = entities[0], entities[1]
    hl_relationships, ll_relationships = relationships[0], relationships[1]
    hl_sources, ll_sources = sources[0], sources[1]
    # 合并和去重实体
    combined_entities = process_combine_contexts(hl_entities, ll_entities)

    # 合并和去重关系
    combined_relationships = process_combine_contexts(
        hl_relationships, ll_relationships
    )

    # 合并和去重源
    combined_sources = process_combine_contexts(hl_sources, ll_sources)

    return combined_entities, combined_relationships, combined_sources


# 将数据转储为 CSV 格式的字符串列表
def dump_to_csv(
        data: Iterable[object],
        fields: List[str],
        separator: str = "\t",
        with_header: bool = False,
        **values: Dict[str, List[Any]],
) -> List[str]:
    rows = list(
        chain(
            (separator.join(chain(fields, values.keys())),) if with_header else (),
            chain(
                separator.join(
                    chain(
                        (str(d[field]).replace("\t", "    ") for field in fields),
                        (str(v).replace("\t", "    ") for v in vs),
                    )
                )
                for d, *vs in zip(data, *values.values())
            ),
        )
    )
    return rows


# 将数据转储为带有引用的列表
def dump_to_reference_list(data: Iterable[object], separator: str = "\n=====\n\n"):
    return [f"[{i + 1}]  {d}{separator}" for i, d in enumerate(data)]


# 根据最大 token 数将上下文转换为字符串表示
def to_str_by_maxtokens(max_chars, entities, relationships, chunks) -> str:
    """Convert the context to a string representation."""

    csv_tables = {
        "entities": dump_to_csv([e for e in entities], ["entity_name", "content"], with_header=True),
        "relationships": dump_to_csv(
            [r for r in relationships], ["src_id", "tgt_id", "description"], with_header=True
        ),

        "chunks": dump_to_reference_list([str(c) for c in chunks]),
    }
    csv_tables_row_length = {k: [len(row) for row in table] for k, table in csv_tables.items()}

    include_up_to = {
        "entities": 0,
        "relationships": 0,
        "chunks": 0,
    }

    # 截断每个 csv 到最大数量的分配 token
    chars_remainder = 0
    while True:
        last_char_remainder = chars_remainder
        # 不断增加上下文直到可行
        for table in csv_tables:
            for i in range(include_up_to[table], len(csv_tables_row_length[table])):
                length = csv_tables_row_length[table][i] + 1  # +1 表示换行符
                if length <= chars_remainder:  # 用完剩余的 token
                    include_up_to[table] += 1
                    chars_remainder -= length
                elif length <= max_chars[table]:  # 用完分配的 token
                    include_up_to[table] += 1
                    max_chars[table] -= length
                else:
                    break

            if max_chars[table] >= 0:  # 如果分配的 token 没有用完，将其存储在剩余 token 中
                chars_remainder += max_chars[table]
                max_chars[table] = 0

        # 截断 csv
        if chars_remainder == last_char_remainder:
            break

    data: List[str] = []
    if len(entities):
        data.extend(
            [
                "\n## Entities",
                "```csv",
                *csv_tables["entities"][: include_up_to["entities"]],
                "```",
            ]
        )
    else:
        data.append("\n#Entities: None\n")

    if len(relationships):
        data.extend(
            [
                "\n## Relationships",
                "```csv",
                *csv_tables["relationships"][: include_up_to["relationships"]],
                "```",
            ]
        )
    else:
        data.append("\n## Relationships: None\n")

    if len(chunks):
        data.extend(
            [
                "\n## Sources\n",
                *csv_tables["chunks"][: include_up_to["chunks"]],
            ]
        )
    else:
        data.append("\n## Sources: None\n")
    return "\n".join(data)


# 计算文本的长度
def text_length(text: list[int] | list[list[int]]) -> int:
    """
    Help function to get the length for the input text. Text can be either
    a list of ints (which means a single text as input), or a tuple of list of ints
    (representing several text inputs to the model).
    辅助函数，用于获取输入文本的长度。文本可以是整数列表（表示单个文本输入），或者是整数列表的元组（表示模型的多个文本输入）
    """

    if isinstance(text, dict):  # {key: value} 情况
        return len(next(iter(text.values())))
    elif not hasattr(text, "__len__"):  # 对象没有 len() 方法
        return 1
    elif len(text) == 0 or isinstance(text[0], int):  # 空字符串或整数列表
        return len(text)
    else:
        return sum([len(t) for t in text])  # 各个字符串长度之和