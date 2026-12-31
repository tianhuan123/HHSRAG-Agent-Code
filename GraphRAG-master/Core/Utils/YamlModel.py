from pathlib import Path
from typing import Dict, Optional
import yaml
from pydantic import BaseModel, model_validator

class YamlModel(BaseModel):
    """
    用于处理YAML文件的基类。
    该类提供了读取YAML文件并将其内容转换为字典的功能，同时包含一个可选的额外字段。
    """

    # 可选字段，用于存储额外的键值对，键和值的类型均为字符串
    extra_fields: Optional[Dict[str, str]] = None

    @classmethod
    def read_yaml(cls, file_path: Path, encoding: str = "utf-8") -> Dict:
        """
        读取指定路径的YAML文件，并将其内容作为字典返回。
        :param file_path: 要读取的YAML文件的路径
        :param encoding: 文件的编码格式，默认为UTF-8
        :return: 包含YAML文件内容的字典，如果文件不存在则返回空字典
        """
        # 检查文件是否存在
        if not file_path.exists():
            return {}
        # 以指定编码格式打开文件并读取内容
        with open(file_path, "r", encoding=encoding) as file:
            # 使用yaml.safe_load方法将文件内容解析为字典
            return yaml.safe_load(file)


class YamlModelWithoutDefault(YamlModel):
    """
    继承自YamlModel，该类不允许使用默认配置值。
    在进行模型验证之前，会检查配置文件中是否存在默认配置。
    """

    @model_validator(mode="before")
    @classmethod
    def check_not_default_config(cls, values):
        """
        检查配置文件中是否存在默认配置。
        如果配置值中包含字符串 "YOUR"，则认为存在默认配置，会抛出异常。
        :param values: 配置文件中的值
        :return: 经过检查后的值，如果没有默认配置则返回原输入值
        """
        # 检查值中是否包含 "YOUR" 字符串
        if any(["YOUR" in v for v in values]):
            # 如果存在默认配置，抛出值错误异常
            raise ValueError("Please set your config in config2.yaml")
        # 如果没有默认配置，返回原输入值
        return values