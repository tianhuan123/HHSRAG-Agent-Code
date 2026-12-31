from dataclasses import dataclass, asdict, field


@dataclass
class RetrieverContext:
    """
    用于表示检索器上下文的类。
    该类主要用于存储和管理与检索器相关的上下文信息，
    例如配置信息和语言模型等。
    """
    context: dict = field(default_factory=dict)
    """
    存储上下文信息的字典。
    使用 default_factory 确保每次实例化时创建一个新的空字典。
    """

    def register_context(self, key, value):
        """
        向上下文字典中注册一个键值对。
        :param key: 要注册的键，通常为字符串类型。
        :param value: 与键对应的值，可以是任意类型。
        """
        self.context[key] = value

    @property
    def as_dict(self):
        """
        将上下文以字典的形式返回。
        :return: 包含上下文信息的字典。
        """
        return self.context

    @property
    def config(self):
        """
        获取上下文中的配置信息。
        假设配置信息存储在上下文字典的 "config" 键下。
        :return: 配置信息对象。
        """
        return self.context["config"]

    @property
    def llm(self):
        """
        获取上下文中的语言模型信息。
        假设语言模型信息存储在上下文字典的 "llm" 键下。
        :return: 语言模型对象。
        """
        return self.context["llm"]

    def get(self, key, default=None):
        return self.context.get(key, default)

    def get_context(self, key, default=None):
        return self.context.get(key, default)

    def __getattr__(self, item):
        # 当访问不存在的属性时，从 context 字典里取
        if item in self.context:
            return self.context[item]
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {item!r}")