from dataclasses import dataclass, asdict

@dataclass
class TextChunk:
    def __init__(self, tokens, chunk_id: str, content: str, doc_id: str, index: int, title: str = None,):
        """
        初始化 TextChunk 类的实例。
        :param tokens: 文本块的令牌数量，整数类型。
        :param chunk_id: 文本块的唯一标识，字符串类型。
        :param content: 文本块的内容，字符串类型。
        :param doc_id: 文本块所属文档的唯一标识，字符串类型。
        :param index: 文本块在所属文档中的索引，整数类型。
        :param title: 文本块的标题，字符串类型，默认为 None。
        """
        self.tokens: int = tokens
        self.chunk_id: str = chunk_id
        self.content: str  = content
        self.doc_id: str = doc_id
        self.index: int = index
        self.title: str = title

    @property
    def as_dict(self):
        """
        将 TextChunk 实例转换为字典。
        使用 dataclasses 模块的 asdict 函数将实例的属性转换为字典形式返回。
        :return: 包含 TextChunk 实例属性的字典。
        """
        return asdict(self)