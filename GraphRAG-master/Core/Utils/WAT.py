from dataclasses import dataclass, asdict
from pydantic import model_validator

@dataclass
class WATAnnotation:
    # 该类表示由WAT（可能是某种实体标注工具）标注的一个实体
    # 包含了实体标注的相关信息，如位置、准确性、标注文本以及对应的维基百科实体信息等

    def __init__(self, start, end, rho, explanation, spot, id, title):
        # 初始化方法，用于创建WATAnnotation对象
        # 参数:
        # start: 标注实体在文本中的起始字符偏移量（包含该位置）
        self.start = start
        # end: 标注实体在文本中的结束字符偏移量（不包含该位置）
        self.end = end
        # rho: 标注的准确性，用于衡量标注的可靠程度
        self.rho = rho
        # explanation: 关于标注的解释信息，可能包含实体提及概率等
        self.explanation = explanation
        # spot: 被标注的文本内容
        self.spot = spot
        # 维基百科实体信息
        # wiki_id: 维基百科实体的ID
        self.wiki_id = id
        # wiki_title: 维基百科实体的标题
        self.wiki_title = title

        # 计算spot - 实体的概率
        # 如果存在解释信息，则从解释信息中提取实体提及概率
        if self.explanation is not None:
            self.prior_prob = self.explanation['prior_explanation'][
                'entity_mention_probability']

    @property
    def as_dict(self):
        # 定义一个属性方法，将当前对象的属性转换为字典形式
        # 返回:
        # 包含当前对象所有属性的字典
        return asdict(self)