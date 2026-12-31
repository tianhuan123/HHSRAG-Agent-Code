# 从自定义模块Core.Query.QueryFactory中导入get_query函数
# 推测Core.Query.QueryFactory模块是一个查询工厂模块，get_query函数可能用于根据不同的条件创建并返回相应的查询对象
from Core.Query.QueryFactory import get_query

# __all__ 是Python中的一个特殊变量，用于控制当使用 from 模块名 import * 语句时
# 哪些对象会被导入。这里将get_query添加到 __all__ 列表中，意味着当使用
# from 当前模块名 import * 时，只会导入get_query函数
__all__ = ["get_query"]