from Core.Graph.GraphFactory import get_graph

# __all__ 是一个特殊的变量，在 Python 模块中用于定义当使用 from module import * 语句时
# 应该导入的名称列表。也就是说，当其他代码使用 from 该模块 import * 时，
# 只有在 __all__ 列表中列出的名称会被导入。
# 这里 __all__ 列表中只包含了 "get_graph"，所以当使用 from 该模块 import * 时，
# 只会导入 get_graph 函数，而模块中其他的内容不会被导入。
__all__ = ["get_graph"]