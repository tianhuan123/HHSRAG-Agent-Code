# 从 Core.Chunk.Separator 模块导入 chunking_by_seperators 函数
# 该函数可能用于基于分隔符对文本进行分块操作
from Core.Chunk.Separator import chunking_by_seperators
# 从 Core.Chunk.Tokensize 模块导入 chunking_by_token_size 函数
# 该函数可能用于基于token数量对文本进行分块操作
from Core.Chunk.Tokensize import chunking_by_token_size

# 创建一个列表，包含两个分块函数名
_ = ["chunking_by_seperators", "chunking_by_token_size"] 
# 注释：避免pre-commit检查报错
# 通常在代码仓库中配置了pre-commit钩子时，它会在提交代码前进行一些检查。
# 这里创建这个列表可能是因为在代码中虽然导入了这两个函数，但暂时没有在代码中直接使用它们。
# 一些pre-commit工具会检查未使用的导入，如果不进行这样的操作，可能会导致pre-commit检查报错，
# 所以通过这种方式来“标记”这些导入是有意为之的，以避免报错。