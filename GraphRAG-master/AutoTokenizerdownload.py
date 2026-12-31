from transformers import AutoTokenizer
import os

# 设置缓存路径（需提前创建目录，如 D:\hf_cache）
# os.environ["HUGGINGFACE_HUB_CACHE"] = "D:/hf_cache"
# #tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-r1")
# # model_path = "deepseek-ai/DeepSeek-V3"
# model_path = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
# tokenizer = AutoTokenizer.from_pretrained(model_path)
# # 保存到指定路径（注意使用原始字符串 r""）
# tokenizer.save_pretrained(r"D:\Program Files (x86)\deepseek-tokenizer\r1Bylocal")
# from transformers import AutoTokenizer
#
# # 加载本地 tokenizer
# tokenizer = AutoTokenizer.from_pretrained(r"D:\Program Files (x86)\deepseek-tokenizer")
#
# # 测试分词
# text = "你好，DeepSeek！"
# tokens = tokenizer.tokenize(text)
# ids = tokenizer.convert_tokens_to_ids(tokens)
#
# print("Tokens:", tokens)
# print("Token IDs:", ids)
import sys, torch
print(sys.executable)
print(torch.__version__)
print(torch.cuda.is_available())