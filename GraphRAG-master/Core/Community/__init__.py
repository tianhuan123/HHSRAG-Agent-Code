#!/usr/bin/env python
# -*- coding: utf-8 -*-

from Core.Community.LeidenCommunity import (
    LeidenCommunity
)

# 导入 LeidenCommunity 类

# 这一行代码是为了避免 pre-commit 工具可能出现的错误
# 在 Python 中，如果导入了一个模块或类但没有在后续代码中使用它，
# 一些代码检查工具（如 pre-commit 配置的某些检查）可能会将其视为未使用的导入并报错。
# 这里使用 _ 变量来接收导入的 LeidenCommunity 类，虽然 _ 变量实际上不会被用到，
# 但这样做可以让代码检查工具认为该导入是被使用了的，从而避免相关错误提示。
_ = (
    LeidenCommunity
)