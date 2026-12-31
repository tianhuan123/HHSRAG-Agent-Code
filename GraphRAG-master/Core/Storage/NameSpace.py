import os
from typing import Optional


class Workspace:
    """
    工作空间类，用于管理和操作工作目录以及实验名称相关的功能。
    提供了创建工作空间、获取路径、为命名空间创建对象等方法。
    """

    @staticmethod
    def new(working_dir: str, exp_name: str = None) -> "Workspace":
        """
        静态方法，用于创建一个新的 Workspace 实例。
        :param working_dir: 工作目录的路径，字符串类型。
        :param exp_name: 实验名称，字符串类型，默认为 None。
        :return: 新创建的 Workspace 实例。
        """
        return Workspace(working_dir, exp_name)

    @staticmethod
    def get_path(working_dir: str, exp_name: Optional[str] = None) -> Optional[str]:
        """
        静态方法，用于获取工作空间的路径。
        :param working_dir: 工作目录的路径，字符串类型。
        :param exp_name: 实验名称，字符串类型，默认为 None。
        :return: 如果 exp_name 为 None，返回工作目录路径；否则返回工作目录和实验名称拼接后的路径。
        """
        if exp_name is None:
            return working_dir
        return os.path.join(working_dir, exp_name)

    def __init__(self, working_dir: str, exp_name: str = None):
        """
        初始化 Workspace 实例。
        :param working_dir: 工作目录的路径，字符串类型。
        :param exp_name: 实验名称，字符串类型，默认为 None。
        """
        self.working_dir: str = working_dir
        self.exp_name: str = exp_name
        if not os.path.exists(working_dir):
            os.makedirs(working_dir)

    def make_for(self, namespace: str) -> "Namespace":
        """
        根据给定的命名空间创建一个 Namespace 实例。
        :param namespace: 命名空间的名称，字符串类型。
        :return: 创建的 Namespace 实例。
        """
        return Namespace(self, namespace)

    def get_load_path(self) -> Optional[str]:
        """
        获取加载数据的路径。
        如果工作空间路径等于工作目录且该目录下没有文件，则返回 None；否则返回工作空间路径。
        :return: 加载数据的路径，字符串类型或 None。
        """
        load_path = self.get_path(self.working_dir, self.exp_name)
        if load_path == self.working_dir and len([x for x in os.scandir(load_path) if x.is_file()]) == 0:
            return None
        return load_path

    def get_save_path(self) -> str:
        """
        获取保存数据的路径。
        如果保存路径不存在，则创建该路径。
        :return: 保存数据的路径，字符串类型。
        """
        save_path = self.get_path(self.working_dir, self.exp_name)
        assert save_path is not None, "Save path cannot be None."
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        return os.path.join(save_path)


class Namespace:
    """
    命名空间类，用于管理和操作与命名空间相关的路径。
    依赖于 Workspace 实例，提供了获取加载和保存数据路径的方法。
    """

    def __init__(self, workspace: Workspace, namespace: Optional[str] = None):
        """
        初始化 Namespace 实例。
        :param workspace: 所属的 Workspace 实例。
        :param namespace: 命名空间的名称，字符串类型，默认为 None。
        """
        self.namespace = namespace
        self.workspace = workspace

    def get_load_path(self, resource_name: Optional[str] = None) -> Optional[str]:
        """
        获取加载资源的路径。
        :param resource_name: 资源名称，字符串类型，默认为 None。
        :return: 如果命名空间未设置，抛出断言错误；否则根据资源名称拼接并返回加载路径，若路径不存在则返回 None。
        """
        assert self.namespace is not None, "Namespace must be set to get resource load path."
        load_path = self.workspace.get_load_path()
        if load_path is None:
            return None
        if resource_name:
            return os.path.join(load_path, f"{self.namespace}_{resource_name}")
        return os.path.join(load_path, self.namespace)

    def get_save_path(self, resource_name: Optional[str] = None) -> str:
        """
        获取保存资源的路径。
        :param resource_name: 资源名称，字符串类型，默认为 None。
        :return: 如果命名空间未设置，抛出断言错误；否则根据资源名称拼接并返回保存路径。
        """
        assert self.namespace is not None, "Namespace must be set to get resource save path."
        if resource_name:
            return os.path.join(self.workspace.get_save_path(), f"{self.namespace}_{resource_name}")
        return os.path.join(self.workspace.get_save_path(), self.namespace)