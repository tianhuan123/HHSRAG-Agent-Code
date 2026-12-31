import time


# 定义一个时间统计类 TimeStatistic
class TimeStatistic:
    def __init__(self):
        # 用于存储每个任务开始时间的字典，键为任务名称，值为开始时间
        self._start_time = {}
        # 用于存储每个任务执行次数的字典，键为任务名称，值为执行次数
        self._count = {}
        # 用于存储每个任务总执行时间的字典，键为任务名称，值为总时间
        self._total_time = {}
        # 用于存储每个阶段开始时间的列表
        self._stage_time = []

    def start_stage(self):
        # 记录一个新阶段的开始时间，将当前时间添加到 _stage_time 列表中
        self._stage_time.append(time.time())

    def stop_last_stage(self):
        """Stop last stage and return the time taken

        停止上一个阶段并返回该阶段所花费的时间

        Returns:
            INT : Time taken for the last stage 上一个阶段所花费的时间
        """
        # 记录当前时间，作为上一个阶段的结束时间
        self._stage_time.append(time.time())
        # 计算上一个阶段所花费的时间，即当前时间减去上一个阶段的开始时间
        inc_time = self._stage_time[-1] - self._stage_time[-2]
        return inc_time

    def start(self, name):
        # 记录指定任务的开始时间，将任务名称和当前时间存入 _start_time 字典
        self._start_time[name] = time.time()

    def end(self, name):
        # 如果任务名称存在于 _start_time 字典中，说明该任务已经开始
        if name in self._start_time:
            # 计算任务执行的时间，即当前时间减去任务的开始时间
            inc_time = time.time() - self._start_time[name]
            # 将任务的执行时间累加到总时间中，并更新任务的执行次数
            self._add_time(name, inc_time)
            # 从 _start_time 字典中删除该任务的开始时间记录
            del self._start_time[name]
        else:
            # 如果任务未开始，抛出运行时错误
            raise RuntimeError(f"TimeStatistic: {name} not started")
        # 返回任务执行的时间字符串表示
        return str(inc_time)

    def _add_time(self, name, inc_time):
        # 如果任务名称不在 _total_time 字典中，说明是第一次记录该任务的时间
        if name not in self._total_time:
            # 初始化该任务的总时间为 0，执行次数为 0
            self._total_time[name] = 0
            self._count[name] = 0
        # 将任务的执行时间累加到总时间中
        self._total_time[name] += inc_time
        # 增加任务的执行次数
        self._count[name] += 1

    def get_statistics(self, name):
        # 如果任务名称存在于 _total_time 字典中，说明有该任务的统计信息
        if name in self._total_time:
            return {
                # 任务的总执行时间
                "Total  time(s)": self._total_time[name],
                # 任务的执行次数
                "Count": self._count[name],
                # 任务的平均执行时间，即总时间除以执行次数
                "Average_time (s)": self._total_time[name] / self._count[name]
            }
        else:
            # 如果任务没有统计信息，抛出运行时错误
            raise RuntimeError(f"TimeStatistic: {name} has no statistics")