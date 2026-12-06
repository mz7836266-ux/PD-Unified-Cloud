"""PD Voice Lab —— 帕金森病语音测量科研原型。

对三个持续元音（/a/、/o/、/i/）、朗读、轮替运动与最长发声做客观声学测量；
V0.3.0 起这些任务在同一个采集页面完成，每项只录 1 次，并汇总为同场次特征表。
仅用于科研与辅助筛查研究，不诊断任何疾病。
"""
from .config import VERSION

__version__ = VERSION
__all__ = ["__version__"]
