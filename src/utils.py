import os
import platform
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import warnings

warnings.filterwarnings('ignore')

# 设置显示选项
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)
pd.set_option('display.expand_frame_repr', False)
np.set_printoptions(threshold=np.inf, linewidth=np.inf)

def initialize_chinese_font():
    """初始化中文字体设置"""
    try:
        # 方法1: 使用rcParams全局设置
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        # 方法2: 获取具体字体对象
        system = platform.system()
        if system == 'Windows':
            font_path = 'C:/Windows/Fonts/simhei.ttf'
        elif system == 'Darwin':
            font_path = '/System/Library/Fonts/Arial Unicode.ttf'
        else:
            font_path = '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc'

        try:
            chinese_font = FontProperties(fname=font_path)
            print(f"成功初始化中文字体: {font_path}")
            return chinese_font
        except:
            chinese_font = FontProperties()
            print("使用默认字体")
            return chinese_font

    except Exception as e:
        print(f"字体初始化警告: {e}")
        return None

def date2str(date, fmt='%Y%m%d'):
    """
    将日期转换为字符串

    Parameters
    ----------
    date : 日期
    fmt : 需要转换成的日期格式

    Returns
    -------
    转换后的字符串
    """
    return pd.Timestamp(date).strftime(fmt)

def str2date(date):
    """
    将字符串转换为日期

    Parameters
    ----------
    date : 日期字符串

    Returns
    -------
    pd.Timestamp
    """
    return pd.Timestamp(date2str(date))

def shift_trading_days(dates, shift=0, trading_calendar=None):
    """
    在交易日序列中进行偏移（使用外部交易日历）

    Parameters:
    -----------
    dates : list or DatetimeIndex
        要偏移的日期序列
    shift : int
        偏移量：
        - 负数：向历史方向偏移（找更早的交易日）
        - 零：返回最近的交易日
        - 正数：向未来方向偏移（找更晚的交易日）
    trading_calendar : list or DatetimeIndex, optional
        标准交易日历（如果为None，则使用dates作为交易日历）

    Returns:
    --------
    DatetimeIndex : 偏移后的交易日序列
    """
    # 使用标准交易日历
    if trading_calendar is not None:
        calendar_dates = pd.DatetimeIndex(sorted(trading_calendar))
    else:
        calendar_dates = pd.DatetimeIndex(sorted(dates))

    dates = pd.DatetimeIndex(dates)

    if shift == 0:
        # 偏移量为0，找到每个日期在交易日历中最近的交易日
        shifted_dates = []
        for date in dates:
            # 找到小于等于该日期的最后一个交易日
            available_dates = calendar_dates[calendar_dates <= date]
            if len(available_dates) > 0:
                shifted_dates.append(available_dates[-1])
            else:
                # 如果没有更早的交易日，使用最早的交易日
                shifted_dates.append(calendar_dates[0])
        return pd.DatetimeIndex(shifted_dates)

    # 对于每个日期，在交易日历中找到对应的位置并进行偏移
    shifted_dates = []

    for date in dates:
        # 找到该日期在交易日历中的位置（使用小于等于该日期的最后一个交易日）
        available_dates = calendar_dates[calendar_dates <= date]
        if len(available_dates) == 0:
            # 如果没有更早的交易日，使用最早的交易日
            current_idx = 0
        else:
            current_date = available_dates[-1]
            current_idx = calendar_dates.get_loc(current_date)

        # 计算目标索引
        target_idx = current_idx + shift

        # 处理边界情况
        if target_idx < 0:
            target_idx = 0
        elif target_idx >= len(calendar_dates):
            target_idx = len(calendar_dates) - 1

        shifted_dates.append(calendar_dates[target_idx])

    return pd.DatetimeIndex(shifted_dates)

# 初始化字体
_chinese_font = initialize_chinese_font()