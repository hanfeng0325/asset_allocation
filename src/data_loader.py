import pandas as pd
import numpy as np
from .utils import str2date


class AssetDataLoader:
    """资产数据加载与预处理类"""

    def __init__(self, data, data_start_date, rtn_method='simple', frequency='daily'):
        """
        初始化数据加载器

        Parameters:
        -----------
        data : DataFrame
            包含资产价格数据的DataFrame: 第一列是日期，其余列是资产以及资产对应的复权价格
        start_date : str
            起始日期
        """
        self.price_data = data
        self.data_start_date = str2date(data_start_date)
        self.rtn_method = rtn_method
        self.frequency = frequency

        self.asset_start_dates = {}
        self._prepare_returns_data()

    def _prepare_returns_data(self):
        """
        准备收益数据

        Returns:
        --------
        DataFrame : 处理后的收益率数据
        """
        print("准备收益数据...")

        # 复制数据并设置日期索引
        df = self.price_data.copy()
        df['date'] = pd.to_datetime(df.iloc[:, 0])
        df.set_index('date', inplace=True)

        # 提取价格数据
        price_data = df[df.index >= self.data_start_date]

        # 处理频率转换
        if self.frequency != 'daily':
            if self.frequency == 'weekly':
                price_data = price_data.resample('W-FRI').last()
            elif self.frequency == 'monthly':
                price_data = price_data.resample('M').last()
            print(f"频率转换后数据形状: {price_data.shape}")

        # 计算收益
        if self.rtn_method == 'log':
            price_ratio = price_data / price_data.shift(1)
            price_ratio = price_ratio.replace([0, np.inf, -np.inf], np.nan)
            returns = np.log(price_ratio)
        else:
            returns = price_data.pct_change()
            returns = returns.replace([np.inf, -np.inf], np.nan)

        print(f"计算收益率后数据形状: {returns.shape}")

        returns_cleaned = returns

        # 记录每个资产的上市日期, 第一个有return数据的日期
        for asset in returns_cleaned.columns:
            first_valid_date = returns_cleaned[asset].first_valid_index()
            if first_valid_date is not None:
                self.asset_start_dates[asset] = first_valid_date
                print(f"资产 {asset} 上市日期: {first_valid_date.date()}")

        self.returns_data = returns_cleaned
        print(f"最终收益数据形状: {returns_cleaned.shape}")
        print(f"数据期间: {returns_cleaned.index[0]} 到 {returns_cleaned.index[-1]}")
        print(f"剩余资产数量: {len(returns_cleaned.columns)}")

        return returns_cleaned

    def is_asset_available(self, asset, current_date, historical_returns=None):
        """检查资产在指定日期是否可用

        Parameters:
        -----------
        asset : str
            资产名称
        current_date : datetime
            当前日期
        historical_returns : DataFrame, optional
            历史收益率数据，如果为None则使用self.returns_data

        Returns:
        --------
        bool : 资产是否可用
        """
        if historical_returns is None:
            historical_returns = self.returns_data

        start_date = self.asset_start_dates.get(asset)
        if start_date is None or current_date < start_date:
            return False

        # 检查是否有足够的历史数据
        asset_data = historical_returns[asset].dropna()
        return len(asset_data) > 0

    def get_available_assets_at_date(self, date):
        """获取在指定日期可用的资产"""
        available_assets = []
        for asset in self.returns_data.columns:
            start_date = self.asset_start_dates.get(asset)
            if start_date is not None and date >= start_date:
                asset_data = self.returns_data.loc[:date, asset]
                if not asset_data.isna().all() and len(asset_data.dropna()) > 0:
                    available_assets.append(asset)
        return available_assets

    def get_trading_calendar(self):
        return self.price_data['date'].values
