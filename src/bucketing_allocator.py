import os.path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from openpyxl.styles import Font, Alignment
import openpyxl
from .data_loader import AssetDataLoader
from .risk_evaluator import AssetRiskEvaluator
from .utils import str2date, shift_trading_days


class AssetBucketingConfig:
    """资产分组配置类"""

    def __init__(self, config_name, asset_bucketing,
                 weight_method_within_bucketing='equal_weight',
                 weight_method_between_bucketing='risk_parity',
                 lookback_window=250*5,  # 新增：回看窗口，以交易日为单位
                 **kwargs):
        """
        初始化资产分组配置

        Parameters:
        -----------
        asset_bucketing : dict
            资产分组配置，格式: {'bucket_name': ['asset1', 'asset2', ...]}
        weight_method_within_bucketing : str or dict
            组内权重分配方法，可以是统一方法或每个bucket的特定方法
        weight_method_between_bucketing : str
            组间权重分配方法
        lookback_window : int
            回看窗口期，以交易日为单位，用于权重计算
        """
        self.config_name = config_name
        self.asset_bucketing = asset_bucketing
        self.weight_method_within_bucketing = weight_method_within_bucketing
        self.weight_method_between_bucketing = weight_method_between_bucketing
        self.lookback_window = lookback_window  # 新增回看窗口配置
        self.bucket_configs = kwargs

        # 验证配置
        self._validate_config()

    def _validate_config(self):
        """验证配置参数"""
        if not isinstance(self.asset_bucketing, dict):
            raise ValueError("asset_bucketing 必须是字典类型")

        if isinstance(self.weight_method_within_bucketing, dict):
            for bucket_name in self.asset_bucketing.keys():
                if bucket_name not in self.weight_method_within_bucketing:
                    raise ValueError(f"bucket {bucket_name} 在 weight_method_within_bucketing 中未配置")
        elif not isinstance(self.weight_method_within_bucketing, str):
            raise ValueError("weight_method_within_bucketing 必须是字符串或字典")

        if not isinstance(self.weight_method_between_bucketing, str):
            raise ValueError("weight_method_between_bucketing 必须是字符串")

        if not isinstance(self.lookback_window, int) or self.lookback_window <= 0:
            raise ValueError("lookback_window 必须是正整数")


class AssetBucketingAllocator:
    """资产配置器 - 支持资产分组和多层次权重分配，包含完整的回测功能"""

    def __init__(self, risk_evaluator):
        """
        初始化资产配置器

        Parameters:
        -----------
        risk_evaluator : AssetRiskEvaluator
            风险评价器实例
        """
        self.risk_evaluator = risk_evaluator
        self.bucket_configs = {}
        self.backtest_results = None
        self.selected_assets = None
        self.cppi_calculator = CPPIParameterCalculator(risk_evaluator.data_loader)
        self.trading_calendar = self.risk_evaluator.data_loader.get_trading_calendar()

    def add_bucketing_strategy_config(self, bucket_config):
        """
        配置资产分组策略

        Parameters:
        -----------
        config_name : str
            配置名称
        bucket_config : AssetBucketingConfig
            分组配置
        """

        self.bucket_configs[bucket_config.config_name] = bucket_config
        print(f"   已配置分组策略: {bucket_config.config_name}")
        print(f"   分组数量: {len(bucket_config.asset_bucketing)}")
        print(f"   组内权重方法: {bucket_config.weight_method_within_bucketing}")
        print(f"   组间权重方法: {bucket_config.weight_method_between_bucketing}")

    def run(self, config_name, backtest_params, output_dir):
        """
        运行分组策略回测
        """
        bucket_config = self.bucket_configs[config_name]

        portfolio_name = f"bucketing_{config_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        print(f"\n开始运行分组策略回测: {portfolio_name}")
        print(f"配置: {config_name}")
        print(f"回看窗口: {bucket_config.lookback_window} 个交易日")
        print(f"回测参数: {backtest_params}")

        # 步骤1: 创建组内权重计算函数
        print("\n步骤1: 配置组内权重计算...")
        within_weight_calculator = self._calculate_within_bucket_weights(bucket_config)

        # 步骤2: 创建最终权重计算函数
        print("步骤2: 配置组间权重计算...")
        final_weight_calculator = self._calculate_between_bucket_weights(bucket_config)

        # 步骤3: 运行回测
        print("步骤3: 运行回测...")
        backtest_results = self._run_backtest(
            self.risk_evaluator.data_loader.returns_data,
            final_weight_calculator,
            start_dt=backtest_params.get('start_dt'),
            rebalance_freq=backtest_params.get('rebalance_freq', 'M'),
            transaction_cost=backtest_params.get('transaction_cost', 0.0)
        )

        self.backtest_results = backtest_results

        # 步骤4: 分析结果
        print("步骤4: 分析回测结果...")
        performance = self.analyze_backtest_results()

        # 保存结果
        excel_file = self.save_backtest_results_to_excel(backtest_results, performance, portfolio_name, output_dir)

        # 生成图表
        chart_dir = os.path.join(output_dir, portfolio_name) if output_dir else './charts'
        os.makedirs(chart_dir, exist_ok=True)
        self.plot_results(save_path=os.path.join(chart_dir, f'{portfolio_name}_charts.png'))

        print(f"回测完成: {portfolio_name}")
        print(f"Excel文件: {excel_file}")
        print(f"图表文件: {os.path.join(chart_dir, f'{portfolio_name}_charts.png')}")

        return {
            'portfolio_name': portfolio_name,
            'config_name': config_name,
            'bucket_config': bucket_config,
            'performance': performance,
            'backtest_results': backtest_results
        }

    def _calculate_within_bucket_weights(self, bucket_config):
        """
        计算组内权重

        Returns:
        --------
        function : 组内权重计算函数
        """

        def within_bucket_weight_calculator(historical_returns, opt_date):
            """动态计算组内权重"""
            within_weights = {}
            returns = historical_returns.copy()

            # 应用回看窗口
            if len(returns) > bucket_config.lookback_window:
                lookback_returns = returns.iloc[-bucket_config.lookback_window:]
            else:
                lookback_returns = returns

            for bucket_name, assets in bucket_config.asset_bucketing.items():
                # 获取组内权重方法
                if isinstance(bucket_config.weight_method_within_bucketing, dict):
                    weight_method = bucket_config.weight_method_within_bucketing[bucket_name]
                else:
                    weight_method = bucket_config.weight_method_within_bucketing

                # 获取该分组的可用资产
                available_assets = []
                for asset in assets:
                    if self.risk_evaluator.data_loader.is_asset_available(asset, opt_date, lookback_returns):
                        available_assets.append(asset)

                # 根据权重方法计算权重（使用回看窗口数据）
                weights = self.risk_evaluator.calculate_portfolio_weights(available_assets, weight_method, opt_date=opt_date)

                within_weights[bucket_name] = {
                    'assets': available_assets,
                    'weights': weights[available_assets],
                    'method': weight_method
                }

            return within_weights

        return within_bucket_weight_calculator

    def _calculate_between_bucket_weights(self, bucket_config):
        """计算组间权重"""
        between_method = bucket_config.weight_method_between_bucketing

        def final_weight_calculator(historical_returns, opt_date=None):
            """动态计算最终权重"""
            # 1. 计算组内权重
            within_weight_calculator = self._calculate_within_bucket_weights(bucket_config)
            within_weights = within_weight_calculator(historical_returns, opt_date)

            # 2. 计算每个bucket的综合收益率序列
            available_buckets = {}

            # 应用回看窗口
            if len(historical_returns) > bucket_config.lookback_window:
                lookback_returns = historical_returns.iloc[-bucket_config.lookback_window:]
            else:
                lookback_returns = historical_returns

            # 收集所有bucket的收益率数据
            all_bucket_returns = []
            bucket_names = []

            for bucket_name, bucket_info in within_weights.items():
                if not bucket_info['assets']:
                    print(f"警告: 分组 '{bucket_name}' 在日期 {opt_date} 没有可用资产")
                    continue

                # 计算bucket的加权收益率序列
                bucket_asset_returns = lookback_returns[bucket_info['assets']].copy()
                bucket_weights = bucket_info['weights']

                # 处理缺失值
                bucket_asset_returns = bucket_asset_returns.fillna(0)

                # 计算bucket的日收益率序列
                bucket_daily_returns = (bucket_asset_returns * bucket_weights).sum(axis=1)
                bucket_daily_returns.name = bucket_name
                bucket_daily_returns = bucket_daily_returns.replace([np.inf, -np.inf], np.nan).fillna(0)

                all_bucket_returns.append(bucket_daily_returns)
                bucket_names.append(bucket_name)
                available_buckets[bucket_name] = {
                    'assets': bucket_info['assets'],
                    'weights': bucket_weights
                }

            # 3. 创建分组收益率DataFrame
            bucket_returns_df = pd.concat(all_bucket_returns, axis=1)
            bucket_returns_df = bucket_returns_df.fillna(0)

            # 4. 直接创建模拟的价格数据（从100开始）
            bucket_prices_df = (1 + bucket_returns_df).cumprod() * 100

            # 4. 计算组间权重
            # 创建临时的分组收益率数据加载器
            temp_data = bucket_prices_df.reset_index().rename(columns={'index': 'date'})
            temp_data = temp_data[['date'] + bucket_names]  # 确保日期列是第一列

            temp_data_loader = AssetDataLoader(
                data=temp_data,
                data_start_date=temp_data['date'].min().strftime('%Y%m%d'),
                rtn_method='simple',
                frequency='daily'
            )

            temp_risk_evaluator = AssetRiskEvaluator(temp_data_loader)
            # temp_risk_evaluator.analyze_asset_relationships(top_n=10)

            # 使用分组收益率数据计算权重
            bucket_weights_series = temp_risk_evaluator.calculate_portfolio_weights(
                bucket_names,
                between_method,
                opt_date=opt_date,
                **self._get_method_kwargs(between_method, bucket_config)
            )
            bucket_weights = dict(zip(bucket_names, bucket_weights_series))

            # 打印组间权重信息（用于调试）
            print(f"\n组间权重计算结果 (日期: {opt_date}):")
            for bucket_name, weight in bucket_weights.items():
                print(f"  分组 '{bucket_name}': {weight:.4f}")

            # 5. 权重穿透到最终资产
            final_weights = self._calculate_final_asset_weights(
                bucket_weights, available_buckets, historical_returns.columns
            )

            # 打印最终资产权重信息
            self._print_weight_breakdown(bucket_weights, available_buckets, final_weights, opt_date)

            return final_weights

        return final_weight_calculator

    @staticmethod
    def _calculate_final_asset_weights(bucket_weights, available_buckets, all_assets):
        """将分组权重穿透到最终资产"""
        final_weights = pd.Series(0.0, index=all_assets)

        for bucket_name, bucket_weight in bucket_weights.items():
            if bucket_name in available_buckets:
                bucket_info = available_buckets[bucket_name]
                asset_weights = bucket_info['weights']

                for asset, asset_weight in asset_weights.items():
                    if asset in final_weights.index:
                        # 最终权重 = 分组权重 × 组内资产权重
                        final_weights[asset] += bucket_weight * asset_weight

        # 确保权重和为1
        if abs(final_weights.sum() - 1.0) > 1e-6 and final_weights.sum() > 0:
            final_weights = final_weights / final_weights.sum()

        return final_weights

    @staticmethod
    def _print_weight_breakdown(bucket_weights, available_buckets, final_weights, opt_date):
        """打印权重分解信息"""
        print(f"\n权重穿透分解 (日期: {opt_date}):")
        print("-" * 50)

        for bucket_name, bucket_weight in bucket_weights.items():
            if bucket_name in available_buckets:
                bucket_info = available_buckets[bucket_name]
                print(f"分组 '{bucket_name}' (权重: {bucket_weight:.4f}):")

                for asset, asset_weight in bucket_info['weights'].items():
                    print(f"  └─ {asset}: {asset_weight:.4f} × {bucket_weight:.4f} = {asset_weight*bucket_weight:.4f}")

        print(f"\n最终资产权重汇总:")
        for asset in final_weights.nlargest(10).index:  # 只显示前10个权重最大的资产
            if final_weights[asset] > 0.0001:
                print(f"  {asset}: {final_weights[asset]:.4f}")

        print(f"权重总和: {final_weights.sum():.6f}")
        print("-" * 50)

    @staticmethod
    def _get_method_kwargs(method, bucket_config):
        """
        根据方法获取对应的参数

        Parameters:
        -----------
        method : str
            权重计算方法
        bucket_config : AssetBucketingConfig
            分组配置

        Returns:
        --------
        dict : 方法对应的参数字典
        """
        kwargs = {}

        if method == 'fixed_weight':
            kwargs['fixed_weights'] = bucket_config.bucket_configs.get('fixed_bucket_weights', {})
        elif method == 'risk_parity':
            # 传递风险平价相关参数
            kwargs.update({
                'rp_method': bucket_config.bucket_configs.get('rp_method', 'erc'),
                'covariance_method': bucket_config.bucket_configs.get('covariance_method', 'full'),
                'weight_bounds': bucket_config.bucket_configs.get('weight_bounds', (0.00, 1.00))
            })
        elif method == 'min_variance':
            kwargs.update({
                'covariance_method': bucket_config.bucket_configs.get('covariance_method', 'full')
            })
        elif method == 'target_vol_rp_no_leverage':
            kwargs.update({
                'target_volatility': bucket_config.bucket_configs.get('target_volatility', 0.08),
                'rp_method': bucket_config.bucket_configs.get('rp_method', 'erc'),
                'covariance_method': bucket_config.bucket_configs.get('covariance_method', 'full'),
                'weight_bounds': bucket_config.bucket_configs.get('weight_bounds', (0.00, 1.00)),
                'adjustment_speed': bucket_config.bucket_configs.get('adjustment_speed', 0.7)
            })
        elif method == 'drawdown_control_cppi':
            kwargs.update({
                'risk_free_asset': bucket_config.bucket_configs.get('risk_free_asset'),
                'base_weight_method': bucket_config.bucket_configs.get('base_weight_method'),
                'min_multiplier': bucket_config.bucket_configs.get('min_multiplier'),
                'normal_multiplier': bucket_config.bucket_configs.get('normal_multiplier'),
                'max_multiplier': bucket_config.bucket_configs.get('max_multiplier'),
                'floor_ratio': bucket_config.bucket_configs.get('floor_ratio'),
                'lookback_drawdown': bucket_config.bucket_configs.get('lookback_drawdown'),
                'drawdown_method': bucket_config.bucket_configs.get('drawdown_method'),
                'max_drawdown_tolerance': bucket_config.bucket_configs.get('max_drawdown_tolerance'),
                # 传递固定权重参数用于基础权重计算
                'fixed_weights': bucket_config.bucket_configs.get('fixed_bucket_weights', {})
            })
        elif method == 'drawdown_control_cppi_on_fixed_risk_asset_weight':
            kwargs.update({
                'risk_free_asset': bucket_config.bucket_configs.get('risk_free_asset'),
                'base_risk_weight': bucket_config.bucket_configs.get('base_risk_weight'),
                'max_drawdown_tolerance': bucket_config.bucket_configs.get('max_drawdown_tolerance')
            })

        return kwargs

    # ==================== 回测核心功能 ====================
    def _run_backtest(self, returns, weights_func, start_dt=None, rebalance_freq='M', transaction_cost=0.0):
        """运行回测"""
        print(f"运行回测，再平衡频率: {rebalance_freq}, 交易成本: {transaction_cost:.4f}")

        portfolio_returns = []
        actual_weights = []
        turnover_rates = []

        if start_dt is not None:
            backtest_dates = returns[returns.index >= str2date(start_dt)].index
        else:
            backtest_dates = returns.index

        # 获取优化日期和调仓日期
        opt_dates = self._get_optimization_dates(backtest_dates, rebalance_freq)
        rebalance_dates = shift_trading_days(opt_dates, 1, self.trading_calendar)

        # 确保backtest_dates[0]在rebalance_dates中
        if backtest_dates[0] not in rebalance_dates:
            rebalance_dates = rebalance_dates.insert(0, backtest_dates[0])

        print(f"回测期间: {backtest_dates[0]} 到 {backtest_dates[-1]}")
        print(f"优化日期数量: {len(opt_dates)}, 调仓日期数量: {len(rebalance_dates)}")

        # 初始化变量
        prev_weights = None
        current_weights = None
        new_weights = None

        for i, date in enumerate(backtest_dates):
            # 获取当日可用资产
            available_assets = self.risk_evaluator.data_loader.get_available_assets_at_date(date)

            # ==================== i==0 特殊处理 ====================
            if i == 0:
                # 第一个交易日：初始权重全为0，收益为0
                current_weights = pd.Series(0.0, index=returns.columns)
                daily_return = 0.0

                # 第一个交易日就是调仓日，需要计算权重
                is_rebalance_date = date in rebalance_dates
                if is_rebalance_date:
                    # 使用第一个交易日之前的数据计算权重
                    opt_date = shift_trading_days([date], -1, self.trading_calendar)[0]
                    data_before_date = returns[returns.index <= opt_date]
                    new_weights = weights_func(data_before_date, opt_date=opt_date)
                    new_weights = new_weights / new_weights.sum()

                    turnover = np.abs(new_weights - current_weights).sum() / 2
                    turnover_rates.append({
                        'date': date,
                        'turnover': turnover,
                        'transaction_cost': turnover * transaction_cost
                    })

                    current_weights = new_weights.copy()

            # ==================== i>0 统一逻辑处理 ====================
            else:
                # 计算当日收益（使用前一日权重）
                daily_return = 0.0
                available_weights = prev_weights[available_assets]
                if available_weights.sum() > 0:
                    available_weights = available_weights / available_weights.sum()
                    daily_return = returns.loc[date, available_weights.index] @ available_weights

                # 判断是否为调仓日
                is_rebalance_date = date in rebalance_dates

                # 计算交易成本和换手率
                if is_rebalance_date:
                    turnover = np.abs(new_weights - current_weights).sum() / 2
                    turnover_rates.append({
                        'date': date,
                        'turnover': turnover,
                        'transaction_cost': turnover * transaction_cost
                    })
                    daily_return -= turnover * transaction_cost

                # 更新权重
                if is_rebalance_date:
                    # 调仓日：更新为目标权重
                    current_weights = new_weights.copy()
                else:
                    # 非调仓日：根据价格变化自然调整权重
                    available_weights = prev_weights[available_assets]
                    if available_weights.sum() > 0:
                        available_weights = available_weights / available_weights.sum()
                        price_changes = returns.loc[date, available_weights.index] + 1
                        new_natural_weights = available_weights * price_changes
                        new_natural_weights = new_natural_weights / new_natural_weights.sum()
                        current_weights = prev_weights.copy()
                        current_weights[available_weights.index] = new_natural_weights

                # 在优化日期计算新权重（i>0的情况）
                is_optimization_date = date in opt_dates
                if is_optimization_date:
                    # 使用包含当前日期的历史数据
                    data_before_date = returns[returns.index <= date]
                    new_weights = weights_func(data_before_date, opt_date=date)
                    new_weights = new_weights / new_weights.sum()

            # ==================== 记录结果 ====================
            portfolio_returns.append(daily_return)
            actual_weights.append(current_weights.copy())
            prev_weights = current_weights.copy()

        # ==================== 整理结果 ====================
        portfolio_returns = pd.Series(portfolio_returns, index=backtest_dates)
        actual_weights_df = pd.DataFrame(actual_weights, index=backtest_dates, columns=returns.columns)
        turnover_df = pd.DataFrame(turnover_rates).set_index('date') if turnover_rates else pd.DataFrame()

        return {
            'portfolio_returns': portfolio_returns,
            'weights': actual_weights_df,
            'turnover': turnover_df,
            'asset_returns': returns,
            'optimization_dates': opt_dates,
            'rebalance_dates': rebalance_dates
        }

    def _get_optimization_dates(self, dates, rebalance_freq):
        """获取优化日期"""
        dates = pd.to_datetime(dates)
        rebalance_dates = [dates[0]]

        if rebalance_freq == 'W':
            current_week = None
            for date in dates:
                week_key = (date.year, date.isocalendar().week)
                if week_key != current_week:
                    if current_week is not None:
                        rebalance_dates.append(prev_date)
                    current_week = week_key
                    prev_date = date
        elif rebalance_freq == 'M':
            current_month = None
            for date in dates:
                month_key = (date.year, date.month)
                if month_key != current_month:
                    if current_month is not None:
                        rebalance_dates.append(prev_date)
                    current_month = month_key
                    prev_date = date
        elif rebalance_freq == 'Q':
            current_quarter = None
            for date in dates:
                quarter_key = (date.year, (date.month - 1) // 3 + 1)
                if quarter_key != current_quarter:
                    if current_quarter is not None:
                        rebalance_dates.append(prev_date)
                    current_quarter = quarter_key
                    prev_date = date
        else:
            raise ValueError(f"不支持的再平衡频率: {rebalance_freq}")

        return pd.DatetimeIndex(sorted(set(rebalance_dates)))

    # ==================== 回测结果分析功能 ====================

    def analyze_backtest_results(self):
        """分析回测结果"""
        if self.backtest_results is None:
            raise ValueError("请先运行回测")

        print("\n步骤5: 分析回测结果...")
        results = self.backtest_results

        portfolio_returns = results['portfolio_returns']
        performance = self._calculate_performance_metrics(portfolio_returns)

        print("\n组合性能指标:")
        for key, value in performance.items():
            print(f"{key}: {value:.4f}")

        self._analyze_portfolio_turnover(results)
        return performance

    def _calculate_performance_metrics(self, portfolio_returns, benchmark_returns=None):
        """计算性能指标，包含最大回撤日期信息"""
        total_return = (1 + portfolio_returns).prod() - 1
        annual_return = portfolio_returns.mean() * 252
        volatility = portfolio_returns.std() * np.sqrt(252)
        sharpe_ratio = annual_return / volatility if volatility > 0 else 0

        # 计算最大回撤和日期
        max_drawdown, max_dd_start, max_dd_end = self._calculate_max_drawdown_with_dates(portfolio_returns)

        calmar_ratio = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0

        metrics = {
            '总收益': total_return,
            '年化收益': annual_return,
            '年化波动率': volatility,
            '夏普比率': sharpe_ratio,
            '最大回撤': max_drawdown,
            'Calmar比率': calmar_ratio
        }

        if benchmark_returns is not None:
            excess_returns = portfolio_returns - benchmark_returns
            tracking_error = excess_returns.std() * np.sqrt(252)
            information_ratio = excess_returns.mean() * np.sqrt(252) / tracking_error if tracking_error > 0 else 0
            metrics['信息比率'] = information_ratio
            metrics['跟踪误差'] = tracking_error

        return metrics

    @staticmethod
    def _calculate_max_drawdown_with_dates(returns):
        """计算最大回撤及其起始结束日期"""
        if len(returns) == 0:
            return 0, None, None

        cumulative_returns = (1 + returns).cumprod()
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max

        # 找到最大回撤（最低点）
        max_dd_idx = drawdown.idxmin()  # 这是回撤结束日期（最低点）
        max_dd_value = drawdown.min()

        if pd.isna(max_dd_idx):
            return 0, None, None

        # 找到最大回撤开始的位置（前一个高点）
        data_before_max_dd = cumulative_returns.loc[:max_dd_idx]
        if len(data_before_max_dd) > 0:
            peak_before_drawdown = data_before_max_dd.idxmax()
        else:
            peak_before_drawdown = max_dd_idx

        # 最大回撤结束日期就是达到最低点的日期（max_dd_idx）
        bottom_idx = max_dd_idx  # 明确命名为底部日期

        return max_dd_value, peak_before_drawdown, bottom_idx

    def _analyze_portfolio_turnover(self, results):
        """分析组合换手率"""
        if 'turnover' in results and not results['turnover'].empty:
            turnover_df = results['turnover']
            avg_turnover = turnover_df['turnover'].mean()
            total_transaction_cost = turnover_df['transaction_cost'].sum()
            print(f"\n换手率分析:")
            print(f"平均换手率: {avg_turnover:.4f}")
            print(f"总交易成本: {total_transaction_cost:.4f}")

    # ==================== 结果保存和可视化功能 ====================

    def save_backtest_results_to_excel(self, backtest_results, performance, portfolio_name, output_dir=None):
        """将回测结果保存到Excel文件"""
        if output_dir is None:
            output_dir = os.getcwd()

        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"backtest_results_{portfolio_name}_{timestamp}.xlsx"
        filepath = os.path.join(output_dir, filename)

        with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
            # 1. 保存性能指标（基础统计）
            self._save_annual_performance_formatted(writer, backtest_results, performance, portfolio_name)

            # 2. 保存年度收益统计（基础统计）
            self._save_yearly_performance_metrics(writer, backtest_results, portfolio_name)

            # 3. 保存综合分解分析
            self._save_comprehensive_decomposition(writer, backtest_results, portfolio_name)

            # 4. 保存收益率时间序列
            self._save_returns_time_series(writer, backtest_results)

            # 5. 保存权重数据（优化格式）
            self._save_weights_data_formatted(writer, backtest_results)

            # 6. 保存换手率数据（优化格式）
            self._save_turnover_data_formatted(writer, backtest_results)

        print(f"回测结果Excel已保存到: {filepath}")
        return filepath

    def _save_annual_performance_formatted(self, writer, backtest_results, performance, portfolio_name):
        """按照指定格式保存性能指标，删除最大回撤贡献分解"""
        # 获取最大回撤的起始日和结束日
        max_dd_value, max_dd_start, max_dd_end = self._calculate_max_drawdown_with_dates(
            backtest_results['portfolio_returns'])

        # 计算各资产在相同回测区间的性能指标
        asset_performance = self._calculate_assets_performance_same_period(backtest_results)

        # 创建性能指标表格 - 重新设计表头
        performance_data = [
            ['名称', '统计区间', '年化收益', '年化波动率', '夏普比率',
             '最大回撤', '最大回撤起始日', '最大回撤结束日', 'Calmar比率']
        ]

        # ========== 添加组合的性能数据 ==========
        portfolio_returns = backtest_results['portfolio_returns']
        start_date = portfolio_returns.index[0]
        end_date = portfolio_returns.index[-1]

        # 格式化日期显示
        def format_date(date_obj):
            if pd.isna(date_obj) or date_obj is None:
                return ''
            if isinstance(date_obj, pd.Timestamp):
                return date_obj.strftime('%Y-%m-%d')
            elif isinstance(date_obj, str):
                return date_obj.split(' ')[0] if ' ' in date_obj else date_obj
            return str(date_obj)

        portfolio_period = f"{format_date(start_date)} 至 {format_date(end_date)}"

        portfolio_row = [
            portfolio_name,
            portfolio_period,
            performance['年化收益'],
            performance['年化波动率'],
            performance['夏普比率'],
            performance['最大回撤'],
            format_date(max_dd_start),
            format_date(max_dd_end),
            performance['Calmar比率']
        ]
        performance_data.append(portfolio_row)

        # ========== 添加各资产的性能数据 ==========
        all_assets = list(asset_performance.keys())

        for asset in all_assets:
            if asset in asset_performance:
                asset_perf = asset_performance[asset]

                if '起始日期' in asset_perf and '结束日期' in asset_perf:
                    asset_start_date = asset_perf['起始日期']
                    asset_end_date = asset_perf['结束日期']
                    asset_period = f"{format_date(asset_start_date)} 至 {format_date(asset_end_date)}"
                else:
                    asset_period = portfolio_period

                asset_max_dd_start = asset_perf.get('最大回撤起始日', '')
                asset_max_dd_end = asset_perf.get('最大回撤结束日', '')

                performance_data.append([
                    asset,
                    asset_period,
                    asset_perf['年化收益'] if not pd.isna(asset_perf['年化收益']) else 0,
                    asset_perf['年化波动率'] if not pd.isna(asset_perf['年化波动率']) else 0,
                    asset_perf['夏普比率'] if not pd.isna(asset_perf['夏普比率']) else 0,
                    asset_perf['最大回撤'] if not pd.isna(asset_perf['最大回撤']) else 0,
                    format_date(asset_max_dd_start),
                    format_date(asset_max_dd_end),
                    asset_perf['Calmar比率'] if not pd.isna(asset_perf['Calmar比率']) else 0
                ])

        # 写入Excel（删除最大回撤贡献分解部分）
        temp_df = pd.DataFrame(performance_data)
        temp_df.to_excel(writer, sheet_name='收益统计', index=False, header=False)

        # 获取worksheet进行格式设置
        workbook = writer.book
        worksheet = writer.sheets['收益统计']

        # 设置所有单元格居中对齐
        for row in range(1, len(performance_data) + 1):
            for col in range(1, len(performance_data[0]) + 1):
                cell = worksheet.cell(row=row, column=col)
                cell.alignment = Alignment(horizontal='center', vertical='center')

        # 设置标题行格式
        header_font = Font(bold=True)
        for col in range(1, len(performance_data[0]) + 1):
            cell = worksheet.cell(row=1, column=col)
            cell.font = header_font

        # 设置组合名称行格式
        name_font = Font(bold=True, color="FF0000")  # 红色加粗突出显示组合名称
        for col in range(1, len(performance_data[0]) + 1):
            cell = worksheet.cell(row=2, column=col)
            if col == 1:  # 组合名称单元格
                cell.font = name_font

        # 设置资产行格式
        asset_font = Font(bold=True)
        for row in range(3, len(performance_data) + 1):
            cell = worksheet.cell(row=row, column=1)
            cell.font = asset_font

        # 设置数值格式
        for row in range(2, len(performance_data) + 1):
            for col in range(1, len(performance_data[0]) + 1):
                cell = worksheet.cell(row=row, column=col)

                # 年化收益 (C列)
                if col == 3 and isinstance(cell.value, (int, float)) and cell.value != 0:
                    cell.number_format = '0.00%'
                    # 确保值是小数形式
                    if abs(cell.value) > 1:  # 如果值大于1，可能是未转换的
                        cell.value = cell.value / 100 if cell.value > 1 else cell.value

                # 年化波动率 (D列)
                elif col == 4 and isinstance(cell.value, (int, float)) and cell.value != 0:
                    cell.number_format = '0.00%'

                # 夏普比率 (E列)
                elif col == 5 and isinstance(cell.value, (int, float)) and cell.value != 0:
                    cell.number_format = '0.00'

                # 最大回撤 (F列)
                elif col == 6 and isinstance(cell.value, (int, float)) and cell.value != 0:
                    cell.number_format = '0.00%'
                    # 确保负号保留
                    if cell.value > 0:
                        cell.value = -cell.value

                # Calmar比率 (I列)
                elif col == 9 and isinstance(cell.value, (int, float)) and cell.value != 0:
                    cell.number_format = '0.00'

                # 统计区间列 (B列) - 设置为文本格式
                elif col == 2 and cell.value:
                    cell.number_format = '@'  # 文本格式

                # 日期列 (G列和H列) - 确保是文本格式
                elif col in [7, 8] and cell.value:
                    cell.number_format = '@'  # 文本格式

        # 调整列宽以适应内容
        worksheet.column_dimensions['A'].width = 20  # 名称列
        worksheet.column_dimensions['B'].width = 25  # 统计区间列
        worksheet.column_dimensions['C'].width = 12  # 年化收益
        worksheet.column_dimensions['D'].width = 12  # 年化波动率
        worksheet.column_dimensions['E'].width = 12  # 夏普比率
        worksheet.column_dimensions['F'].width = 12  # 最大回撤
        worksheet.column_dimensions['G'].width = 15  # 最大回撤起始日
        worksheet.column_dimensions['H'].width = 15  # 最大回撤结束日
        worksheet.column_dimensions['I'].width = 12  # Calmar比率

    def _save_yearly_performance_metrics(self, writer, backtest_results, portfolio_name):
        """保存年度性能指标，按资产组织统计"""
        portfolio_returns = backtest_results['portfolio_returns']
        asset_returns = backtest_results['asset_returns']

        # 获取组合中实际使用的资产（从权重数据中获取）
        weights_df = backtest_results['weights']
        used_assets = weights_df.columns[weights_df.sum() > 0].tolist()

        # 收集所有年度数据
        all_years_data = []

        # 获取所有年份
        all_years = sorted(portfolio_returns.index.year.unique())

        # ========== 组合的年度统计 ==========
        portfolio_yearly_data = []
        for year in all_years:
            year_returns = portfolio_returns[portfolio_returns.index.year == year]
            if len(year_returns) > 0:
                data = self._calculate_yearly_metrics(year_returns, portfolio_name, year)
                if data:
                    portfolio_yearly_data.append(data)

        # 添加组合的所有年度数据
        all_years_data.extend(portfolio_yearly_data)

        # 添加空白行分隔组合和资产
        all_years_data.append(self._create_empty_row())

        # ========== 各资产的年度统计（只包含组合中使用的资产） ==========
        for asset in used_assets:
            if asset in asset_returns.columns:
                asset_yearly_data = []
                for year in all_years:
                    # 获取该资产在该年度的收益率数据
                    asset_year_returns = asset_returns[asset][asset_returns.index.year == year].dropna()
                    if len(asset_year_returns) > 0:
                        data = self._calculate_yearly_metrics(asset_year_returns, asset, year)
                        if data:
                            asset_yearly_data.append(data)

                # 添加该资产的所有年度数据
                all_years_data.extend(asset_yearly_data)

                # 添加空白行分隔不同资产
                all_years_data.append(self._create_empty_row())

        # 转换为DataFrame
        yearly_df = pd.DataFrame(all_years_data)

        # 格式化输出
        if not yearly_df.empty:
            formatted_yearly_df = pd.DataFrame({
                '名称': yearly_df['名称'],
                '年度': yearly_df['年度'],
                '年化收益': yearly_df['年化收益'].apply(lambda x: f"{x:.2%}" if x != '' and not pd.isna(x) else ''),
                '年化波动率': yearly_df['年化波动率'].apply(lambda x: f"{x:.2%}" if x != '' and not pd.isna(x) else ''),
                '夏普比率': yearly_df['夏普比率'].apply(lambda x: f"{x:.2f}" if x != '' and not pd.isna(x) else ''),
                '最大回撤': yearly_df['最大回撤'].apply(lambda x: f"{x:.2%}" if x != '' and not pd.isna(x) else ''),
                '最大回撤起始日': yearly_df['最大回撤起始日'].apply(
                    lambda x: x.strftime('%Y-%m-%d') if x and not pd.isna(x) and x != '' else ''),
                '最大回撤结束日': yearly_df['最大回撤结束日'].apply(
                    lambda x: x.strftime('%Y-%m-%d') if x and not pd.isna(x) and x != '' else ''),
                'Calmar比率': yearly_df['Calmar比率'].apply(lambda x: f"{x:.2f}" if x != '' and not pd.isna(x) else '')
            })
            formatted_yearly_df.to_excel(writer, sheet_name='收益统计-年', index=False)
        else:
            # 如果没有数据，创建空表
            empty_df = pd.DataFrame(
                columns=['名称', '年度', '年化收益', '年化波动率', '夏普比率', '最大回撤', '最大回撤起始日',
                         '最大回撤结束日', 'Calmar比率'])
            empty_df.to_excel(writer, sheet_name='收益统计-年', index=False)

    def _save_comprehensive_decomposition(self, writer, backtest_results, portfolio_name):
        """保存综合的收益、风险、回撤分解分析 - 按分析类型聚合"""
        portfolio_returns = backtest_results['portfolio_returns']
        weights_df = backtest_results['weights']

        # 获取组合中实际使用的资产
        used_assets = weights_df.columns[weights_df.sum() > 0].tolist()
        all_years = sorted(portfolio_returns.index.year.unique())

        decomposition_data = []

        # ========== 第一部分：收益分解聚合 ==========
        decomposition_data.append(['收益分解汇总', '', '', '', '', '', ''])
        decomposition_data.append(['期间', '资产', '收益贡献', '贡献比例', '平均权重', '自身总收益', '等效收益率'])

        # 1. 整体期间收益分解
        print("计算整体收益分解...")
        return_decomp = self._calculate_return_decomposition(backtest_results, used_assets)

        for asset in used_assets:
            if asset in return_decomp and asset != '组合':
                info = return_decomp[asset]
                decomposition_data.append([
                    '整体期间',
                    asset,
                    info['contribution'],
                    info['proportion'],
                    info['avg_weight'],
                    info['self_return'],
                    info['effective_return']
                ])

        decomposition_data.append(['整体期间', '组合总收益',
                                   return_decomp['组合']['contribution'], '', '', '', ''])
        decomposition_data.append([])  # 空行分隔

        # 2. 各年度收益分解
        for year in all_years:
            year_returns = portfolio_returns[portfolio_returns.index.year == year]
            if len(year_returns) > 10:  # 至少10个交易日
                print(f"计算 {year} 年收益分解...")
                year_return_decomp = self._calculate_return_decomposition(backtest_results, used_assets, year=year)

                for asset in used_assets:
                    if asset in year_return_decomp and asset != '组合':
                        info = year_return_decomp[asset]
                        decomposition_data.append([
                            f'{year}年',
                            asset,
                            info['contribution'],
                            info['proportion'],
                            info['avg_weight'],
                            info['self_return'],
                            info['effective_return']
                        ])

                decomposition_data.append([f'{year}年', '年总收益',
                                           year_return_decomp['组合']['contribution'], '', '', '', ''])
                decomposition_data.append([])  # 空行分隔

        decomposition_data.append([])  # 大空行分隔下一个分析类型

        # ========== 第二部分：风险分解聚合 ==========
        decomposition_data.append(['风险分解汇总', '', '', '', '', '', ''])
        decomposition_data.append(['期间', '资产', '风险贡献', '贡献比例', '平均权重', '边际风险贡献', '自身波动率'])

        # 1. 整体期间风险分解
        print("计算整体风险分解...")
        risk_decomp = self._calculate_risk_decomposition(backtest_results, used_assets)

        for asset in used_assets:
            if asset in risk_decomp and asset != '组合':
                info = risk_decomp[asset]
                decomposition_data.append([
                    '整体期间',
                    asset,
                    info['contribution'],
                    info['proportion'],
                    info['avg_weight'],
                    info['marginal_contribution'],
                    info['volatility']
                ])

        decomposition_data.append(['整体期间', '组合波动率',
                                   risk_decomp['组合']['contribution'], '', '', '', ''])
        decomposition_data.append([])  # 空行分隔

        # 2. 各年度风险分解
        for year in all_years:
            year_returns = portfolio_returns[portfolio_returns.index.year == year]
            if len(year_returns) > 10:
                print(f"计算 {year} 年风险分解...")
                year_risk_decomp = self._calculate_risk_decomposition(backtest_results, used_assets, year=year)

                for asset in used_assets:
                    if asset in year_risk_decomp and asset != '组合':
                        info = year_risk_decomp[asset]
                        decomposition_data.append([
                            f'{year}年',
                            asset,
                            info['contribution'],
                            info['proportion'],
                            info['avg_weight'],
                            info['marginal_contribution'],
                            info['volatility']
                        ])

                decomposition_data.append([f'{year}年', '年波动率',
                                           year_risk_decomp['组合']['contribution'], '', '', '', ''])
                decomposition_data.append([])  # 空行分隔

        decomposition_data.append([])  # 大空行分隔下一个分析类型

        # ========== 第三部分：回撤分解聚合 ==========
        decomposition_data.append(['回撤分解汇总', '', '', '', '', '', ''])
        decomposition_data.append(['期间', '资产', '回撤贡献', '贡献比例', '平均权重', '期间收益率', ''])

        # 1. 整体期间回撤分解
        print("计算整体回撤分解...")
        max_dd_value, max_dd_start, max_dd_end = self._calculate_max_drawdown_with_dates(portfolio_returns)
        drawdown_decomp = self._calculate_drawdown_contribution(backtest_results, max_dd_start, max_dd_end)

        for asset in used_assets:
            if asset in drawdown_decomp and asset != '组合':
                info = drawdown_decomp[asset]
                decomposition_data.append([
                    '整体期间',
                    asset,
                    info['contribution'],
                    info['proportion'],
                    info['avg_weight'],
                    info['period_return'],
                    ''
                ])

        decomposition_data.append(['整体期间', '组合最大回撤',
                                   drawdown_decomp['组合']['contribution'], '', '', '', ''])
        decomposition_data.append([])  # 空行分隔

        # 2. 各年度回撤分解（只显示有显著回撤的年份）
        for year in all_years:
            year_returns = portfolio_returns[portfolio_returns.index.year == year]
            if len(year_returns) > 10:
                yearly_max_drawdown, max_dd_start, max_dd_end = self._calculate_max_drawdown_with_dates(year_returns)
                if yearly_max_drawdown < -0.001:  # 只有显著回撤才显示
                    print(f"计算 {year} 年回撤分解...")
                    yearly_dd_decomp = self._calculate_drawdown_contribution(backtest_results, max_dd_start, max_dd_end)

                    for asset in used_assets:
                        if asset in yearly_dd_decomp and asset != '组合':
                            info = yearly_dd_decomp[asset]
                            decomposition_data.append([
                                f'{year}年',
                                asset,
                                info['contribution'],
                                info['proportion'],
                                info['avg_weight'],
                                info['period_return'],
                                ''
                            ])

                    decomposition_data.append([f'{year}年', '年最大回撤',
                                               yearly_dd_decomp['组合']['contribution'], '', '', '', ''])
                    decomposition_data.append([])  # 空行分隔

        # 写入Excel
        decomp_df = pd.DataFrame(decomposition_data)
        decomp_df.to_excel(writer, sheet_name='收益风险回撤分解', index=False, header=False)

        # 格式设置（保持你原有的格式设置逻辑）
        self._format_decomposition_sheet(writer, decomposition_data)

    def _format_decomposition_sheet(self, writer, decomposition_data):
        """设置收益风险回撤分解工作表的格式"""
        workbook = writer.book
        worksheet = writer.sheets['收益风险回撤分解']

        # 设置所有单元格居中对齐
        for row in range(1, len(decomposition_data) + 1):
            for col in range(1, len(decomposition_data[0]) + 1):
                cell = worksheet.cell(row=row, column=col)
                cell.alignment = Alignment(horizontal='center', vertical='center')

        # 设置标题行格式
        header_font = Font(bold=True)

        # 识别标题行（包含"收益分解汇总"、"风险分解汇总"、"回撤分解汇总"的行）
        for row in range(1, len(decomposition_data) + 1):
            cell_value = worksheet.cell(row=row, column=1).value
            if cell_value and any(
                    keyword in str(cell_value) for keyword in ['收益分解汇总', '风险分解汇总', '回撤分解汇总']):
                # 设置汇总标题行格式
                for col in range(1, len(decomposition_data[0]) + 1):
                    cell = worksheet.cell(row=row, column=col)
                    cell.font = Font(bold=True, size=12)

            elif cell_value and cell_value in ['期间', '资产', '收益贡献', '贡献比例', '平均权重', '自身总收益',
                                               '等效收益率',
                                               '风险贡献', '边际风险贡献', '自身波动率', '回撤贡献', '期间收益率']:
                # 设置列标题行格式
                for col in range(1, len(decomposition_data[0]) + 1):
                    cell = worksheet.cell(row=row, column=col)
                    cell.font = header_font

        # 设置数值格式 - 将所有数值列都设置为百分比格式
        for row in range(2, len(decomposition_data) + 1):  # 从第2行开始（跳过标题）
            for col in range(3, len(decomposition_data[0]) + 1):  # 从第3列开始（跳过期间和资产列）
                cell = worksheet.cell(row=row, column=col)

                if isinstance(cell.value, (int, float)) and cell.value != 0:
                    # 所有数值都设置为百分比格式，保留2位小数
                    cell.number_format = '0.00%'
                    # 确保值是小数形式
                    if abs(cell.value) > 1 and cell.value != 1.0:
                        cell.value = cell.value / 100 if cell.value > 1 else cell.value

        # 调整列宽
        for col in range(1, len(decomposition_data[0]) + 1):
            col_letter = openpyxl.utils.get_column_letter(col)
            worksheet.column_dimensions[col_letter].width = 15

        # 特别设置第一列（期间）和第二列（资产）的宽度
        worksheet.column_dimensions['A'].width = 12  # 期间列
        worksheet.column_dimensions['B'].width = 20  # 资产列

    def _save_weights_data_formatted(self, writer, backtest_results):
        """保存权重数据，删除不在组合中的资产，格式化为百分比"""
        weights_df = backtest_results['weights']

        # 删除权重始终为0的资产（不在组合中的资产）
        used_assets = weights_df.columns[weights_df.sum() > 0].tolist()
        weights_used = weights_df[used_assets]

        # 重置索引并重命名日期列
        weights_formatted = weights_used.reset_index()
        weights_formatted.rename(columns={'index': '日期'}, inplace=True)

        # 写入Excel
        weights_formatted.to_excel(writer, sheet_name='权重数据', index=False)

        # 获取worksheet进行格式设置
        workbook = writer.book
        worksheet = writer.sheets['权重数据']

        # 设置格式
        for row in range(1, len(weights_formatted) + 2):  # +2 包括标题行
            for col in range(1, len(weights_formatted.columns) + 1):
                cell = worksheet.cell(row=row, column=col)

                # 第一列（日期列）设置为短日期格式
                if col == 1 and row > 1:  # 跳过标题行
                    if cell.value:
                        try:
                            # 确保日期格式正确
                            if isinstance(cell.value, (pd.Timestamp, datetime)):
                                cell.number_format = 'YYYY-MM-DD'
                            else:
                                # 如果是字符串，尝试转换为日期
                                cell.number_format = 'YYYY-MM-DD'
                        except:
                            pass

                # 其他列（权重数据）设置为百分比格式
                elif col > 1 and row > 1:
                    if isinstance(cell.value, (int, float)):
                        cell.number_format = '0.00%'
                        # 确保值是小数形式
                        if abs(cell.value) > 1 and cell.value != 1.0:
                            cell.value = cell.value / 100 if cell.value > 1 else cell.value

        # 设置标题行格式
        header_font = Font(bold=True)
        for col in range(1, len(weights_formatted.columns) + 1):
            cell = worksheet.cell(row=1, column=col)
            cell.font = header_font
            cell.alignment = Alignment(horizontal='center', vertical='center')

        # 调整列宽
        for col in range(1, len(weights_formatted.columns) + 1):
            col_letter = openpyxl.utils.get_column_letter(col)
            if col == 1:
                worksheet.column_dimensions[col_letter].width = 12  # 日期列
            else:
                worksheet.column_dimensions[col_letter].width = 10  # 权重列

    def _save_turnover_data_formatted(self, writer, backtest_results):
        """保存换手率数据，日期短格式，数据百分比格式"""
        if 'turnover' in backtest_results and not backtest_results['turnover'].empty:
            turnover_df = backtest_results['turnover'].reset_index()
            turnover_df.rename(columns={'index': '日期'}, inplace=True)

            # 写入Excel
            turnover_df.to_excel(writer, sheet_name='换手率', index=False)

            # 获取worksheet进行格式设置
            workbook = writer.book
            worksheet = writer.sheets['换手率']

            # 设置格式
            for row in range(1, len(turnover_df) + 2):  # +2 包括标题行
                for col in range(1, len(turnover_df.columns) + 1):
                    cell = worksheet.cell(row=row, column=col)

                    # 第一列（日期列）设置为短日期格式
                    if col == 1 and row > 1:  # 跳过标题行
                        if cell.value:
                            try:
                                # 确保日期格式正确
                                if isinstance(cell.value, (pd.Timestamp, datetime)):
                                    cell.number_format = 'YYYY-MM-DD'
                                else:
                                    # 如果是字符串，尝试转换为日期
                                    cell.number_format = 'YYYY-MM-DD'
                            except:
                                pass

                    # 其他列（换手率和交易成本）设置为百分比格式
                    elif col > 1 and row > 1:
                        if isinstance(cell.value, (int, float)):
                            cell.number_format = '0.00%'
                            # 确保值是小数形式
                            if abs(cell.value) > 1 and cell.value != 1.0:
                                cell.value = cell.value / 100 if cell.value > 1 else cell.value

            # 设置标题行格式
            header_font = Font(bold=True)
            for col in range(1, len(turnover_df.columns) + 1):
                cell = worksheet.cell(row=1, column=col)
                cell.font = header_font
                cell.alignment = Alignment(horizontal='center', vertical='center')

            # 调整列宽
            for col in range(1, len(turnover_df.columns) + 1):
                col_letter = openpyxl.utils.get_column_letter(col)
                if col == 1:
                    worksheet.column_dimensions[col_letter].width = 12  # 日期列
                else:
                    worksheet.column_dimensions[col_letter].width = 15  # 数据列

    def _calculate_yearly_metrics(self, returns, name, year):
        """计算年度性能指标"""
        if len(returns) == 0:
            return None

        # 计算交易日天数
        trading_days = len(returns)
        is_full_year = trading_days >= 240  # 假设满一年至少有240个交易日

        # 年度点对点收益
        yearly_return = (1 + returns).prod() - 1

        # 如果不满一年，进行年化处理
        if not is_full_year:
            yearly_return = (1 + yearly_return) ** (252 / trading_days) - 1

        # 年度波动率（始终年化）
        yearly_volatility = returns.std() * np.sqrt(252)

        # 年度夏普比率
        yearly_sharpe = yearly_return / yearly_volatility if yearly_volatility > 0 else 0

        # 年度最大回撤和日期
        yearly_max_drawdown, max_dd_start, max_dd_end = self._calculate_max_drawdown_with_dates(returns)

        # Calmar比率
        yearly_calmar = yearly_return / abs(yearly_max_drawdown) if yearly_max_drawdown != 0 else 0

        return {
            '名称': name,
            '年度': year,
            '年化收益': yearly_return,
            '年化波动率': yearly_volatility,
            '夏普比率': yearly_sharpe,
            '最大回撤': yearly_max_drawdown,
            '最大回撤起始日': max_dd_start,
            '最大回撤结束日': max_dd_end,
            'Calmar比率': yearly_calmar,
            '交易日数': trading_days,
            '是否满年': '是' if is_full_year else '否'
        }

    def _create_empty_row(self):
        """创建空行"""
        return {
            '名称': '',
            '年度': '',
            '年化收益': '',
            '年化波动率': '',
            '夏普比率': '',
            '最大回撤': '',
            '最大回撤起始日': '',
            '最大回撤结束日': '',
            'Calmar比率': '',
            '交易日数': '',
            '是否满年': ''
        }

    def _save_returns_time_series(self, writer, backtest_results):
        """保存收益率时间序列，按新结构组织列，调整格式"""
        portfolio_returns = backtest_results['portfolio_returns']
        asset_returns = backtest_results['asset_returns']
        weights_df = backtest_results['weights']

        # 获取组合中实际使用的资产
        used_assets = weights_df.columns[weights_df.sum() > 0].tolist()
        print(f"Tab3使用的资产: {used_assets}")

        # 使用组合收益率的索引作为基准索引
        base_index = portfolio_returns.index

        # 创建基础数据框
        returns_data = {'日期': base_index}

        # ========== 单期收益块 ==========
        for asset in used_assets:
            if asset in asset_returns.columns:
                asset_ret = asset_returns[asset].reindex(base_index)
                returns_data[f'{asset}日收益率'] = asset_ret.values
            else:
                # 填充NaN而不是0，保持空白
                returns_data[f'{asset}日收益率'] = np.full(len(base_index), np.nan)

        # 组合日收益率放在单期收益块的最后
        returns_data['组合日收益率'] = portfolio_returns.values

        # ========== 累计收益块 ==========
        for asset in used_assets:
            if asset in asset_returns.columns:
                asset_ret = asset_returns[asset].reindex(base_index).fillna(0)
                cumulative_asset_returns = (1 + asset_ret).cumprod() - 1
                returns_data[f'{asset}累计收益率'] = cumulative_asset_returns.values
            else:
                returns_data[f'{asset}累计收益率'] = np.full(len(base_index), np.nan)

        # 组合累计收益率放在累计收益块的最后
        cumulative_portfolio_returns = (1 + portfolio_returns).cumprod() - 1
        returns_data['组合累计收益率'] = cumulative_portfolio_returns.values

        # ========== 2.1 组合累计收益率分解块 ==========
        print("计算组合累计收益率分解...")
        cumulative_return_decomp = self._calculate_return_decomposition(
            backtest_results, used_assets, return_type='cumulative'
        )

        if cumulative_return_decomp is not None and not cumulative_return_decomp.empty:
            cumulative_return_decomp = cumulative_return_decomp.reindex(base_index)
            for asset in used_assets:
                if asset in cumulative_return_decomp.columns:
                    returns_data[f'{asset}累计收益贡献'] = cumulative_return_decomp[asset].values
                else:
                    returns_data[f'{asset}累计收益贡献'] = np.full(len(base_index), np.nan)

            returns_data['累计收益贡献验证'] = cumulative_return_decomp.sum(axis=1).values
        else:
            for asset in used_assets:
                returns_data[f'{asset}累计收益贡献'] = np.full(len(base_index), np.nan)
            returns_data['累计收益贡献验证'] = np.full(len(base_index), np.nan)

        # ========== 波动率块 ==========
        print("计算滚动波动率...")
        rolling_window = min(252, len(portfolio_returns))

        # 各资产年化波动率
        for asset in used_assets:
            if asset in asset_returns.columns:
                asset_ret_aligned = asset_returns[asset].reindex(base_index)
                asset_vol = asset_ret_aligned.rolling(window=rolling_window, min_periods=60).std() * np.sqrt(252)
                # 将前rolling_window-1个数据点设为NaN，保持空白
                asset_vol_values = asset_vol.values
                asset_vol_values[:rolling_window - 1] = np.nan
                returns_data[f'{asset}年化波动率'] = asset_vol_values
            else:
                returns_data[f'{asset}年化波动率'] = np.full(len(base_index), np.nan)

        # 组合年化波动率
        portfolio_vol = portfolio_returns.rolling(window=rolling_window, min_periods=60).std() * np.sqrt(252)
        portfolio_vol_values = portfolio_vol.values
        portfolio_vol_values[:rolling_window - 1] = np.nan
        returns_data['组合年化波动率'] = portfolio_vol_values

        # ========== 2.2 组合波动率分解块 ==========
        print("计算组合波动率分解...")
        volatility_decomp = self._calculate_risk_decomposition(
            backtest_results, used_assets, output_type='time_series'
        )

        if volatility_decomp is not None and not volatility_decomp.empty:
            volatility_decomp = volatility_decomp.reindex(base_index)
            # 将前rolling_window-1个数据点设为NaN，保持空白
            volatility_decomp.iloc[:rolling_window - 1] = np.nan

            for asset in used_assets:
                if asset in volatility_decomp.columns:
                    returns_data[f'{asset}波动率贡献'] = volatility_decomp[asset].values
                else:
                    returns_data[f'{asset}波动率贡献'] = np.full(len(base_index), np.nan)

            volatility_contrib_validation = volatility_decomp.sum(axis=1).values
            volatility_contrib_validation[:rolling_window - 1] = np.nan
            returns_data['波动率贡献验证'] = volatility_contrib_validation
        else:
            for asset in used_assets:
                returns_data[f'{asset}波动率贡献'] = np.full(len(base_index), np.nan)
            returns_data['波动率贡献验证'] = np.full(len(base_index), np.nan)

        # ========== 动态回撤块 ==========
        for asset in used_assets:
            if asset in asset_returns.columns:
                asset_ret = asset_returns[asset].reindex(base_index).fillna(0)
                asset_cumulative = (1 + asset_ret).cumprod()
                asset_running_max = asset_cumulative.expanding().max()
                asset_drawdown = (asset_cumulative - asset_running_max) / asset_running_max
                returns_data[f'{asset}动态回撤'] = asset_drawdown.values
            else:
                returns_data[f'{asset}动态回撤'] = np.full(len(base_index), np.nan)

        # 计算组合动态回撤
        portfolio_cumulative = (1 + portfolio_returns).cumprod()
        portfolio_running_max = portfolio_cumulative.expanding().max()
        portfolio_drawdown = (portfolio_cumulative - portfolio_running_max) / portfolio_running_max
        returns_data['组合动态回撤'] = portfolio_drawdown.values

        # ========== 组合回撤贡献拆分块 ==========
        dd_contribution_data = self._calculate_daily_drawdown_contribution(backtest_results, used_assets)
        if dd_contribution_data is not None and not dd_contribution_data.empty:
            dd_contribution_data = dd_contribution_data.reindex(base_index)
            for asset in used_assets:
                if asset in dd_contribution_data.columns:
                    returns_data[f'{asset}回撤贡献'] = dd_contribution_data[asset].values
                else:
                    returns_data[f'{asset}回撤贡献'] = np.full(len(base_index), np.nan)
        else:
            for asset in used_assets:
                returns_data[f'{asset}回撤贡献'] = np.full(len(base_index), np.nan)

        # 验证所有数组长度一致
        array_lengths = {key: len(value) for key, value in returns_data.items()}
        print(f"数组长度检查: {array_lengths}")

        # 创建DataFrame并写入Excel
        returns_df = pd.DataFrame(returns_data)
        returns_df.to_excel(writer, sheet_name='收益风险回撤时间序列', index=False)

        # 格式设置
        self._format_returns_time_series_sheet(writer, returns_df)

    def _format_returns_time_series_sheet(self, writer, returns_df):
        """设置收益率时间序列工作表的格式"""
        workbook = writer.book
        worksheet = writer.sheets['收益风险回撤时间序列']

        # 设置列格式
        for col_idx, column_name in enumerate(returns_df.columns, 1):
            col_letter = openpyxl.utils.get_column_letter(col_idx)

            # 日期列特殊处理
            if column_name == '日期':
                # 设置日期格式
                for row in range(2, len(returns_df) + 2):  # 从第2行开始（跳过标题）
                    cell = worksheet.cell(row=row, column=col_idx)
                    if cell.value:
                        cell.number_format = 'YYYY-MM-DD'
            else:
                # 设置百分比格式（保留2位小数）
                for row in range(2, len(returns_df) + 2):
                    cell = worksheet.cell(row=row, column=col_idx)
                    if cell.value is not None and isinstance(cell.value, (int, float)):
                        # 检查是否为NaN，如果是则清除单元格内容
                        if pd.isna(cell.value):
                            cell.value = None  # 设置为None，Excel会显示为空白
                        else:
                            cell.number_format = '0.00%'

        # 调整列宽以适应内容
        for col_idx, column_name in enumerate(returns_df.columns, 1):
            max_length = 0
            col_letter = openpyxl.utils.get_column_letter(col_idx)

            # 检查标题长度
            max_length = max(max_length, len(str(column_name)))

            # 检查数据长度（只检查前100行避免性能问题）
            for row in range(2, min(102, len(returns_df) + 2)):
                cell = worksheet.cell(row=row, column=col_idx)
                if cell.value is not None and not pd.isna(cell.value):
                    if isinstance(cell.value, (int, float)):
                        # 百分比格式显示的长度
                        cell_length = len(f"{cell.value:.2%}")
                    else:
                        cell_length = len(str(cell.value))
                    max_length = max(max_length, cell_length)

            # 设置列宽（稍微宽一点）
            worksheet.column_dimensions[col_letter].width = min(max_length + 2, 50)

    def _calculate_daily_drawdown_contribution(self, backtest_results, used_assets):
        """计算每日的组合回撤贡献 - 简化准确版"""
        portfolio_returns = backtest_results['portfolio_returns']
        asset_returns = backtest_results['asset_returns']
        weights_df = backtest_results['weights']

        # 计算组合动态回撤
        portfolio_cumulative = (1 + portfolio_returns).cumprod()
        portfolio_running_max = portfolio_cumulative.expanding().max()
        portfolio_drawdown = (portfolio_cumulative - portfolio_running_max) / portfolio_running_max

        # 初始化贡献数据框
        contribution_df = pd.DataFrame(index=portfolio_returns.index)

        # 对于每一天，计算从最近高点以来的资产贡献
        for i, current_date in enumerate(portfolio_returns.index):
            current_drawdown = portfolio_drawdown.loc[current_date]

            if current_drawdown >= 0:  # 无回撤或新高
                for asset in used_assets:
                    contribution_df.loc[current_date, asset] = 0.0
            else:
                # 找到当前回撤期的起始高点
                current_running_max = portfolio_running_max.loc[current_date]
                peak_mask = portfolio_cumulative == current_running_max
                peak_dates = portfolio_cumulative[peak_mask].index

                if len(peak_dates) > 0:
                    peak_date = peak_dates[0]  # 取第一个高点

                    if peak_date < current_date:
                        # 计算从peak_date到current_date的资产贡献
                        period_asset_returns = asset_returns.loc[peak_date:current_date]
                        period_weights = weights_df.loc[peak_date:current_date]

                        # 使用期间平均权重
                        avg_weights = period_weights.mean()

                        for asset in used_assets:
                            if asset in period_asset_returns.columns:
                                asset_ret = period_asset_returns[asset].dropna()
                                if len(asset_ret) > 0:
                                    asset_total_return = (1 + asset_ret).prod() - 1
                                    asset_contribution = avg_weights[asset] * asset_total_return
                                    contribution_df.loc[current_date, asset] = asset_contribution
                                else:
                                    contribution_df.loc[current_date, asset] = 0.0
                    else:
                        for asset in used_assets:
                            contribution_df.loc[current_date, asset] = 0.0
                else:
                    for asset in used_assets:
                        contribution_df.loc[current_date, asset] = 0.0

        # 验证：数学保证各资产贡献求和 = 组合回撤
        total_contribution = contribution_df.sum(axis=1)
        validation_error = total_contribution - portfolio_drawdown

        print(f"每日回撤贡献验证 - 平均误差: {validation_error.abs().mean():.6f}")
        print(f"每日回撤贡献验证 - 最大误差: {validation_error.abs().max():.6f}")

        return contribution_df

    def _calculate_return_decomposition(self, backtest_results, used_assets, year=None, return_type='total'):
        """
        收益分解 - 支持期间总收益和累计收益时间序列

        Parameters:
        -----------
        return_type : str
            'total' - 期间总收益分解（默认，现有功能）
            'cumulative' - 累计收益分解时间序列（新需求）
        """
        portfolio_returns = backtest_results['portfolio_returns']
        asset_returns = backtest_results['asset_returns']
        weights_df = backtest_results['weights']

        # 按年份筛选数据
        if year is not None:
            year_mask = portfolio_returns.index.year == year
            common_dates = portfolio_returns.index[year_mask]
            portfolio_returns = portfolio_returns.loc[common_dates]
            asset_returns = asset_returns.loc[common_dates]
            weights_df = weights_df.loc[common_dates]
        else:
            common_dates = portfolio_returns.index
            asset_returns = asset_returns.loc[common_dates]
            weights_df = weights_df.loc[common_dates]

        if return_type == 'cumulative':
            # 新功能：累计收益分解时间序列
            return self._calculate_ts_cumulative_return_decomposition(portfolio_returns, asset_returns, weights_df, used_assets)
        else:
            # 原有功能：期间总收益分解
            return self._calculate_total_return_decomposition(portfolio_returns, asset_returns, weights_df, used_assets)

    def _calculate_total_return_decomposition(self, portfolio_returns, asset_returns, weights_df, used_assets):
        """期间总收益分解 - 原有逻辑"""
        print(f"总收益分解 - 数据点数: {len(portfolio_returns)}, 资产数量: {len(used_assets)}")

        # 初始化累计净值
        cumulative_contributions = {asset: 1.0 for asset in used_assets}
        cumulative_portfolio = 1.0

        # 逐日计算贡献
        for i, date in enumerate(portfolio_returns.index):
            daily_contributions = {}
            total_daily_contrib = 0

            for asset in used_assets:
                if asset in asset_returns.columns and asset in weights_df.columns:
                    weight = weights_df.loc[date, asset]
                    if pd.isna(weight): weight = 0
                    asset_ret = asset_returns.loc[date, asset]
                    if pd.isna(asset_ret): asset_ret = 0

                    daily_contrib = weight * asset_ret
                    daily_contributions[asset] = daily_contrib
                    total_daily_contrib += daily_contrib
                    cumulative_contributions[asset] *= (1 + daily_contrib)

            cumulative_portfolio *= (1 + portfolio_returns.loc[date])

            if i % 100 == 0:
                print(f"  处理进度: {i}/{len(portfolio_returns)}")

        # 计算总贡献
        return_decomp = {}
        portfolio_total_return = cumulative_portfolio - 1

        for asset in used_assets:
            if asset in cumulative_contributions:
                asset_total_contrib = cumulative_contributions[asset] - 1
                avg_weight = weights_df[asset].mean()

                if asset in asset_returns.columns:
                    asset_data = asset_returns[asset].loc[portfolio_returns.index].dropna()
                    asset_self_return = (1 + asset_data).prod() - 1 if len(asset_data) > 0 else 0
                else:
                    asset_self_return = 0

                return_decomp[asset] = {
                    'contribution': asset_total_contrib,
                    'proportion': asset_total_contrib / portfolio_total_return if abs(
                        portfolio_total_return) > 1e-10 else 0,
                    'avg_weight': avg_weight,
                    'self_return': asset_self_return,
                    'effective_return': asset_total_contrib / avg_weight if avg_weight > 1e-10 else 0
                }

        return_decomp['组合'] = {
            'contribution': portfolio_total_return,
            'proportion': 1.0,
            'avg_weight': 1.0,
            'self_return': portfolio_total_return,
            'effective_return': portfolio_total_return
        }

        total_contrib = sum(
            return_decomp[asset]['contribution'] for asset in used_assets if asset in return_decomp and asset != '组合')
        print(f"总收益分解验证 - 总误差: {total_contrib - portfolio_total_return:.8f}")

        return return_decomp

    def _calculate_ts_cumulative_return_decomposition(self, portfolio_returns, asset_returns, weights_df, used_assets):
        """累计收益分解时间序列 - 新功能"""
        print(f"累计收益时间序列分解 - 数据点数: {len(portfolio_returns)}")

        # 使用portfolio_returns的索引作为基准
        decomposition_df = pd.DataFrame(index=portfolio_returns.index, columns=used_assets)
        cumulative_contributions = {asset: 1.0 for asset in used_assets}

        for i, date in enumerate(portfolio_returns.index):
            for asset in used_assets:
                if asset in asset_returns.columns and asset in weights_df.columns:
                    weight = weights_df.loc[date, asset]
                    if pd.isna(weight): weight = 0
                    asset_ret = asset_returns.loc[date, asset]
                    if pd.isna(asset_ret): asset_ret = 0

                    daily_contrib = weight * asset_ret
                    cumulative_contributions[asset] *= (1 + daily_contrib)
                    decomposition_df.loc[date, asset] = cumulative_contributions[asset] - 1
                else:
                    decomposition_df.loc[date, asset] = 0

            if i % 100 == 0:
                print(f"  累计收益分解进度: {i}/{len(portfolio_returns)}")

        return decomposition_df

    def _calculate_risk_decomposition(self, backtest_results, used_assets, year=None, output_type='average'):
        """
        风险分解 - 支持平均风险贡献和风险贡献时间序列

        Parameters:
        -----------
        output_type : str
            'average' - 期间平均风险贡献（默认，现有功能）
            'time_series' - 风险贡献时间序列（新需求）
        """
        portfolio_returns = backtest_results['portfolio_returns']
        asset_returns = backtest_results['asset_returns']
        weights_df = backtest_results['weights']

        # 按年份筛选数据
        if year is not None:
            year_mask = portfolio_returns.index.year == year
            common_dates = portfolio_returns.index[year_mask]
            portfolio_returns = portfolio_returns.loc[common_dates]
            asset_returns = asset_returns.loc[common_dates]
            weights_df = weights_df.loc[common_dates]
        else:
            common_dates = portfolio_returns.index
            asset_returns = asset_returns.loc[common_dates]
            weights_df = weights_df.loc[common_dates]

        if output_type == 'time_series':
            # 新功能：风险贡献时间序列
            return self._calculate_ts_risk_decomposition(portfolio_returns, asset_returns, weights_df, used_assets)
        else:
            # 原有功能：平均风险分解
            return self._calculate_average_risk_decomposition(portfolio_returns, asset_returns, weights_df, used_assets)

    def _calculate_average_risk_decomposition(self, portfolio_returns, asset_returns, weights_df, used_assets):
        """平均风险分解 - 原有逻辑"""
        valid_assets = [asset for asset in used_assets if
                        asset in asset_returns.columns and asset in weights_df.columns]

        if len(valid_assets) == 0:
            return {}

        print(f"平均风险分解 - 数据点数: {len(portfolio_returns)}, 有效资产: {len(valid_assets)}")

        # 使用全局协方差矩阵（年化）
        cov_matrix = asset_returns[valid_assets].cov() * 252

        # 计算每日风险贡献
        daily_risk_contributions = pd.DataFrame(index=portfolio_returns.index, columns=valid_assets)

        for i, date in enumerate(portfolio_returns.index):
            daily_weights = weights_df.loc[date, valid_assets].fillna(0).values
            portfolio_variance = daily_weights @ cov_matrix @ daily_weights

            if portfolio_variance <= 1e-10:
                daily_risk_contributions.loc[date] = 0
                continue

            portfolio_vol = np.sqrt(portfolio_variance)
            marginal_contrib = (cov_matrix @ daily_weights) / portfolio_vol
            total_risk_contrib = daily_weights * marginal_contrib
            daily_risk_contributions.loc[date] = total_risk_contrib

            if i % 100 == 0:
                print(f"  风险分解进度: {i}/{len(portfolio_returns)}")

        # 计算平均风险贡献
        risk_decomp = {}
        avg_daily_contributions = daily_risk_contributions.mean()
        total_avg_contribution = avg_daily_contributions.sum()
        actual_volatility = portfolio_returns.std() * np.sqrt(252)

        for asset in valid_assets:
            avg_contrib = avg_daily_contributions[asset]
            avg_weight = weights_df[asset].mean()

            risk_decomp[asset] = {
                'contribution': avg_contrib,
                'proportion': avg_contrib / total_avg_contribution if total_avg_contribution > 1e-10 else 0,
                'marginal_contribution': avg_contrib / avg_weight if avg_weight > 1e-10 else 0,
                'avg_weight': avg_weight,
                'volatility': np.sqrt(cov_matrix.loc[asset, asset]) if asset in cov_matrix.index else 0
            }

        risk_decomp['组合'] = {
            'contribution': actual_volatility,
            'proportion': 1.0,
            'marginal_contribution': actual_volatility,
            'avg_weight': 1.0,
            'volatility': actual_volatility
        }

        print(f"平均风险分解验证 - 平均贡献合计: {total_avg_contribution:.6f}, 实际波动率: {actual_volatility:.6f}")

        return risk_decomp

    def _calculate_ts_risk_decomposition(self, portfolio_returns, asset_returns, weights_df, used_assets, rolling_window=252):
        """风险贡献时间序列 - 新功能"""
        print(f"风险贡献时间序列 - 数据点数: {len(portfolio_returns)}, 滚动窗口: {rolling_window}")

        # 使用portfolio_returns的索引作为基准
        decomposition_df = pd.DataFrame(index=portfolio_returns.index, columns=used_assets)

        for i, date in enumerate(portfolio_returns.index):
            if i < rolling_window - 1:
                # 前rolling_window-1个数据点填充0
                for asset in used_assets:
                    decomposition_df.loc[date, asset] = 0
                continue

            start_idx = max(0, i - rolling_window + 1)
            window_dates = portfolio_returns.index[start_idx:i + 1]

            window_asset_returns = asset_returns.loc[window_dates, used_assets].fillna(0)
            window_weights = weights_df.loc[window_dates, used_assets].fillna(0)

            avg_weights = window_weights.mean()
            cov_matrix = window_asset_returns.cov() * 252

            portfolio_variance = avg_weights @ cov_matrix @ avg_weights
            if portfolio_variance <= 1e-10:
                for asset in used_assets:
                    decomposition_df.loc[date, asset] = 0
                continue

            portfolio_vol = np.sqrt(portfolio_variance)
            marginal_contrib = (cov_matrix @ avg_weights) / portfolio_vol
            risk_contributions = avg_weights * marginal_contrib

            for j, asset in enumerate(used_assets):
                decomposition_df.loc[date, asset] = risk_contributions.iloc[j] if hasattr(risk_contributions,
                                                                                          'iloc') else \
                risk_contributions[j]

            if i % 100 == 0:
                print(f"  风险贡献时间序列进度: {i}/{len(portfolio_returns)}")

        return decomposition_df

    def _calculate_drawdown_contribution(self, backtest_results, drawdown_start, drawdown_end):
        """计算最大回撤期间各资产的贡献度 - 修正版"""
        portfolio_returns = backtest_results['portfolio_returns']
        asset_returns = backtest_results['asset_returns']
        weights_df = backtest_results['weights']

        print(f"数据长度检查:")
        print(f"portfolio_returns: {len(portfolio_returns)}")
        print(f"asset_returns: {len(asset_returns)}")
        print(f"weights_df: {len(weights_df)}")

        # 使用索引对齐的方式获取回撤期间数据
        dd_period_returns = portfolio_returns.loc[
            (portfolio_returns.index >= drawdown_start) &
            (portfolio_returns.index <= drawdown_end)
            ]

        # 获取回撤期间的共同索引
        common_index = dd_period_returns.index

        dd_asset_returns = asset_returns.loc[common_index]
        dd_weights = weights_df.loc[common_index]

        print(f"回撤期间: {drawdown_start} 到 {drawdown_end}")
        print(f"回撤期间数据点数: {len(dd_period_returns)}")
        print(f"可用资产数量: {len(dd_asset_returns.columns)}")

        # 计算组合在回撤期间的总收益率
        portfolio_period_return = (1 + dd_period_returns).prod() - 1
        print(f"组合回撤期间总收益率: {portfolio_period_return:.4f}")

        contribution_results = {}
        total_contribution = 0

        # 计算各资产贡献
        for asset in dd_weights.columns:
            if asset in dd_asset_returns.columns:
                # 资产在回撤期间的平均权重（按日度加权）
                avg_weight = dd_weights[asset].mean()

                # 资产在回撤期间的总收益率
                asset_dd_returns = dd_asset_returns[asset].dropna()
                if len(asset_dd_returns) > 0:
                    asset_period_return = (1 + asset_dd_returns).prod() - 1
                else:
                    asset_period_return = 0

                # 资产对组合回撤的贡献 = 平均权重 × 资产期间收益率
                asset_contribution = avg_weight * asset_period_return

                # 只显示有实际贡献的资产
                if abs(avg_weight) > 0.001 or abs(asset_contribution) > 0.0001:
                    contribution_results[asset] = {
                        'contribution': asset_contribution,
                        'proportion': asset_contribution / portfolio_period_return if portfolio_period_return != 0 else 0,
                        'avg_weight': avg_weight,
                        'period_return': asset_period_return
                    }
                    total_contribution += asset_contribution

                    print(
                        f"资产 {asset}: 平均权重={avg_weight:.4f}, 期间收益={asset_period_return:.4f}, 贡献={asset_contribution:.4f}")

        # 验证和调试信息
        print(f"各资产贡献合计: {total_contribution:.6f}")
        print(f"组合实际回撤: {portfolio_period_return:.6f}")
        print(f"分解误差: {total_contribution - portfolio_period_return:.6f}")

        # 添加组合总回撤用于验证
        contribution_results['组合'] = {
            'contribution': portfolio_period_return,
            'proportion': 1.0,
            'avg_weight': 1.0,
            'period_return': portfolio_period_return
        }

        return contribution_results

    def _calculate_assets_performance_same_period(self, backtest_results):
        """计算各资产在相同回测区间的性能指标"""
        portfolio_returns = backtest_results['portfolio_returns']
        asset_returns = backtest_results['asset_returns']

        # 获取组合回测的日期范围
        start_date = portfolio_returns.index[0]
        end_date = portfolio_returns.index[-1]

        asset_performance = {}

        for asset in asset_returns.columns:
            # 获取相同时间段的资产收益率
            asset_returns_same_period = asset_returns[asset].loc[start_date:end_date].dropna()

            if len(asset_returns_same_period) > 0:
                # 计算性能指标
                total_return = (1 + asset_returns_same_period).prod() - 1
                annual_return = asset_returns_same_period.mean() * 252
                volatility = asset_returns_same_period.std() * np.sqrt(252)
                sharpe_ratio = annual_return / volatility if volatility > 0 else 0

                # 计算最大回撤和日期
                max_drawdown, max_dd_start, max_dd_end = self._calculate_max_drawdown_with_dates(
                    asset_returns_same_period)
                calmar_ratio = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0

                asset_performance[asset] = {
                    '总收益': total_return,
                    '年化收益': annual_return,
                    '年化波动率': volatility,
                    '夏普比率': sharpe_ratio,
                    '最大回撤': max_drawdown,
                    '最大回撤起始日': max_dd_start,
                    '最大回撤结束日': max_dd_end,
                    'Calmar比率': calmar_ratio,
                    '数据点数': len(asset_returns_same_period),
                    '起始日期': asset_returns_same_period.index[0],
                    '结束日期': asset_returns_same_period.index[-1]
                }
            else:
                # 如果没有数据，设置默认值
                asset_performance[asset] = {
                    '总收益': np.nan,
                    '年化收益': np.nan,
                    '年化波动率': np.nan,
                    '夏普比率': np.nan,
                    '最大回撤': np.nan,
                    '最大回撤起始日': np.nan,
                    '最大回撤结束日': np.nan,
                    'Calmar比率': np.nan,
                    '数据点数': 0
                }

        return asset_performance

    def plot_results(self, save_path=None):
        """绘制回测结果图表"""
        if self.backtest_results is None:
            raise ValueError("请先运行回测")

        results = self.backtest_results
        portfolio_returns = results['portfolio_returns']
        weights_df = results['weights']

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # 累计收益曲线
        cumulative_returns = (1 + portfolio_returns).cumprod()
        axes[0, 0].plot(cumulative_returns.index, cumulative_returns.values)
        axes[0, 0].set_title('组合累计收益')
        axes[0, 0].set_ylabel('累计收益')
        axes[0, 0].grid(True)

        # 回撤曲线
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        axes[0, 1].fill_between(drawdown.index, drawdown.values * 100, 0, alpha=0.3, color='red')
        axes[0, 1].set_title('组合回撤')
        axes[0, 1].set_ylabel('回撤 (%)')
        axes[0, 1].grid(True)

        # 权重变化
        weights_df.plot.area(ax=axes[1, 0], alpha=0.7)
        axes[1, 0].set_title('资产权重变化')
        axes[1, 0].set_ylabel('权重')
        axes[1, 0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')

        # 月度收益热力图
        monthly_returns = portfolio_returns.resample('M').apply(lambda x: (1 + x).prod() - 1)
        monthly_returns_matrix = monthly_returns.groupby(
            [monthly_returns.index.year, monthly_returns.index.month]).last().unstack()
        sns.heatmap(monthly_returns_matrix, annot=True, fmt='.2%', cmap='RdYlGn', center=0, ax=axes[1, 1])
        axes[1, 1].set_title('月度收益热力图 (%)')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图表已保存至: {save_path}")

        plt.show()


class CPPIParameterCalculator:
    """CPPI参数计算器 - 基于风险特征确定CPPI关键参数"""
    # =============== cppi策略参数的确定与验证 ===============
    # 关键理论依据
    # 风险预算原则：总风险预算 = 仓位 × 资产风险
    # 历史模拟法：基于历史回撤分布确定合理仓位
    # 安全边际：使用保守估计（平均回撤+2σ）
    # 动态调整：根据当前波动率状态调整参数
    # 多维度验证：结合最大回撤、平均回撤、CVaR等多个指标

    def __init__(self, data_loader):
        self.data_loader = data_loader
        self.cppi_parameters = {}

    def set_cppi_parameters(self, cppi_config_name, risk_assets, base_allocation, max_drawdown_tolerance):
        """设置CPPI参数"""

        # 计算风险资产的等效回撤容忍度
        risk_asset_tolerance = abs(max_drawdown_tolerance) / base_allocation

        # 设置三个状态的阈值和仓位
        self.cppi_parameters[cppi_config_name] = {
            'risk_assets': risk_assets,
            'base_allocation': base_allocation,
            'max_drawdown_tolerance': max_drawdown_tolerance,
            'risk_asset_tolerance': risk_asset_tolerance,
            'state_thresholds': {
                'WARNING': -risk_asset_tolerance * 0.5,  # 50%容忍度
                'REDUCE': -risk_asset_tolerance * 0.7,  # 70%容忍度
                'HEAVY_REDUCE': -risk_asset_tolerance * 0.9  # 90%容忍度
            },
            'state_allocations': {
                'WARNING': base_allocation,  # 预警：不减仓
                'REDUCE': base_allocation * 0.5,  # 减仓：减半
                'HEAVY_REDUCE': base_allocation * 0.25  # 大幅减仓：再减半
            }
        }

        print(f"CPPI参数设置完成 - {cppi_config_name}:")
        print(f"  基础仓位: {base_allocation:.1%}")
        print(f"  组合回撤容忍度: {max_drawdown_tolerance:.1%}")
        print(f"  风险资产等效容忍度: {risk_asset_tolerance:.1%}")
        for state, threshold in self.cppi_parameters[cppi_config_name]['state_thresholds'].items():
            allocation = self.cppi_parameters[cppi_config_name]['state_allocations'][state]
            print(f"  {state}: 阈值={threshold:.1%}, 仓位={allocation:.1%}")

    def run_cppi_parameters_test(self, risk_assets, multi_asset_pf_max_drawdown_tolerance):
        """
        计算CPPI关键参数

        Parameters:
        -----------
        risk_assets : list
            风险资产列表
        multi_asset_pf_max_drawdown_tolerance : float
            最大回撤容忍度 (如0.01, 0.02)
        risk_appetite : str
            风险偏好 ('conservative', 'moderate', 'aggressive')
        lookback_years : int
            回看年数

        Returns:
        --------
        dict : CPPI参数配置
        """
        print(f"\n{'=' * 50}")
        print(f"CPPI风险资产的参数计算")
        print(f"{'=' * 50}")
        print(f"风险资产: {risk_assets}")
        print(f"多资产组合回撤容忍度: {multi_asset_pf_max_drawdown_tolerance:.2%}")

        # 1. 获取风险资产历史数据
        risk_returns = self._get_risk_asset_returns(risk_assets)

        # 2. 计算风险资产组合特征
        risk_characteristics = self.calculate_risk_characteristics(risk_returns)

        # 3. 计算风险资产仓位中枢
        allocation_methods = self.calculate_base_allocation(risk_characteristics, multi_asset_pf_max_drawdown_tolerance)

        # 4. 计算回撤控制的阈值(分位数方法)
        base_allocation = 0.05
        state_thresholds = self.calculate_state_thresholds_by_quantile(risk_characteristics, multi_asset_pf_max_drawdown_tolerance, base_allocation)

        pass

    def _get_risk_asset_returns(self, risk_assets):
        """获取风险资产历史收益率数据"""
        returns_data = self.data_loader.returns_data.copy()

        risk_returns = returns_data[risk_assets]

        # 如果是多资产，计算等权组合收益率
        if len(risk_assets) > 1:
            # 计算等权组合收益率 todo 需要与现有的权重确定method绑定，而不是只是等权组合收益率
            risk_returns = risk_returns.mean(axis=1)
        else:
            risk_returns = risk_returns.iloc[:, 0]

        print(f"使用数据期间: {risk_returns.index[0].date()} 到 {risk_returns.index[-1].date()}")
        print(f"有效数据点数: {len(risk_returns.dropna())}")

        return risk_returns.dropna()

    def _identify_drawdown_episodes(self, risk_returns, threshold=0.001):
        """
        基于回撤序列的识别方法
        """
        threshold = abs(threshold)
        # 计算净值序列和回撤序列
        nav = (1 + risk_returns).cumprod()
        running_max = nav.expanding().max()
        drawdown = (nav - running_max) / running_max

        episodes = []
        current_start = None
        current_trough = None

        for i, (date, dd) in enumerate(drawdown.items()):
            current_nav = nav[date]

            if dd < -threshold and current_start is None:
                # 开始新的回撤
                current_start = i
                current_trough = i

            elif current_start is not None:
                # 在回撤区间内

                # 更新最低点
                if dd < drawdown.iloc[current_trough]:
                    current_trough = i

                # 检查回撤是否结束
                if dd >= -threshold or i == len(drawdown) - 1:
                    # 回撤结束，计算区间信息
                    start_date = drawdown.index[current_start]
                    trough_date = drawdown.index[current_trough]
                    end_date = date

                    start_nav = nav.iloc[current_start]
                    trough_nav = nav.iloc[current_trough]
                    end_nav = current_nav

                    peak_before_nav = running_max.iloc[current_start]  # 回撤前的高点

                    max_dd = (trough_nav - peak_before_nav) / peak_before_nav
                    decline_duration = current_trough - current_start
                    recovery_duration = i - current_trough
                    total_duration = i - current_start
                    recovered_to_peak = end_nav > peak_before_nav

                    episode = {
                        'start_date': start_date,
                        'start_nav': start_nav,
                        'peak_before_drawdown': peak_before_nav,
                        'peak_before_date': start_date,
                        'max_drawdown': max_dd,
                        'max_drawdown_date': trough_date,
                        'trough_nav': trough_nav,
                        'trough_date': trough_date,
                        'decline_duration': decline_duration,
                        'recovery_duration': recovery_duration,
                        'total_duration': total_duration,
                        'recovered_to_peak': recovered_to_peak,
                        'end_date': end_date,
                        'end_nav': end_nav,
                        'recovery_peak_date': end_date if recovered_to_peak else None
                    }

                    episodes.append(episode)
                    current_start = None
                    current_trough = None

        return episodes, drawdown

    def _calculate_drawdown_metrics(self, risk_returns, drawdown_identify_thresh=0.001):
        """计算回撤指标"""

        # 识别独立的回撤区间
        drawdown_episodes, drawdown_series = self._identify_drawdown_episodes(risk_returns, drawdown_identify_thresh)

        if not drawdown_episodes:
            # 没有显著回撤
            return {
                'max_drawdown': 0,
                'avg_drawdown': 0,
                'drawdown_std': 0,
                'drawdown_episodes_count': 0,
                'drawdown_episodes': [],
                'avg_decline_duration': 0,
                'avg_recovery_duration': 0,
                'avg_total_duration': 0,
                'recovery_ratio': 0
            }

        # 提取每个回撤区间的关键指标
        episode_max_drawdowns = [episode['max_drawdown'] for episode in drawdown_episodes]
        decline_durations = [episode['decline_duration'] for episode in drawdown_episodes]
        recovery_durations = [episode['recovery_duration'] for episode in drawdown_episodes]
        total_durations = [episode['total_duration'] for episode in drawdown_episodes]
        recovered_episodes = [ep for ep in drawdown_episodes if ep['recovered_to_peak']]

        max_drawdown = min(episode_max_drawdowns)
        avg_drawdown = np.mean(episode_max_drawdowns)
        drawdown_std = np.std(episode_max_drawdowns)

        return {
            'max_drawdown': max_drawdown,
            'avg_drawdown': avg_drawdown,
            'drawdown_std': drawdown_std,
            'drawdown_episodes_count': len(drawdown_episodes),
            'drawdown_episodes': drawdown_episodes,
            'avg_decline_duration': np.mean(decline_durations),
            'avg_recovery_duration': np.mean(recovery_durations),
            'avg_total_duration': np.mean(total_durations),
            'recovery_ratio': len(recovered_episodes) / len(drawdown_episodes),
            'max_decline_duration': max(decline_durations) if decline_durations else 0,
            'max_recovery_duration': max(recovery_durations) if recovery_durations else 0
        }

    def calculate_risk_characteristics(self, risk_returns, drawdown_identify_thresh=-0.05,
                                       quantiles=(0.1, 0.2, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)):
        """计算风险资产特征"""

        # 基础统计
        annual_volatility = risk_returns.std() * np.sqrt(252)
        annual_return = risk_returns.mean() * 252
        sharpe_ratio = annual_return / annual_volatility

        # 计算回撤指标
        drawdown_metrics = self._calculate_drawdown_metrics(risk_returns, drawdown_identify_thresh)
        drawdown_episodes = drawdown_metrics['drawdown_episodes']

        # 基于独立回撤区间计算风险指标
        if drawdown_episodes:
            # 提取每个独立回撤区间的最大回撤深度
            episode_max_drawdowns = [episode['max_drawdown'] for episode in drawdown_episodes]

            # 历史回撤VaR（基于独立回撤区间）
            episode_drawdowns_series = pd.Series(episode_max_drawdowns)

            # 分位数计算
            drawdown_quantiles = {}
            for q in quantiles:
                # 使用1-q来计算风险分位数
                # 这样95%分位数表示95%的回撤都比这个值更轻微（即最严重的5%回撤）
                drawdown_quantiles[q] = episode_drawdowns_series.quantile(1 - q)

            # VaR计算
            # VaR₉₅表示95%的回撤比这个值轻微，5%的回撤比这个值严重
            drawdown_var_95 = episode_drawdowns_series.quantile(1-0.95)  # 95%分位数

            # CVaR₉₅表示在最严重的5%回撤中，平均的回撤深度
            cvar_data = episode_drawdowns_series[
                episode_drawdowns_series <= episode_drawdowns_series.quantile(0.05)]
            drawdown_cvar_95 = cvar_data.mean() if len(cvar_data) > 0 else episode_drawdowns_series.min()
        else:
            # 没有显著回撤
            drawdown_var_95 = 0
            drawdown_cvar_95 = 0
            drawdown_quantiles = {q: 0 for q in quantiles}

        characteristics = {
            'annual_volatility': annual_volatility,
            'annual_return': annual_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': drawdown_metrics['max_drawdown'],
            'avg_drawdown': drawdown_metrics['avg_drawdown'],
            'drawdown_std': drawdown_metrics['drawdown_std'],
            'drawdown_episodes_count': drawdown_metrics['drawdown_episodes_count'],
            'drawdown_var_95': drawdown_var_95,  # 基于独立回撤的VaR
            'drawdown_cvar_95': drawdown_cvar_95,  # 基于独立回撤的CVaR
            'drawdown_quantiles': drawdown_quantiles,  # 基于独立回撤的分位数
            'avg_drawdown_duration': drawdown_metrics['avg_total_duration'],
            'avg_decline_duration': drawdown_metrics['avg_decline_duration'],
            'avg_recovery_duration': drawdown_metrics['avg_recovery_duration'],
            'recovery_ratio': drawdown_metrics['recovery_ratio'],
            'data_points': len(risk_returns),
            'calmar_ratio': annual_return / abs(drawdown_metrics['max_drawdown'])
        }

        # 打印风险分析
        self._print_risk_summary(characteristics)

        return characteristics

    def _print_risk_summary(self, characteristics):
        """打印风险分析摘要"""
        print(f"\n{'=' * 60}")
        print(f"风险特征分析摘要")
        print(f"{'=' * 60}")

        print(f"\n基础统计:")
        print(f"  年化收益率: {characteristics['annual_return']:.2%}")
        print(f"  年化波动率: {characteristics['annual_volatility']:.2%}")
        print(f"  夏普比率: {characteristics['sharpe_ratio']:.2f}")
        print(f"  Calmar比率: {characteristics['calmar_ratio']:.2f}")
        print(f"  有效数据点: {characteristics['data_points']}")

        print(f"\n回撤分析 (基于独立回撤区间):")
        print(f"  回撤区间数量: {characteristics['drawdown_episodes_count']}")
        print(f"  历史最大回撤: {characteristics['max_drawdown']:.2%}")
        print(f"  平均回撤深度±1倍标准差: {characteristics['avg_drawdown']:.2%} ± {characteristics['drawdown_std']:.2%}")
        print(f"  创新高比例: {characteristics['recovery_ratio']:.1%}")

        print(f"\n回撤时间特征:")
        print(f"  平均总持续时间: {characteristics['avg_drawdown_duration']:.1f}天")
        print(f"  平均下跌时间: {characteristics['avg_decline_duration']:.1f}天")
        print(f"  平均反弹时间: {characteristics['avg_recovery_duration']:.1f}天")

        print(f"\n回撤风险度量 (基于独立回撤区间):")
        print(f"  回撤VaR₉₅: {characteristics['drawdown_var_95']:.2%} (95%的回撤小于此值)")
        print(f"  回撤CVaR₉₅: {characteristics['drawdown_cvar_95']:.2%} (极端回撤平均深度)")

        print(f"  回撤分布分位数:")
        for q, value in sorted(characteristics['drawdown_quantiles'].items()):
            print(f"    {q:.0%}分位数: {value:.2%}")

        print(f"{'=' * 60}")

    def calculate_base_allocation(self, risk_chars, multi_asset_pf_max_drawdown_tolerance):
        """计算风险资产基础仓位 - 增强版"""

        # 方法1: 基于最大回撤 (最保守)
        max_dd_allocation = abs(multi_asset_pf_max_drawdown_tolerance) / abs(risk_chars['max_drawdown'])

        # 方法2: 基于VaR₉₅ (平衡)
        var_dd_allocation = abs(multi_asset_pf_max_drawdown_tolerance) / abs(risk_chars['drawdown_var_95'])

        # 方法3: 基于CVaR₉₅ (相对激进)
        cvar_dd_allocation = abs(multi_asset_pf_max_drawdown_tolerance) / abs(risk_chars['drawdown_cvar_95'])

        # 方法4: 基于保守估计 (平均回撤 + 1倍标准差)
        avg_1std = abs(risk_chars['avg_drawdown']) + risk_chars['drawdown_std']
        avg_1std_allocation = abs(multi_asset_pf_max_drawdown_tolerance) / avg_1std

        # 根据选择的方法确定最终仓位
        allocation_methods = {
            'max_drawdown': max_dd_allocation,
            'var_95': var_dd_allocation,
            'cvar_95': cvar_dd_allocation,
            'avg_1std': avg_1std_allocation
        }

        print(f"  组合最大回撤容忍度: {abs(multi_asset_pf_max_drawdown_tolerance):.2%}")
        print(f"  风险资产最大回撤算法: {max_dd_allocation:.2%}")
        print(f"  风险资产VaR₉₅回撤算法: {var_dd_allocation:.2%}")
        print(f"  风险资产CVaR₉₅回撤算法: {cvar_dd_allocation:.2%}")
        print(f"  回撤均值+1倍标准差算法: {avg_1std_allocation:.2%}")

        return allocation_methods

    def calculate_state_thresholds_by_quantile(self, risk_chars, multi_asset_pf_max_drawdown_tolerance, base_allocation):
        """基于已计算的回撤分位数和统计特征计算状态阈值"""

        # 计算风险资产的等效回撤容忍度
        risk_asset_drawdown_tolerance = abs(multi_asset_pf_max_drawdown_tolerance) / base_allocation

        print(f"\n{'=' * 80}")
        print("回撤分位数与统计特征详细分析")
        print(f"{'=' * 80}")

        # 使用已经计算好的回撤统计
        drawdown_quantiles = risk_chars['drawdown_quantiles']
        avg_drawdown = risk_chars['avg_drawdown']
        drawdown_std = risk_chars['drawdown_std']
        max_drawdown = risk_chars['max_drawdown']
        drawdown_episodes_count = risk_chars['drawdown_episodes_count']

        print(f"\n1. 基础数据统计 (基于独立回撤区间):")
        print(f"   独立回撤区间数量: {drawdown_episodes_count}")
        print(f"   组合回撤容忍度: {multi_asset_pf_max_drawdown_tolerance:.3%}")
        print(f"   风险资产基础仓位: {base_allocation:.3%}")
        print(f"   风险资产等效容忍度: {risk_asset_drawdown_tolerance:.3%}")
        print(f"   历史最大回撤: {max_drawdown:.3%}")
        print(f"   平均回撤深度±1倍标准差: {avg_drawdown:.3%} ± {drawdown_std:.3%}")

        # 2. 回撤分位数分析 (使用已计算的分位数)
        print(f"\n2. 回撤分位数分析 (基于独立回撤区间):")
        print(f"   {'分位数':<8} {'回撤值':<12} {'解释':<30} {'与容忍度比较':<20}")
        print(f"   {'-' * 8} {'-' * 12} {'-' * 30} {'-' * 20}")

        for q, dd_value in sorted(drawdown_quantiles.items()):
            explanation = f"{1-q:.0%}的独立回撤比这个值更严重"
            tolerance_ratio = abs(dd_value) / risk_asset_drawdown_tolerance if risk_asset_drawdown_tolerance > 0 else 0
            comparison = f"回撤幅度占容忍度的{tolerance_ratio:.1%}"

            print(f"   {q:>6.0%}   {dd_value:>10.3%}   {explanation:<30} {comparison:<20}")

        # 3. 回撤统计特征 (使用已计算的统计)
        print(f"\n3. 回撤统计特征 (基于独立回撤区间):")
        print(f"   平均回撤: {avg_drawdown:.3%}")
        print(f"   回撤标准差: {drawdown_std:.3%}")
        print(f"   最大回撤: {max_drawdown:.3%}")
        print(
            f"   回撤波动性(标准差/均值): {abs(drawdown_std / avg_drawdown):.2f}" if avg_drawdown != 0 else "   回撤波动性: N/A")
        print(f"   回撤VaR₉₅: {risk_chars['drawdown_var_95']:.3%}")
        print(f"   回撤CVaR₉₅: {risk_chars['drawdown_cvar_95']:.3%}")

        # 4. 基于统计特征的状态阈值
        stats_thresholds = {
            'WARNING': avg_drawdown + 0.5 * drawdown_std,  # 低于平均0.5σ
            'REDUCE': avg_drawdown - 0.5 * drawdown_std,  # 高于平均0.5σ
            'HEAVY_REDUCE': avg_drawdown - 1.5 * drawdown_std  # 高于平均1.5σ
        }

        print(f"\n4. 基于统计特征的状态阈值:")
        print(f"   {'状态':<15} {'阈值':<12} {'计算依据':<30}")
        print(f"   {'-' * 15} {'-' * 12} {'-' * 30}")
        print(f"   {'WARNING':<15} {stats_thresholds['WARNING']:>10.3%}   {'平均回撤 + 0.5σ':<30}")
        print(f"   {'REDUCE':<15} {stats_thresholds['REDUCE']:>10.3%}   {'平均回撤 - 0.5σ':<30}")
        print(f"   {'HEAVY_REDUCE':<15} {stats_thresholds['HEAVY_REDUCE']:>10.3%}   {'平均回撤 - 1.5σ':<30}")

        # 5. 基于分位数的状态阈值 (使用已计算的分位数)
        quantile_thresholds = {
            'WARNING': drawdown_quantiles.get(0.5),  # 中位数
            'REDUCE': drawdown_quantiles.get(0.7),  # 70%分位数
            'HEAVY_REDUCE': drawdown_quantiles.get(0.9)  # 90%分位数
        }

        print(f"\n5. 基于分位数的状态阈值 (使用独立回撤分位数):")
        print(f"   {'状态':<15} {'阈值':<12} {'分位数':<10} {'解释':<25}")
        print(f"   {'-' * 15} {'-' * 12} {'-' * 10} {'-' * 25}")
        print(f"   {'WARNING':<15} {quantile_thresholds['WARNING']:>10.3%}   {'50%':<10} {'中位数回撤':<25}")
        print(f"   {'REDUCE':<15} {quantile_thresholds['REDUCE']:>10.3%}   {'70%':<10} {'30%回撤比这严重':<25}")
        print(f"   {'HEAVY_REDUCE':<15} {quantile_thresholds['HEAVY_REDUCE']:>10.3%}   {'90%':<10} {'10%回撤比这严重':<25}")

        # 6. 综合最终阈值（选择更保守的）
        final_thresholds = {}
        for state in ['WARNING', 'REDUCE', 'HEAVY_REDUCE']:
            # 选择数值较大的（回撤较浅的），更早触发状态转换
            final_thresholds[state] = max(quantile_thresholds[state], stats_thresholds[state])

        print(f"\n6. 综合最终状态阈值（选择更保守的）:")
        print(f"   {'状态':<15} {'风险资产阈值':<12} {'组合贡献':<12} {'触发条件':<40}")
        print(f"   {'-' * 15} {'-' * 12} {'-' * 12} {'-' * 40}")

        for state, threshold in final_thresholds.items():
            # 计算对组合的回撤贡献
            portfolio_contribution = abs(threshold) * base_allocation
            trigger_condition = f"当回撤 ≤ {threshold:.3%} 时触发{state}状态"
            print(f"   {state:<15} {threshold:>10.3%}   {portfolio_contribution:>10.3%}   {trigger_condition:<40}")

        return final_thresholds
