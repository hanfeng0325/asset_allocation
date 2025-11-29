import os
import pandas as pd
import numpy as np
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf, OAS
from tabulate import tabulate
from datetime import datetime


class AssetRiskEvaluator:
    """资产风险评价器 - 资产相关性分析和资产权重计算"""

    def __init__(self, data_loader):
        """
        初始化风险评价器

        Parameters:
        -----------
        data_loader : AssetDataLoader
            数据加载器实例
        """
        self.data_loader = data_loader

    def analyze_asset_relationships(self, top_n=5, show_full_correlation=True,
                                    save_to_excel=True, output_dir=None):
        """
        分析资产相关性、下行相关性等

        Returns:
        --------
        dict : 包含各种相关性矩阵的结果字典
        """

        print("\n分析资产关系...")
        returns = self.data_loader.returns_data.copy()

        # 基本统计分析
        print("\n基本统计信息:")
        stats_summary = self._calculate_basic_statistics(returns)
        self._display_stats_summary_tabulate(stats_summary)

        # 相关性分析
        print(f"\n相关性分析 (前{top_n}个最低相关对):")
        correlation_matrix = self._calculate_overlap_correlation(returns, self._get_valid_periods(returns))
        self._display_top_correlations(correlation_matrix, top_n)

        # 下行相关性分析
        print(f"\n下行相关性分析 (前{top_n}个最低下行相关对):")
        downside_correlation = self._calculate_overlap_downside_correlation(returns, self._get_valid_periods(returns))
        self._display_top_correlations(downside_correlation, top_n)

        # 尾部相关性分析
        print(f"\n下行尾部相关性分析 (前{top_n}个最高下行尾部相关对):")
        downside_tail_correlation = self._calculate_downside_tail_correlation(returns, self._get_valid_periods(returns))
        self._display_top_tail_correlations(downside_tail_correlation, top_n, "下行尾部")

        print(f"\n上行尾部相关性分析 (前{top_n}个最高上行尾部相关对):")
        upside_tail_correlation = self._calculate_upside_tail_correlation(returns, self._get_valid_periods(returns))
        self._display_top_tail_correlations(upside_tail_correlation, top_n, "上行尾部")

        # 显示完整相关性矩阵
        if show_full_correlation:
            self._display_aligned_matrix_tabulate(correlation_matrix, "完整相关性矩阵")
            self._display_aligned_matrix_tabulate(downside_correlation, "完整下行相关性矩阵")
            self._display_aligned_matrix_tabulate(downside_tail_correlation, "完整下行尾部相关性矩阵 (非对称)")
            self._display_aligned_matrix_tabulate(upside_tail_correlation, "完整上行尾部相关性矩阵 (非对称)")

        # 保存到Excel文件
        excel_file_path = None
        if save_to_excel:
            excel_file_path = self._save_correlation_matrices_to_excel(
                stats_summary,
                correlation_matrix,
                downside_correlation,
                downside_tail_correlation,
                upside_tail_correlation,
                output_dir
            )

        result_dict = {
            'stats_summary': stats_summary,
            'correlation_matrix': correlation_matrix,
            'downside_correlation': downside_correlation,
            'downside_tail_correlation': downside_tail_correlation,
            'upside_tail_correlation': upside_tail_correlation
        }

        if excel_file_path:
            result_dict['excel_file_path'] = excel_file_path

        return result_dict

    def calculate_portfolio_weights(self, assets, method, opt_date, **kwargs):
        """
        计算投资组合权重

        Parameters:
        -----------
        assets : list
            资产列表
        method : str
            权重计算方法
        **kwargs : dict
            其他参数

        Returns:
        --------
        pd.Series : 资产权重
        """
        available_assets = self.data_loader.get_available_assets_at_date(opt_date)
        assets = [a for a in assets if a in available_assets]
        returns_as_of_opt_date = self.data_loader.returns_data.loc[:opt_date, assets].copy()

        if method == 'equal_weight':
            return self._equal_weight_allocation(returns_as_of_opt_date, **kwargs)
        elif method == 'min_variance':
            return self._min_variance_allocation(returns_as_of_opt_date, **kwargs)
        elif method == 'risk_parity':
            return self._risk_parity_allocation(returns_as_of_opt_date, **kwargs)
        elif method == 'target_vol_rp_no_leverage':
            return self._target_vol_risk_parity_no_leverage_allocation(returns_as_of_opt_date, **kwargs)
        elif method == 'fixed_weight':
            return self._fixed_weight_allocation(returns_as_of_opt_date, **kwargs)
        # 新增动态CPPI方法
        elif method == 'drawdown_control_cppi':
            return self._drawdown_control_cppi_allocation(returns_as_of_opt_date, **kwargs)
        # 新增应用于固定风险资产比例的简单CPPI方法
        elif method == 'drawdown_control_cppi_on_fixed_risk_asset_weight':
            return self._drawdown_control_simple_cppi_on_fixed_risk_asset_weight(returns_as_of_opt_date, **kwargs)
        else:
            raise ValueError(f"未知的权重分配方法: {method}")

    # ==================== 权重计算核心方法 ====================
    @staticmethod
    def _equal_weight_allocation(returns, **kwargs):
        """等权重分配"""
        assets = returns.columns
        n_assets = len(assets)
        weights = pd.Series(1 / n_assets, index=assets)
        return weights

    @staticmethod
    def _min_variance_allocation(returns, **kwargs):
        """最小方差权重分配"""
        available_returns = returns.dropna()
        cov_matrix = available_returns.cov() * 252
        n_assets = len(cov_matrix)

        def objective(weights):
            return weights @ cov_matrix @ weights

        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = tuple((0, 1) for _ in range(n_assets))
        init_weights = np.array([1 / n_assets] * n_assets)

        result = minimize(objective, init_weights, method='SLSQP', bounds=bounds, constraints=constraints)

        weights = pd.Series(result.x, index=returns.columns)
        return weights

    def _risk_parity_allocation(self, returns, rp_method='erc',
                                covariance_method='full', window_size=250 * 5,
                                **kwargs):
        """风险平价权重分配"""
        available_returns = returns.dropna()
        if len(available_returns) < window_size:
            recent_returns = available_returns
        else:
            recent_returns = available_returns.iloc[-window_size:]

        if rp_method == 'simple':
            cov_matrix = self._get_covariance_matrix(recent_returns, covariance_method)
            vols = np.sqrt(np.diag(cov_matrix.values))
            risk_contributions = 1 / vols
            available_weights = risk_contributions / risk_contributions.sum()
        elif rp_method == 'erc':
            cov_matrix = self._get_covariance_matrix(recent_returns, covariance_method)
            available_weights = self._equal_risk_contribution(cov_matrix, **kwargs)
        else:
            raise ValueError(f"未知的风险平价方法: {rp_method}")

        weights = pd.Series(available_weights, index=returns.columns)
        return weights

    def _target_vol_risk_parity_no_leverage_allocation(self, returns,
                                                       target_volatility, rp_method='erc',
                                                       covariance_method='full', weight_bounds=(0.00, 1.00),
                                                       adjustment_speed=1, max_iter=50, **kwargs):
        """无杠杆目标波动率风险平价方法"""
        available_returns = returns.dropna()
        base_weights = self._risk_parity_allocation(available_returns, rp_method, covariance_method, **kwargs)
        current_vol = self._calculate_portfolio_volatility(available_returns, base_weights, covariance_method)
        target_vol = self._gradual_volatility_adjustment(current_vol, target_volatility, adjustment_speed)
        optimized_weights = self._optimize_weights_for_target_vol(available_returns, base_weights, current_vol,
                                                                  target_vol, covariance_method, max_iter)
        weights = pd.Series(optimized_weights, index=returns.columns)
        return weights

    @staticmethod
    def _fixed_weight_allocation(returns, fixed_weights, **kwargs):
        """固定权重分配"""

        weights = pd.Series(0.0, index=returns.columns)
        total_weight = 0
        available_assets = []

        for asset, weight in fixed_weights.items():
            if asset in returns.columns:
                weights[asset] = weight
                total_weight += weight
                available_assets.append(asset)

        if abs(total_weight - 1.0) > 1e-6:
            weights = weights / total_weight

        return weights

    def _drawdown_control_cppi_allocation(self, returns,
                                          risk_free_asset,
                                          portfolio_drawdown=None,
                                          base_weight_method='fixed_weight',
                                          min_multiplier=1.0,
                                          normal_multiplier=2.0,
                                          max_multiplier=3.0,
                                          lookback_drawdown=120,
                                          drawdown_method='risk_asset',
                                          max_drawdown_tolerance=0.02,
                                          **kwargs):
        """
        基于回撤控制的变型CPPI权重分配
        """
        available_returns = returns.fillna(0)

        # 1. 计算基础权重
        assert base_weight_method != 'drawdown_control_cppi'

        opt_date = kwargs.get('opt_date')
        if opt_date is None:
            opt_date = returns.index[-1] if len(returns) > 0 else None

        base_weights = self.calculate_portfolio_weights(
            returns.columns, base_weight_method, opt_date, **kwargs
        )

        # 2. 确定风险资产和无风险资产
        risk_assets, risk_free_weight = self._identify_risk_free_assets(
            returns.columns, risk_free_asset, base_weights
        )

        # 3. 计算回撤指标
        if drawdown_method == 'risk_asset':
            current_drawdown, max_recent_drawdown = self._calculate_risk_asset_drawdown_metrics_for_cppi(
                available_returns, base_weights, portfolio_drawdown, lookback_drawdown, risk_assets
            )
        else:
            raise NotImplementedError(f"不支持的drawdown_method: {drawdown_method}")

        # 4. 根据回撤动态调整乘数（简化版，主要逻辑在CPPI机制中）
        dynamic_multiplier = self._calculate_cppi_dynamic_multiplier(
            current_drawdown, max_recent_drawdown, max_drawdown_tolerance,
            min_multiplier, max_multiplier, normal_multiplier
        )

        # 5. 应用基于回撤控制的CPPI机制
        adjusted_weights = self._apply_cppi_mechanism(
            base_weights, risk_assets, risk_free_asset,
            current_drawdown, max_drawdown_tolerance, dynamic_multiplier
        )

        # 6. 记录调试信息
        self._log_cppi_debug_info(
            current_drawdown, max_recent_drawdown, dynamic_multiplier,
            base_weights, adjusted_weights, risk_assets
        )

        weights = pd.Series(adjusted_weights, index=returns.columns)
        return weights

    def _drawdown_control_simple_cppi_on_fixed_risk_asset_weight(self, returns, **kwargs):
        """基于固定风险权重的简单CPPI回撤控制，机制已经在代码中硬实现"""
        # 从kwargs中获取参数
        risk_free_asset = kwargs.get('risk_free_asset')
        base_risk_weight = kwargs.get('base_risk_weight')
        max_drawdown_tolerance = kwargs.get('max_drawdown_tolerance')

        # 识别风险资产
        risk_assets = [asset for asset in returns.columns if asset != risk_free_asset]

        print(f"简单CPPI控制 - 风险资产: {risk_assets}, 无风险资产: {risk_free_asset}")
        print(f"基础风险权重: {base_risk_weight:.1%}, 组合回撤容忍度: {max_drawdown_tolerance:.1%}")

        # 计算风险资产的等效回撤容忍度
        risk_asset_tolerance = max_drawdown_tolerance / base_risk_weight
        print(f"风险资产等效容忍度: {risk_asset_tolerance:.1%}")

        # 计算当前风险资产回撤
        current_drawdown = self._calculate_risk_asset_drawdown_for_simple_cppi(returns, risk_assets)
        print(f"当前风险资产回撤: {current_drawdown:.3%}")

        # 确定状态和目标仓位
        if current_drawdown <= -risk_asset_tolerance * 0.9:
            target_risk_weight = base_risk_weight * 0.25  # 大幅减仓：再减半
            state = "HEAVY_REDUCE"
        elif current_drawdown <= -risk_asset_tolerance * 0.7:
            target_risk_weight = base_risk_weight * 0.5  # 减仓：减半
            state = "REDUCE"
        elif current_drawdown <= -risk_asset_tolerance * 0.5:
            target_risk_weight = base_risk_weight  # 预警：不减仓
            state = "WARNING"
        else:
            target_risk_weight = base_risk_weight  # 正常：不减仓
            state = "NORMAL"

        print(f"CPPI状态: {state}, 目标风险权重: {target_risk_weight:.1%}")

        # 构建权重
        weights = pd.Series(0.0, index=returns.columns)

        # 分配风险资产权重（等权）  todo 不对，需要更改，risk assets不能只支持等权
        if len(risk_assets) > 0:
            risk_weight_per_asset = target_risk_weight / len(risk_assets)
            for asset in risk_assets:
                weights[asset] = risk_weight_per_asset

        # 剩余权重给无风险资产
        weights[risk_free_asset] = 1 - weights[risk_assets].sum()

        print(f"最终权重: {weights[risk_assets].sum():.1%}风险资产, {weights[risk_free_asset]:.1%}无风险资产")

        return weights

    def _calculate_risk_asset_drawdown_for_simple_cppi(self, returns, risk_assets):
        """计算风险资产组合的简单回撤"""
        if len(risk_assets) == 0:
            return 0.0

        # 获取风险资产收益率
        risk_returns = returns[risk_assets].fillna(0)

        # 计算等权组合收益率
        if len(risk_assets) > 1:
            portfolio_returns = risk_returns.mean(axis=1)
        else:
            portfolio_returns = risk_returns.iloc[:, 0]

        # 计算回撤
        nav = (1 + portfolio_returns).cumprod()
        running_max = nav.expanding().max()
        drawdown = (nav - running_max) / running_max

        current_drawdown = drawdown.iloc[-1]

        return current_drawdown

    @staticmethod
    def _identify_risk_free_assets(all_assets, risk_free_asset, base_weights):
        """
        识别风险资产和无风险资产
        """
        if risk_free_asset is None:
            # 如果没有指定无风险资产，所有资产都视为风险资产
            risk_assets = all_assets.tolist()
            risk_free_weight = 0.0
        else:
            # 分离风险资产和无风险资产
            risk_assets = [asset for asset in all_assets if asset != risk_free_asset]
            risk_free_weight = base_weights.get(risk_free_asset, 0.0)

        return risk_assets, risk_free_weight

    @staticmethod
    def _calculate_risk_asset_drawdown_metrics_for_cppi(returns, base_weights, portfolio_drawdown, lookback_drawdown, risk_assets):
        """
        计算回撤指标
        """
        if portfolio_drawdown is not None:
            # 使用传入的真实组合回撤
            current_drawdown = portfolio_drawdown
            max_recent_drawdown = portfolio_drawdown  # 简化处理，使用当前回撤
            print(f"使用真实组合回撤: {current_drawdown:.4f}")
        else:
            # 内部计算虚拟组合回撤
            if len(returns) < lookback_drawdown:
                recent_returns = returns
            else:
                recent_returns = returns.iloc[-lookback_drawdown:]

            # 只考虑风险资产计算回撤
            risk_asset_returns = recent_returns[risk_assets]
            risk_asset_weights = base_weights[risk_assets]

            if risk_asset_weights.sum() > 0:
                # 归一化风险资产权重
                portfolio_returns = (risk_asset_returns * risk_asset_weights).sum(axis=1)
            else:
                portfolio_returns = pd.Series(0.0, index=recent_returns.index)

            # 计算回撤
            cumulative_returns = (1 + portfolio_returns).cumprod()
            running_max = cumulative_returns.expanding().max()
            drawdown = (cumulative_returns - running_max) / running_max

            current_drawdown = drawdown.iloc[-1] if len(drawdown) > 0 else 0
            max_recent_drawdown = drawdown.min() if len(drawdown) > 0 else 0

            print(f"计算虚拟组合回撤 - 当前: {current_drawdown:.4f}, 近期最大: {max_recent_drawdown:.4f}")

        return current_drawdown, max_recent_drawdown

    @staticmethod
    def _calculate_cppi_dynamic_multiplier(current_drawdown, max_recent_drawdown,
                                           max_drawdown_tolerance, min_multiplier,
                                           max_multiplier, normal_multiplier):
        """
        根据回撤动态计算CPPI乘数
        """
        # 情况1: 回撤超过最大回撤容忍幅度，大幅降低风险暴露
        if current_drawdown <= -max_drawdown_tolerance:
            dynamic_multiplier = min_multiplier * 0.5
            reason = "当前回撤超过最大回撤容忍幅度，使用最小风险乘数*0.5"

        # 情况2: 当前回撤超过最大回撤容忍幅度70%，适度降低风险暴露
        elif current_drawdown <= -max_drawdown_tolerance * 0.7:
            dynamic_multiplier = min_multiplier
            reason = "当前回撤超过最大回撤容忍幅度70%，使用最小风险乘数"

        # 情况3: 当前回撤在最大回撤容忍度的30%-70%，使用正常乘数
        elif current_drawdown <= -max_drawdown_tolerance * 0.3:
            dynamic_multiplier = normal_multiplier
            reason = "当前回撤在最大回撤容忍度的30%-70%，使用正常风险乘数"

        # 情况4: 当前回撤在最大回撤容忍度的30%以下，可以增加风险暴露
        else:
            dynamic_multiplier = max_multiplier
            reason = "当前回撤在最大回撤容忍度的30%以下，使用最大风险乘数"

        print(f"动态乘数决策: {reason}, 乘数={dynamic_multiplier:.2f}")
        return dynamic_multiplier

    @staticmethod
    def _apply_cppi_mechanism(base_weights, risk_assets, risk_free_asset,
                              current_drawdown, max_drawdown_tolerance, multiplier):
        """
        应用基于回撤控制的变型CPPI机制

        Parameters:
        -----------
        base_weights : Series
            基础权重
        risk_assets : list
            风险资产列表
        risk_free_asset : str
            无风险资产名称
        current_drawdown : float
            当前回撤幅度（负数）
        max_drawdown_tolerance : float
            最大回撤容忍度
        multiplier : float
            CPPI乘数

        Returns:
        --------
        pd.Series : 调整后的权重
        """
        # 复制基础权重
        adjusted_weights = base_weights.copy()

        # 只对风险资产应用CPPI调整
        risk_asset_weights = base_weights[risk_assets]

        if risk_asset_weights.sum() > 0:
            # 基于回撤的风险暴露调整
            # 当前回撤幅度（取绝对值，方便计算）
            current_dd_abs = abs(current_drawdown)
            max_tolerance_abs = abs(max_drawdown_tolerance)

            print(f"回撤控制CPPI - 当前回撤: {current_dd_abs:.4f}, 容忍度: {max_tolerance_abs:.4f}")

            # 计算风险暴露比例
            if current_dd_abs <= max_tolerance_abs * 0.3:
                # 情况1: 回撤很小（<30%容忍度），全风险暴露
                risk_exposure = 1.0
                reason = "回撤很小（<30%容忍度），全风险暴露"

            elif current_dd_abs <= max_tolerance_abs * 0.7:
                # 情况2: 回撤中等（30%-70%容忍度），线性降低风险暴露
                risk_exposure = 1.0 - (current_dd_abs - max_tolerance_abs * 0.3) / (max_tolerance_abs * 0.4)
                risk_exposure = max(risk_exposure, 0.0)
                reason = f"回撤中等（30%-70%容忍度），线性降低风险暴露至{risk_exposure:.2f}"

            elif current_dd_abs <= max_tolerance_abs:
                # 情况3: 回撤较大（70%-100%容忍度），使用乘数机制
                # 安全垫 = 剩余容忍空间
                cushion = max_tolerance_abs - current_dd_abs
                risk_exposure = min(multiplier * cushion / max_tolerance_abs, 0.3)  # 限制最大30%暴露
                risk_exposure = max(risk_exposure, 0.0)
                reason = f"回撤较大（70%-100%容忍度），乘数机制调整至{risk_exposure:.2f}"

            else:
                # 情况4: 超过容忍度，最小风险暴露
                risk_exposure = 0.0
                reason = "超过容忍度，零风险暴露"

            print(f"风险暴露决策: {reason}")

            # 调整风险资产权重
            if risk_exposure < 1.0:
                # 降低风险资产暴露
                adjusted_risk_weights = risk_asset_weights * risk_exposure

                # 计算释放的权重
                released_weight = risk_asset_weights.sum() - adjusted_risk_weights.sum()

                # 更新风险资产权重
                for i, asset in enumerate(risk_assets):
                    adjusted_weights[asset] = adjusted_risk_weights.iloc[i] if hasattr(adjusted_risk_weights, 'iloc') else adjusted_risk_weights[i]

                # 更新无风险资产权重
                if risk_free_asset in adjusted_weights.index:
                    adjusted_weights[risk_free_asset] += released_weight
                    print(f"释放权重 {released_weight:.4f} 分配给无风险资产")

        # 确保权重和为1
        if abs(adjusted_weights.sum() - 1.0) > 1e-6:
            adjusted_weights = adjusted_weights / adjusted_weights.sum()

        return adjusted_weights

    def _log_cppi_debug_info(self, current_drawdown, max_recent_drawdown, dynamic_multiplier,
                             base_weights, adjusted_weights, risk_assets):
        """
        记录调试信息
        """
        print(f"\n=== 动态CPPI调试信息 ===")
        print(f"回撤指标 - 当前: {current_drawdown:.4f}, 近期最大: {max_recent_drawdown:.4f}")
        print(f"动态乘数: {dynamic_multiplier:.2f}")

        # 计算权重变化
        base_risk_weight = base_weights[risk_assets].sum()
        adjusted_risk_weight = adjusted_weights[risk_assets].sum()
        risk_weight_change = adjusted_risk_weight - base_risk_weight

        print(
            f"风险资产权重 - 基础: {base_risk_weight:.4f}, 调整后: {adjusted_risk_weight:.4f}, 变化: {risk_weight_change:+.4f}")

        # 显示主要资产权重变化
        print("主要资产权重变化:")
        for asset in risk_assets[:5]:  # 只显示前5个
            base_w = base_weights.get(asset, 0)
            adj_w = adjusted_weights.get(asset, 0)
            if base_w > 0.01 or adj_w > 0.01:  # 只显示权重较大的资产
                change = adj_w - base_w
                print(f"  {asset}: {base_w:.4f} -> {adj_w:.4f} ({change:+.4f})")

        print("=== 调试信息结束 ===\n")


    # ==================== 组合权重计算辅助方法 ====================
    @staticmethod
    def _get_covariance_matrix(returns, method='full'):
        """获取协方差矩阵"""
        if method == 'full':
            return returns.cov() * 252
        elif method == 'ledoit_wolf':
            lw = LedoitWolf()
            lw.fit(returns)
            cov_matrix = lw.covariance_ * 252
            return pd.DataFrame(cov_matrix, index=returns.columns, columns=returns.columns)
        elif method == 'oas':
            oas = OAS()
            oas.fit(returns)
            cov_matrix = oas.covariance_ * 252
            return pd.DataFrame(cov_matrix, index=returns.columns, columns=returns.columns)
        else:
            raise ValueError(f"未知的协方差矩阵计算方法: {method}")

    @staticmethod
    def _equal_risk_contribution(cov_matrix, **kwargs):
        """稳健的等风险贡献权重计算"""
        n_assets = len(cov_matrix)

        # 确保协方差矩阵是正定的
        min_eigenvalue = np.min(np.linalg.eigvals(cov_matrix))
        if min_eigenvalue <= 1e-8:
            cov_matrix = cov_matrix + np.eye(n_assets) * (abs(min_eigenvalue) + 1e-8)

        def portfolio_volatility(weights):
            return np.sqrt(weights.T @ cov_matrix @ weights)

        def risk_contribution(weights):
            port_vol = portfolio_volatility(weights)
            if port_vol < 1e-10:
                return np.ones(n_assets) / n_assets
            marginal_contrib = cov_matrix @ weights / port_vol
            return weights * marginal_contrib / port_vol

        def objective(weights):
            rc = risk_contribution(weights)
            # 使用相对差异的平方和
            target_rc = np.ones(n_assets) / n_assets
            relative_errors = (rc - target_rc) / target_rc
            return np.sum(relative_errors ** 2)

        # 约束和边界
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = tuple((1e-6, 1.0) for _ in range(n_assets))

        # 更好的初始权重：基于风险平价原则
        vols = np.sqrt(np.diag(cov_matrix))
        init_weights = 1 / vols
        init_weights = init_weights / init_weights.sum()

        # 优化
        result = minimize(
            objective, init_weights,
            method='SLSQP', bounds=bounds, constraints=constraints,
            options={'ftol': 1e-10, 'maxiter': 1000}
        )

        if result.success:
            # 验证风险贡献是否相等
            final_rc = risk_contribution(result.x)
            rc_std = np.std(final_rc)
            if rc_std > 0.01:  # 如果风险贡献差异太大
                print(f"警告: 风险贡献不均匀 (std={rc_std:.4f})")
            return result.x
        else:
            print(f"ERC优化失败，使用初始权重: {result.message}")
            return init_weights

    def _calculate_portfolio_volatility(self, returns, weights, covariance_method):
        """计算组合波动率"""
        cov_matrix = self._get_covariance_matrix(returns, covariance_method)
        return np.sqrt(weights.T @ cov_matrix @ weights)

    @staticmethod
    def _gradual_volatility_adjustment(current_vol, target_vol, adjustment_speed):
        """逐步调整波动率目标"""
        if current_vol <= target_vol:
            return target_vol
        else:
            return current_vol * (1 - adjustment_speed) + target_vol * adjustment_speed

    @staticmethod
    def _apply_weight_constraints(weights):
        """应用权重约束"""
        min_weight, max_weight = 0, 1
        constrained_weights = np.clip(weights, min_weight, max_weight)
        if constrained_weights.sum() > 0:
            constrained_weights = constrained_weights / constrained_weights.sum()
        return constrained_weights

    def _optimize_weights_for_target_vol(self, returns, base_weights, current_vol, target_vol, covariance_method, max_iter):
        """为目标波动率优化权重"""
        if current_vol <= target_vol:
            return base_weights

        weights = base_weights.copy()
        for i in range(max_iter):
            scaling_factor = target_vol / current_vol
            weights = weights * scaling_factor
            weights = self._apply_weight_constraints(weights)
            current_vol = self._calculate_portfolio_volatility(returns, weights, covariance_method)

            if abs(current_vol - target_vol) < 1e-4:
                break

        return weights


    # ==================== 辅助方法 ====================
    def _get_valid_periods(self, returns):
        """获取有效期间"""
        valid_periods = {}
        for asset in returns.columns:
            start_date = self.data_loader.asset_start_dates.get(asset)
            if start_date is not None:
                valid_returns = returns[asset][returns.index >= start_date]
                valid_periods[asset] = valid_returns.index
        return valid_periods

    # ==================== 相关性分析相关方法 ====================
    def _calculate_basic_statistics(self, returns):
        """计算基本统计信息"""
        stats_data = {}
        for asset in returns.columns:
            asset_returns = returns[asset]
            start_date = self.data_loader.asset_start_dates.get(asset)
            if start_date is not None:
                valid_returns = asset_returns[asset_returns.index >= start_date]
                if len(valid_returns) > 1:
                    stats_data[asset] = {
                        '年化收益': valid_returns.mean() * 252,
                        '年化波动率': valid_returns.std() * np.sqrt(252),
                        '夏普比率': valid_returns.mean() / valid_returns.std() * np.sqrt(
                            252) if valid_returns.std() > 0 else 0,
                        '最大回撤': self._calculate_single_asset_max_drawdown(valid_returns),
                        '偏度': valid_returns.skew(),
                        '峰度': valid_returns.kurtosis(),
                        '起始日期': start_date.date(),
                        '有效数据点数': len(valid_returns)
                    }
        return pd.DataFrame(stats_data).T

    @staticmethod
    def _calculate_single_asset_max_drawdown(returns):
        """计算单个资产的最大回撤"""
        if len(returns) == 0 or returns.isna().all():
            return 0
        cumulative_returns = (1 + returns).cumprod()
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        return drawdown.min()

    @staticmethod
    def _calculate_overlap_correlation(returns, valid_periods):
        """计算重叠期间的相关性"""
        assets = list(returns.columns)
        n_assets = len(assets)
        correlation_matrix = pd.DataFrame(np.eye(n_assets), index=assets, columns=assets)

        for i in range(n_assets):
            for j in range(i + 1, n_assets):
                asset_i, asset_j = assets[i], assets[j]
                if asset_i in valid_periods and asset_j in valid_periods:
                    overlap_start = max(valid_periods[asset_i].min(), valid_periods[asset_j].min())
                    overlap_end = min(valid_periods[asset_i].max(), valid_periods[asset_j].max())

                    if overlap_start <= overlap_end:
                        overlap_returns_i = returns[asset_i][
                            (returns.index >= overlap_start) & (returns.index <= overlap_end)]
                        overlap_returns_j = returns[asset_j][
                            (returns.index >= overlap_start) & (returns.index <= overlap_end)]

                        if len(overlap_returns_i) > 1 and len(overlap_returns_j) > 1:
                            correlation = overlap_returns_i.corr(overlap_returns_j)
                            correlation_matrix.loc[asset_i, asset_j] = correlation
                            correlation_matrix.loc[asset_j, asset_i] = correlation
        return correlation_matrix

    @staticmethod
    def _calculate_overlap_downside_correlation(returns, valid_periods):
        """计算下行相关性"""
        assets = list(returns.columns)
        n_assets = len(assets)
        downside_correlation = pd.DataFrame(np.eye(n_assets), index=assets, columns=assets)

        for i in range(n_assets):
            for j in range(i + 1, n_assets):
                asset_i, asset_j = assets[i], assets[j]
                if asset_i in valid_periods and asset_j in valid_periods:
                    overlap_start = max(valid_periods[asset_i].min(), valid_periods[asset_j].min())
                    overlap_end = min(valid_periods[asset_i].max(), valid_periods[asset_j].max())

                    if overlap_start <= overlap_end:
                        overlap_returns_i = returns[asset_i][
                            (returns.index >= overlap_start) & (returns.index <= overlap_end)]
                        overlap_returns_j = returns[asset_j][
                            (returns.index >= overlap_start) & (returns.index <= overlap_end)]

                        if len(overlap_returns_i) > 1 and len(overlap_returns_j) > 1:
                            downside_mask = (overlap_returns_i < 0) & (overlap_returns_j < 0)
                            downside_returns_i = overlap_returns_i[downside_mask]
                            downside_returns_j = overlap_returns_j[downside_mask]

                            if len(downside_returns_i) > 3:
                                correlation = downside_returns_i.corr(downside_returns_j)
                                downside_correlation.loc[asset_i, asset_j] = correlation
                                downside_correlation.loc[asset_j, asset_i] = correlation
        return downside_correlation

    @staticmethod
    def _calculate_downside_tail_correlation(returns, valid_periods, quantile=0.1):
        """计算下行尾部相关性"""
        assets = list(returns.columns)
        n_assets = len(assets)
        downside_tail_correlation = pd.DataFrame(np.eye(n_assets), index=assets, columns=assets)

        for i in range(n_assets):
            for j in range(n_assets):
                if i == j:
                    continue
                asset_i, asset_j = assets[i], assets[j]
                if asset_i in valid_periods and asset_j in valid_periods:
                    overlap_start = max(valid_periods[asset_i].min(), valid_periods[asset_j].min())
                    overlap_end = min(valid_periods[asset_i].max(), valid_periods[asset_j].max())

                    if overlap_start <= overlap_end:
                        overlap_returns_i = returns[asset_i][
                            (returns.index >= overlap_start) & (returns.index <= overlap_end)]
                        overlap_returns_j = returns[asset_j][
                            (returns.index >= overlap_start) & (returns.index <= overlap_end)]

                        if len(overlap_returns_i) > 1 and len(overlap_returns_j) > 1:
                            downside_tail_threshold_i = overlap_returns_i.quantile(quantile)
                            downside_tail_mask_i = (overlap_returns_i <= downside_tail_threshold_i)

                            downside_tail_returns_i = overlap_returns_i[downside_tail_mask_i]
                            downside_tail_returns_j = overlap_returns_j[downside_tail_mask_i]

                            if len(downside_tail_returns_i) > 3:
                                correlation = downside_tail_returns_i.corr(downside_tail_returns_j)
                                downside_tail_correlation.loc[asset_i, asset_j] = correlation
        return downside_tail_correlation

    @staticmethod
    def _calculate_upside_tail_correlation(returns, valid_periods, quantile=0.1):
        """计算上行尾部相关性"""
        assets = list(returns.columns)
        n_assets = len(assets)
        upside_tail_correlation = pd.DataFrame(np.eye(n_assets), index=assets, columns=assets)

        for i in range(n_assets):
            for j in range(n_assets):
                if i == j:
                    continue
                asset_i, asset_j = assets[i], assets[j]
                if asset_i in valid_periods and asset_j in valid_periods:
                    overlap_start = max(valid_periods[asset_i].min(), valid_periods[asset_j].min())
                    overlap_end = min(valid_periods[asset_i].max(), valid_periods[asset_j].max())

                    if overlap_start <= overlap_end:
                        overlap_returns_i = returns[asset_i][
                            (returns.index >= overlap_start) & (returns.index <= overlap_end)]
                        overlap_returns_j = returns[asset_j][
                            (returns.index >= overlap_start) & (returns.index <= overlap_end)]

                        if len(overlap_returns_i) > 1 and len(overlap_returns_j) > 1:
                            upside_tail_threshold_i = overlap_returns_i.quantile(1 - quantile)
                            upside_tail_mask_i = (overlap_returns_i >= upside_tail_threshold_i)

                            upside_tail_returns_i = overlap_returns_i[upside_tail_mask_i]
                            upside_tail_returns_j = overlap_returns_j[upside_tail_mask_i]

                            if len(upside_tail_returns_i) > 3:
                                correlation = upside_tail_returns_i.corr(upside_tail_returns_j)
                                upside_tail_correlation.loc[asset_i, asset_j] = correlation
        return upside_tail_correlation

    @staticmethod
    def _save_correlation_matrices_to_excel(stats_summary, correlation_matrix, downside_correlation,
                                            downside_tail_correlation, upside_tail_correlation, output_dir=None):
        """将所有相关性矩阵保存到Excel文件的不同工作表中"""
        if output_dir is None:
            output_dir = os.getcwd()

        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)

        # 生成文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"asset_correlation_analysis_{timestamp}.xlsx"
        filepath = os.path.join(output_dir, filename)

        try:
            with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
                # 1. 基本统计信息
                stats_summary.to_excel(writer, sheet_name='基本统计信息', float_format='%.4f')

                # 2. 完整相关性矩阵
                correlation_matrix.to_excel(writer, sheet_name='完整相关性矩阵', float_format='%.4f')

                # 3. 下行相关性矩阵
                downside_correlation.to_excel(writer, sheet_name='下行相关性矩阵', float_format='%.4f')

                # 4. 下行尾部相关性矩阵
                downside_tail_correlation.to_excel(writer, sheet_name='下行尾部相关性矩阵', float_format='%.4f')

                # 5. 上行尾部相关性矩阵
                upside_tail_correlation.to_excel(writer, sheet_name='上行尾部相关性矩阵', float_format='%.4f')

            print(f"相关性分析结果已保存到: {filepath}")
            return filepath

        except Exception as e:
            print(f"保存相关性矩阵到Excel时出错: {e}")
            return None


    # ==================== 显示方法 ====================
    @staticmethod
    def _display_stats_summary_tabulate(stats_summary):
        """显示统计摘要"""
        print(tabulate(stats_summary.round(4), headers='keys', tablefmt='grid'))

    @staticmethod
    def _display_top_correlations(correlation_matrix, top_n):
        """显示顶部相关性"""
        corr_pairs = []
        assets = correlation_matrix.columns
        for i in range(len(assets)):
            for j in range(i + 1, len(assets)):
                asset_i, asset_j = assets[i], assets[j]
                corr = correlation_matrix.loc[asset_i, asset_j]
                corr_pairs.append((asset_i, asset_j, corr))
        corr_pairs_sorted = sorted(corr_pairs, key=lambda x: x[2])
        print(tabulate(corr_pairs_sorted[:top_n], headers=['资产1', '资产2', '相关性'], tablefmt='grid'))

    @staticmethod
    def _display_top_tail_correlations(tail_correlation_matrix, top_n, tail_type):
        """显示顶部尾部相关性"""
        tail_corr_pairs = []
        assets = tail_correlation_matrix.columns
        for i in range(len(assets)):
            for j in range(len(assets)):
                if i != j:
                    asset_i, asset_j = assets[i], assets[j]
                    tail_corr = tail_correlation_matrix.loc[asset_i, asset_j]
                    tail_corr_pairs.append((asset_i, asset_j, tail_corr))
        tail_corr_pairs_sorted = sorted(tail_corr_pairs, key=lambda x: x[2], reverse=True)
        print(
            tabulate(tail_corr_pairs_sorted[:top_n], headers=['资产1', '资产2', f'{tail_type}相关性'], tablefmt='grid'))

    @staticmethod
    def _display_aligned_matrix_tabulate(matrix, title):
        """显示对齐的矩阵"""
        print(f"\n{title}:")
        matrix_rounded = matrix.round(4)
        print(tabulate(matrix_rounded, headers='keys', tablefmt='grid'))
