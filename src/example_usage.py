import os
import pandas as pd
from src.bucketing_allocator import AssetDataLoader, AssetRiskEvaluator, AssetBucketingAllocator, AssetBucketingConfig


# ==================== 使用示例 ====================

def example_usage():
    """使用示例"""
    # ======================= 手动设置：路径与文件名设置 ==============================
    # 获取脚本所在目录的绝对路径
    script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # 设置数据目录和输出目录
    data_dir = os.path.join(script_dir, 'data', 'asset_data')
    output_dir = os.path.join(script_dir, 'data', 'backtest_results')
    # 确保输出目录存在
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    data_name = 'Asset_Data_Clean.xlsx'
    data_path = os.path.join(data_dir, data_name)

    # 读取数据
    header_data = pd.read_excel(data_path, nrows=2, header=None)
    asset_names = header_data.iloc[1].tolist()
    data = pd.read_excel(data_path, header=2, names=asset_names)

    # 确保第一列是日期列
    if data.columns[0] != 'date':
        new_columns = ['date'] + data.columns[1:].tolist()
        data.columns = new_columns

    # ======================= 代码参数设置 ==============================

    # 1. 创建数据加载器
    data_loader = AssetDataLoader(data, '20160101')

    # 2. 创建风险评价器
    risk_evaluator = AssetRiskEvaluator(data_loader)

    # 3. 分析资产相关性
    # correlation_results = risk_evaluator.analyze_asset_relationships(top_n=10, output_dir=output_dir)

    # 4. 创建资产配置器
    allocator = AssetBucketingAllocator(risk_evaluator)

    # 5. 运行回测
    # 资产分组1
    asset_bucketing = {}
    asset_bucketing['万得中长期纯债型指数'] = ['万得中长期纯债型指数']  # 每个bucket只包含一个资产
    asset_bucketing['中证红利全收益'] = ['中证红利全收益']  # 每个bucket只包含一个资产
    bucket_config1 = AssetBucketingConfig(
        config_name='bond_dividend',
        asset_bucketing=asset_bucketing,
        weight_method_within_bucketing='equal_weight',
        weight_method_between_bucketing='risk_parity',
        lookback_window=250 * 5
    )

    # 资产分组2
    asset_bucketing = {}
    asset_bucketing['万得中长期纯债型指数'] = ['万得中长期纯债型指数']
    asset_bucketing['中证全指全收益'] = ['中证全指全收益']
    asset_bucketing['SGE黄金9999'] = ['SGE黄金9999']
    bucket_config2 = AssetBucketingConfig(
        config_name='bond_equity_gold',
        asset_bucketing=asset_bucketing,
        weight_method_within_bucketing='equal_weight',
        weight_method_between_bucketing='risk_parity',
        lookback_window=250 * 5
    )

    # 资产分组3
    asset_bucketing = {}
    asset_bucketing['Earning_Outperform_Expect'] = ['中证全指全收益']
    asset_bucketing['Earning_Underperform_Expect'] = ['万得中长期纯债型指数', 'SGE黄金9999']
    asset_bucketing['Inflation_Outperform_Expect'] = ['SGE黄金9999']
    asset_bucketing['Inflation_Underperform_Expect'] = ['万得中长期纯债型指数', 'SGE黄金9999']
    bucket_config3 = AssetBucketingConfig(
        config_name='earning_inflation_allocation',
        asset_bucketing=asset_bucketing,
        weight_method_within_bucketing='equal_weight',
        weight_method_between_bucketing='risk_parity',
        lookback_window=250 * 5
    )

    # 资产分组4
    # 固定权重配置
    fixed_weights = {
        '万得中长期纯债型指数': 0.4,
        '中证全指全收益': 0.2,
        'SGE黄金9999': 0.4
    }
    asset_bucketing = {}
    asset_bucketing['中证全指全收益'] = ['中证全指全收益']
    asset_bucketing['万得中长期纯债型指数'] = ['万得中长期纯债型指数']
    asset_bucketing['SGE黄金9999'] = ['SGE黄金9999']
    bucket_config4 = AssetBucketingConfig(
        config_name='bond4_gold4_equity2',
        asset_bucketing=asset_bucketing,
        weight_method_within_bucketing='equal_weight',
        weight_method_between_bucketing='fixed_weight',
        lookback_window=250 * 5,
        fixed_bucket_weights=fixed_weights  # 传递固定权重参数
    )
    # 资产分组5
    # 固定权重配置
    fixed_weights = {
        '万得中长期纯债型指数': 0.4,
        'SGE黄金9999': 0.4,
        '中证红利全收益': 0.2,
    }
    asset_bucketing = {}
    asset_bucketing['中证红利全收益'] = ['中证红利全收益']
    asset_bucketing['万得中长期纯债型指数'] = ['万得中长期纯债型指数']
    asset_bucketing['SGE黄金9999'] = ['SGE黄金9999']

    bucket_config5 = AssetBucketingConfig(
        config_name='bond4_gold4_dividend2',
        asset_bucketing=asset_bucketing,
        weight_method_within_bucketing='equal_weight',
        weight_method_between_bucketing='fixed_weight',
        lookback_window=250 * 5,
        fixed_bucket_weights=fixed_weights  # 传递固定权重参数
    )

    # 资产分组6 - 固定权重 + CPPI策略
    fixed_weights = {
        '万得中长期纯债型指数': 0.9,
        '中证红利全收益': 0.1,
    }
    asset_bucketing = {}
    asset_bucketing['中证红利全收益'] = ['中证红利全收益']
    asset_bucketing['万得中长期纯债型指数'] = ['万得中长期纯债型指数']

    bucket_config6 = AssetBucketingConfig(
        config_name='bond9_dividend1_cppi',
        asset_bucketing=asset_bucketing,
        weight_method_within_bucketing='equal_weight',
        weight_method_between_bucketing='drawdown_control_cppi',
        lookback_window=250 * 5,
        # CPPI策略参数 - 根据新代码调整
        risk_free_asset='万得中长期纯债型指数',  # 必选参数，放在前面
        base_weight_method='fixed_weight',
        min_multiplier=1,
        normal_multiplier=1.5,  # 注意参数顺序：min, normal, max
        max_multiplier=2.0,
        lookback_drawdown=120,
        drawdown_method='risk_asset',
        max_drawdown_tolerance=0.015, # 回撤容忍
        # 固定权重参数
        fixed_bucket_weights=fixed_weights
    )

    # 资产分组7 - 固定权重
    fixed_weights = {
        '万得中长期纯债型指数': 0.95,
        '中证红利全收益': 0.05,
    }
    asset_bucketing = {}
    asset_bucketing['中证红利全收益'] = ['中证红利全收益']
    asset_bucketing['万得中长期纯债型指数'] = ['万得中长期纯债型指数']

    bucket_config7 = AssetBucketingConfig(
        config_name='bond95_dividend05',
        asset_bucketing=asset_bucketing,
        weight_method_within_bucketing='equal_weight',
        weight_method_between_bucketing='fixed_weight',
        lookback_window=250 * 5,
        # 固定权重参数
        fixed_bucket_weights=fixed_weights
    )

    # 资产分组8 - 配置使用新的简单CPPI策略
    bucket_config8 = AssetBucketingConfig(
        config_name='bond95_dividend05_simple_cppi_001',
        asset_bucketing={
            '中证红利全收益': ['中证红利全收益'],
            '万得中长期纯债型指数': ['万得中长期纯债型指数']
        },
        weight_method_within_bucketing='equal_weight',
        weight_method_between_bucketing='drawdown_control_cppi_on_fixed_risk_asset_weight',
        lookback_window=250 * 5,
        # 简单CPPI参数
        risk_free_asset='万得中长期纯债型指数',
        base_risk_weight=0.05,  # 5%基础风险权重
        max_drawdown_tolerance=0.01  # 2%组合最大回撤容忍度
    )

    # 资产分组9 - 固定权重
    fixed_weights = {
        '万得中长期纯债型指数': 0.95,
        'MSCI中国A股': 0.05,
    }
    asset_bucketing = {}
    asset_bucketing['万得中长期纯债型指数'] = ['万得中长期纯债型指数']
    asset_bucketing['MSCI中国A股'] = ['MSCI中国A股']
    bucket_config9 = AssetBucketingConfig(
        config_name='bond95_msci05',
        asset_bucketing=asset_bucketing,
        weight_method_within_bucketing='equal_weight',
        weight_method_between_bucketing='fixed_weight',
        lookback_window=250 * 5,
        # 固定权重参数
        fixed_bucket_weights=fixed_weights
    )

    # 资产分组10 - 配置使用新的简单CPPI策略
    bucket_config10 = AssetBucketingConfig(
        config_name='bond95_msci05_simple_cppi_001',
        asset_bucketing={
            'MSCI中国A股': ['MSCI中国A股'],
            '万得中长期纯债型指数': ['万得中长期纯债型指数']
        },
        weight_method_within_bucketing='equal_weight',
        weight_method_between_bucketing='drawdown_control_cppi_on_fixed_risk_asset_weight',
        lookback_window=250 * 5,
        # 简单CPPI参数
        risk_free_asset='万得中长期纯债型指数',
        base_risk_weight=0.05,  # 5%基础风险权重
        max_drawdown_tolerance=0.01  # 2%组合最大回撤容忍度
    )

    # 添加配置
    allocator.add_bucketing_strategy_config(bucket_config1)
    allocator.add_bucketing_strategy_config(bucket_config2)
    allocator.add_bucketing_strategy_config(bucket_config3)
    allocator.add_bucketing_strategy_config(bucket_config4)
    allocator.add_bucketing_strategy_config(bucket_config5)
    allocator.add_bucketing_strategy_config(bucket_config6)
    allocator.add_bucketing_strategy_config(bucket_config7)
    allocator.add_bucketing_strategy_config(bucket_config8)
    allocator.add_bucketing_strategy_config(bucket_config9)
    allocator.add_bucketing_strategy_config(bucket_config10)

    # 6. 回测参数配置
    backtest_params = {
            'start_dt': '20170101',
            'rebalance_freq': 'W',
            'transaction_cost': 0.000
        }

    # 运行回测
    simple_results = allocator.run(
        config_name="bond95_dividend05_simple_cppi_001",  # 调用不同的策略配置
        backtest_params=backtest_params,
        output_dir=output_dir
    )

    # 7. 分析结果
    performance = allocator.analyze_backtest_results()

    return data_loader, risk_evaluator, allocator, performance


if __name__ == "__main__":
    data_loader, risk_evaluator, allocator, performance = example_usage()
    # example_cppi_parameter_calculation()
