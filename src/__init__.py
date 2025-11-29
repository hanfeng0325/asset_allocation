"""
Asset Allocation Framework

A professional quantitative asset allocation framework supporting multiple
strategies including risk parity, CPPI drawdown control, and bucketing allocation.
"""

__version__ = "0.1.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

from .data_loader import AssetDataLoader
from .risk_evaluator import AssetRiskEvaluator
from .bucketing_allocator import (
    AssetBucketingConfig,
    AssetBucketingAllocator,
    CPPIParameterCalculator
)
from .utils import date2str, str2date, shift_trading_days

__all__ = [
    "AssetDataLoader",
    "AssetRiskEvaluator",
    "AssetBucketingConfig",
    "AssetBucketingAllocator",
    "CPPIParameterCalculator",
    "date2str",
    "str2date",
    "shift_trading_days",
]