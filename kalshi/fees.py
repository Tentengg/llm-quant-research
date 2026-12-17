"""Kalshi 交易手续费（按官方手续费表的公式；系数以 series 元数据里的 fee_multiplier 为准）。

taker 手续费 = roundup_to_cent( 0.07 × 系数 × C × P × (1 − P) )
maker 手续费（只对 fee_type 含 maker_fees 的系列收取）= roundup_to_cent( 0.0175 × 系数 × C × P × (1 − P) )
C = 合约数，P = 成交价（美元，0–1）。每笔订单向上取整到 1 美分。
"""
from __future__ import annotations

import math

import numpy as np

TAKER_RATE = 0.07
MAKER_RATE = 0.0175


def order_fee(price, contracts: int = 10, rate: float = TAKER_RATE, multiplier=1.0):
    """一笔订单的总手续费（美元）。price / multiplier 可以是数组。"""
    p = np.asarray(price, dtype=float)
    raw = rate * np.asarray(multiplier, dtype=float) * contracts * p * (1 - p)
    # 先四舍五入到 1e-9 防止浮点误差把 0.0700000001 进位成 0.08
    return np.ceil(np.round(raw * 100, 9)) / 100


def per_contract_fee(price, contracts: int = 10, rate: float = TAKER_RATE, multiplier=1.0):
    return order_fee(price, contracts, rate, multiplier) / contracts


if __name__ == "__main__":
    for p in (0.02, 0.05, 0.10, 0.30, 0.50, 0.70, 0.90, 0.95, 0.98):
        f1 = float(per_contract_fee(p, 1))
        f10 = float(per_contract_fee(p, 10))
        f100 = float(per_contract_fee(p, 100))
        print(f"P={p:.2f}  每张手续费: 1张单 {f1:.4f}  10张单 {f10:.4f}  100张单 {f100:.4f}"
              f"  占成本 {f10/p:6.2%}（10张）  占最大盈利 {f10/(1-p):6.2%}")
    assert math.isclose(float(order_fee(0.5, 100)), 1.75)
    assert math.isclose(float(order_fee(0.5, 1)), 0.02)
