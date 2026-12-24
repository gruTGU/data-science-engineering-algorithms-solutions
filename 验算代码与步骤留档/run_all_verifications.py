# -*- coding: utf-8 -*-
"""
《数据科学算法基础》第 1—10 章课后习题 Python 总控验算脚本
顺序运行 ch01_verify.py ~ ch10_verify.py，执行全部 assert 校验并保存汇总结果。
"""

import json
import os
import sys

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
if CUR_DIR not in sys.path:
    sys.path.insert(0, CUR_DIR)

from ch01_verify import solve_ch01
from ch02_verify import solve_ch02
from ch03_verify import solve_ch03
from ch04_verify import solve_ch04
from ch05_verify import solve_ch05
from ch06_verify import solve_ch06
from ch07_verify import solve_ch07
from ch08_verify import solve_ch08
from ch09_verify import solve_ch09
from ch10_verify import solve_ch10


def main():
    runners = [
        ("ch01", solve_ch01),
        ("ch02", solve_ch02),
        ("ch03", solve_ch03),
        ("ch04", solve_ch04),
        ("ch05", solve_ch05),
        ("ch06", solve_ch06),
        ("ch07", solve_ch07),
        ("ch08", solve_ch08),
        ("ch09", solve_ch09),
        ("ch10", solve_ch10),
    ]
    summary = {}
    for name, fn in runners:
        res = fn()
        summary[name] = res
        print(f"[PASS] {name}_verify.py")

    out_path = os.path.join(CUR_DIR, "verification_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nAll 10 chapters verified successfully! Summary written to: {out_path}")


if __name__ == "__main__":
    main()
