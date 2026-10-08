#!/usr/bin/env bash
# EntQuery C++ 引擎构建
#
# 这是什么：
#   scripts/p4_hybrid_geom.py（Python 原型）的 C++ 逐位移植 —— numpy 2.5.0 语义
#   （RNG / loadtxt / skyline / GEMM 全部 bitwise 一致）。
#   results/exp_plan_20260926.xlsx 中 Ours 的全部数字（effect_d / effect_n cpp_realign /
#   p4_lam_sens / sprt_delta 系列 p4geom_*.csv）均由 build/test_replay 产出。
#
# 来源与溯源：
#   代码抽取自 cpp/replay/（2026-09-26 定稿版，2026-10-07 抽出独立成目录）。
#   Python 原型（对照基准）：scripts/p4_hybrid_geom.py。
#   逐位验证 fixture（ref_rng / ref / ref_l3 / ref_sky，~660MB）已随原目录删除
#   （2026-10-07）；需要重新验证时用 scripts/cpp_port/dump_{rng,skyline}_ref.py 重生成。
#
# 用法（主入口）：
#   build/test_replay <name> <data.txt> --out <csv> [--trials 100] [--thetas 0.15]
#                     [--arm lam2] [--particles 100000] [--seed 42] [--qmax 120]
#                     [--skybin <bin>] [--par N]
#   CSV 列：trial,arm,theta,questions,votes,correct,n_wrong,n_resample
#   种子流与 Python 完全一致（pertrial 派生，--par 并行结果逐位不变）。
set -e
cd "$(dirname "$0")"
mkdir -p build

CXX=${CXX:-c++}
COMMON="-O2 -std=c++17 -ffp-contract=off -Isrc"

# 主入口：重放引擎（xlsx 中 Ours 数据源）
$CXX $COMMON tests/test_replay.cpp src/rng_np.cpp -o build/test_replay -framework Accelerate

# 逐位一致性自测（numpy 2.5.0 基准；运行需 cpp/replay/tests/ref* fixture）
$CXX -O2 -std=c++17 -Isrc tests/test_rng.cpp src/rng_np.cpp -o build/test_rng
$CXX $COMMON tests/test_blas.cpp -o build/test_blas -framework Accelerate
$CXX -O2 -std=c++17 tests/test_skyline.cpp -o build/test_skyline

echo "Built:"
echo "  build/test_replay   # 主入口：重放引擎，产 p4geom 风格 CSV"
echo "  build/test_rng      # 自测：RNG 层与 numpy 逐位一致（PASS 72/72 为预期）"
echo "  build/test_blas     # 自测：GEMM/GEMV 逐位一致"
echo "  build/test_skyline  # 自测：skyline 与 Python 逐字节一致（用法: test_skyline <data.txt> <out.bin>）"
