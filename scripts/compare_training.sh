#!/bin/bash
# 训练对比脚本 - 对比不同配置的训练效果

set -e  # 遇到错误立即退出

echo "=================================================="
echo "RNN 训练对比实验"
echo "=================================================="
echo ""

# 颜色输出
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 创建结果目录
RESULTS_DIR="./training_results"
mkdir -p $RESULTS_DIR

echo -e "${BLUE}实验 1: 基线配置（原始设置）${NC}"
echo "- Optimizer: SGD"
echo "- Learning Rate: 1e-4"
echo "- Epochs: 10"
echo "- Mode: Teacher Forcing"
echo ""

cargo run --release -- train \
    --artifact-dir $RESULTS_DIR/baseline \
    2>&1 | tee $RESULTS_DIR/baseline.log

cargo run --release -- infer \
    --artifact-dir $RESULTS_DIR/baseline \
    --steps 100 \
    --png $RESULTS_DIR/baseline_inference.png

echo -e "${GREEN}✓ 基线训练完成${NC}"
echo ""

# ================================================

echo -e "${BLUE}实验 2: 改进配置 - Teacher Forcing${NC}"
echo "- Optimizer: Adam (需要手动修改代码)"
echo "- Learning Rate: 1e-3"
echo "- Epochs: 50"
echo "- Mode: Teacher Forcing"
echo ""
echo -e "${YELLOW}注意: 这个实验需要先修改代码切换到 Adam 优化器${NC}"
echo -e "${YELLOW}按 Enter 继续，或 Ctrl+C 取消${NC}"
read

cargo run --release -- train \
    --artifact-dir $RESULTS_DIR/improved_tf \
    --epochs 50 \
    2>&1 | tee $RESULTS_DIR/improved_tf.log

cargo run --release -- infer \
    --artifact-dir $RESULTS_DIR/improved_tf \
    --steps 100 \
    --png $RESULTS_DIR/improved_tf_inference.png

echo -e "${GREEN}✓ 改进配置（TF）训练完成${NC}"
echo ""

# ================================================

echo -e "${BLUE}实验 3: 改进配置 - Autoregressive${NC}"
echo "- Optimizer: Adam"
echo "- Learning Rate: 1e-3"
echo "- Epochs: 50"
echo "- Mode: Autoregressive"
echo "- Gamma: 0.95"
echo ""

cargo run --release -- train \
    --artifact-dir $RESULTS_DIR/improved_ar \
    --autoregressive \
    --gamma 0.95 \
    --epochs 50 \
    2>&1 | tee $RESULTS_DIR/improved_ar.log

cargo run --release -- infer \
    --artifact-dir $RESULTS_DIR/improved_ar \
    --steps 100 \
    --png $RESULTS_DIR/improved_ar_inference.png

echo -e "${GREEN}✓ 改进配置（AR）训练完成${NC}"
echo ""

# ================================================

echo -e "${BLUE}实验 4: 长期预测测试（200 步）${NC}"
echo ""

for exp in baseline improved_tf improved_ar; do
    echo "测试 $exp..."
    cargo run --release -- infer \
        --artifact-dir $RESULTS_DIR/$exp \
        --steps 200 \
        --png $RESULTS_DIR/${exp}_long_inference.png
done

echo -e "${GREEN}✓ 长期预测测试完成${NC}"
echo ""

# ================================================

echo "=================================================="
echo -e "${GREEN}所有实验完成！${NC}"
echo "=================================================="
echo ""
echo "结果保存在: $RESULTS_DIR/"
echo ""
echo "文件列表:"
ls -lh $RESULTS_DIR/
echo ""
echo "查看训练日志:"
echo "  - 基线: $RESULTS_DIR/baseline.log"
echo "  - 改进TF: $RESULTS_DIR/improved_tf.log"
echo "  - 改进AR: $RESULTS_DIR/improved_ar.log"
echo ""
echo "查看推理结果图:"
echo "  - 基线: $RESULTS_DIR/baseline_inference.png"
echo "  - 改进TF: $RESULTS_DIR/improved_tf_inference.png"
echo "  - 改进AR: $RESULTS_DIR/improved_ar_inference.png"
echo ""
echo "查看长期预测图:"
echo "  - 基线: $RESULTS_DIR/baseline_long_inference.png"
echo "  - 改进TF: $RESULTS_DIR/improved_tf_long_inference.png"
echo "  - 改进AR: $RESULTS_DIR/improved_ar_long_inference.png"
echo ""

# 简单的性能对比（提取最终损失）
echo "=================================================="
echo "训练损失对比（从日志中提取）:"
echo "=================================================="
echo ""

if [ -f $RESULTS_DIR/baseline.log ]; then
    echo "基线配置:"
    grep -i "loss" $RESULTS_DIR/baseline.log | tail -3 || echo "  未找到损失信息"
fi
echo ""

if [ -f $RESULTS_DIR/improved_tf.log ]; then
    echo "改进配置 - Teacher Forcing:"
    grep -i "loss" $RESULTS_DIR/improved_tf.log | tail -3 || echo "  未找到损失信息"
fi
echo ""

if [ -f $RESULTS_DIR/improved_ar.log ]; then
    echo "改进配置 - Autoregressive:"
    grep -i "loss" $RESULTS_DIR/improved_ar.log | tail -3 || echo "  未找到损失信息"
fi
echo ""

echo "=================================================="
echo "建议："
echo "1. 用图片查看器对比三组推理结果图"
echo "2. 关注长期预测（200步）的表现差异"
echo "3. Autoregressive 模式应该在长期预测上表现更好"
echo "4. 如果效果不理想，参考 TRAINING_RECOMMENDATIONS.md"
echo "=================================================="
