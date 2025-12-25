# 修复记录：未使用的配置参数

## 问题发现

在代码审查中发现了两个被定义但从未实际使用的配置参数：

### 1. `grad_clip_norm` - 梯度裁剪参数未应用

**位置**: `src/train.rs` 中的 `TrainingConfig`

```rust
#[config(default = 1.0)]
pub grad_clip_norm: f64,
```

**问题**: 
- 参数被定义并有默认值，但在训练过程中从未被使用
- `LearnerBuilder` 没有调用任何梯度裁剪相关的方法
- 对于 RNN 训练来说，梯度裁剪是防止梯度爆炸的重要技术

**原因**: 
- Burn 框架的 `LearnerBuilder` 没有直接的 `.grad_clipping()` 方法
- `SgdConfig` 优化器配置也不支持梯度裁剪参数

**状态**: ⚠️ 暂未修复
- 添加了 TODO 注释说明情况
- 需要考虑以下解决方案之一：
  1. 切换到支持梯度裁剪的优化器（如 `AdamConfig`）
  2. 在 `TrainStep` 实现中手动实现梯度裁剪
  3. 使用 Burn 的 `GradientsParams` API 进行自定义梯度处理

### 2. `TrainingMode::Autoregressive` - 自回归模式从未激活

**位置**: `src/rnn.rs` 中的 `TrainingMode` 枚举

```rust
pub enum TrainingMode {
    #[default]
    TeacherForcing,
    Autoregressive,  // ❌ 从未被使用
}
```

**问题**:
- 实现了完整的 autoregressive 模式逻辑（在 `forward_k_steps` 中）
- 但 `train.rs` 中总是使用 `TrigBatcher::default()`
- `TrainingParams::default()` 总是返回 `TeacherForcing` 模式
- 导致 autoregressive 代码路径永远不会被执行

**影响**:
- **Teacher Forcing** (当前行为):
  - ✅ 训练更快、更稳定
  - ❌ "曝光偏差"问题：模型从未学会处理自己的预测误差
  - ❌ 训练和推理行为不一致
  
- **Autoregressive** (未使用的模式):
  - ✅ 训练和推理行为一致
  - ✅ 提高多步预测准确度
  - ❌ 训练速度较慢，可能不稳定

## 解决方案

### ✅ 已实现的修复

#### 1. 添加配置参数到 `TrainingConfig`

```rust
#[config(default = false)]
pub use_autoregressive: bool,

#[config(default = 0.9)]
pub loss_decay_gamma: f32,
```

#### 2. 修改 `train.rs` 使用可配置的 `TrigBatcher`

```rust
let training_mode = if config.use_autoregressive {
    TrainingMode::Autoregressive
} else {
    TrainingMode::TeacherForcing
};

let batcher = TrigBatcher {
    training_params: TrainingParams {
        mode: training_mode,
        loss_decay_gamma: config.loss_decay_gamma,
    },
};
```

#### 3. 添加命令行参数

```bash
# 使用 teacher forcing（默认）
cargo run -- train

# 使用 autoregressive 模式
cargo run -- train --autoregressive

# 自定义 K-step 损失衰减系数
cargo run -- train --autoregressive --gamma 0.95
```

## 使用建议

### 选择训练模式

**推荐先使用 Teacher Forcing**:
1. 训练一个基础模型，快速验证架构和数据
2. 观察训练曲线和收敛速度

**然后尝试 Autoregressive**:
1. 如果多步预测性能不理想，切换到 autoregressive
2. 可能需要降低学习率或增加训练轮数
3. 适合需要长期预测的任务

### Gamma 参数调整

`loss_decay_gamma` 控制 K-step 损失中不同时间步的权重：

- `gamma = 1.0`: 所有时间步权重相同
- `gamma = 0.9` (默认): 近期预测权重更高，符合多数场景
- `gamma < 0.9`: 更强调短期准确性
- `gamma > 0.9`: 对长期预测给予更多关注

权重计算公式: `[γ⁰, γ¹, γ², ..., γᴷ⁻¹]`（归一化后）

## 后续工作

### 高优先级
- [ ] 实现梯度裁剪功能（防止梯度爆炸）
- [ ] 添加训练模式切换的实验对比
- [ ] 在文档中添加性能基准测试

### 中优先级  
- [ ] 添加混合训练策略（前期 teacher forcing，后期 autoregressive）
- [ ] 实现 scheduled sampling（逐步从 teacher forcing 过渡到 autoregressive）
- [ ] 添加更多训练指标（如不同时间步的单独损失）

### 低优先级
- [ ] 添加配置文件支持，避免长命令行参数
- [ ] 实现训练恢复功能（checkpoint resume）

## 测试验证

运行以下命令验证修复：

```bash
# 编译检查
cargo check

# 测试 teacher forcing 模式
cargo run -- train --epochs 2

# 测试 autoregressive 模式  
cargo run -- train --autoregressive --epochs 2

# 测试推理
cargo run -- infer --steps 100
```

## 参考资料

- **Teacher Forcing**: Bengio et al. (2015) "Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks"
- **Exposure Bias**: Ranzato et al. (2015) "Sequence Level Training with Recurrent Neural Networks"
- **Burn Framework**: https://github.com/tracel-ai/burn