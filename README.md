# Apollo追逃游戏 - QMIX实现（改进版）

基于阿波罗尼斯圆的多智能体追逃游戏，使用QMIX算法训练追捕者策略。

## 主要改进

### 1. 算法改进
- ✅ **完整的QMIX实现**：参考MARL项目，使用RNN处理部分可观测
- ✅ **正交初始化**：提高训练稳定性
- ✅ **Double Q-learning**：减少过估计
- ✅ **梯度裁剪**：防止梯度爆炸

### 2. 训练改进
- ✅ **合理的初始化**：确保不会过早捕获（初始距离20-25）
- ✅ **完整的日志系统**：TensorBoard可视化
- ✅ **模型保存/加载**：支持断点续训
- ✅ **早停机制**：达到95%胜率自动停止

### 3. 可视化改进
- ✅ **多种可视化模式**：单episode、动画、训练曲线
- ✅ **GIF生成**：方便展示结果
- ✅ **实时训练监控**：TensorBoard实时查看

## 项目结构

```
apollo_improved/
├── algorithms/          # 算法实现（阿波罗尼斯圆、邻居识别等）
├── env/                # 环境定义
├── rl/                 # QMIX实现
│   ├── qmix.py        # 主QMIX类
│   ├── agent_network.py  # RNN智能体网络
│   ├── mixing_network.py # 混合网络
│   └── replay_buffer.py  # 经验回放池
├── utils/              # 工具函数
│   ├── config.py      # 配置参数
│   └── logger.py      # 日志记录
├── experiments/        # 实验脚本
│   ├── train_qmix.py  # 训练脚本
│   └── visualize.py   # 可视化脚本
├── models/             # 保存的模型
├── logs/               # TensorBoard日志
└── results/            # 可视化结果

```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 1. 训练

```bash
# 训练4v1场景
python experiments/train_qmix.py --n_pursuers 4

# 从检查点恢复训练
python experiments/train_qmix.py --n_pursuers 4 --resume models/4v1_episode_10000
```

### 2. 查看训练过程

```bash
# 启动TensorBoard
tensorboard --logdir=logs

# 在浏览器打开 http://localhost:6006
```

### 3. 可视化

```bash
# 可视化单个episode
python experiments/visualize.py --model_path models/4v1_best --mode episode

# 生成动画
python experiments/visualize.py --model_path models/4v1_best --mode animation

# 绘制训练曲线
python experiments/visualize.py --mode curves --log_dir logs/4v1_20240304_120000
```

## 配置参数

主要参数在 `utils/config.py` 中：

```python
# 环境参数
MAX_STEPS = 100          # 最大步数
CAPTURE_RADIUS = 1.0     # 捕获半径
MIN_INIT_DIST = 20.0     # 最小初始距离

# 训练参数
N_EPISODES = 50000       # 训练轮数
EPSILON_DECAY = 20000    # epsilon衰减步数
LR = 5e-4                # 学习率

# QMIX参数
BUFFER_SIZE = 100000     # 经验池大小
BATCH_SIZE = 32          # 批量大小
```

## 预期结果

根据配置和实验经验：

- **前1000 episode**：随机探索，奖励波动大，步数在40-60之间
- **1000-5000 episode**：开始学习合围策略，步数逐渐减少到30-40
- **5000-10000 episode**：策略稳定，步数收敛到20-30，胜率提升到80%+
- **10000+ episode**：策略成熟，步数稳定在15-25，胜率90%+

## 常见问题

### Q1: 训练太慢？
- 减少 `N_EPISODES`
- 增加 `EVAL_INTERVAL` 和 `SAVE_INTERVAL`
- 使用GPU（自动检测）

### Q2: 收敛太慢或不收敛？
- 检查初始距离是否合理（20-25）
- 调整学习率 `LR`
- 增加 `EPSILON_DECAY`

### Q3: 捕获太快/太慢？
- 调整 `CAPTURE_RADIUS`
- 调整初始距离范围

## 参考文献

1. QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning
2. 原项目的阿波罗尼斯圆算法实现

## 作者

改进版实现，基于原Apollo项目

## 许可证

MIT License
