# utils/config.py
"""
严格遵循文献规范版配置：解决不收敛与梯度僵死问题
"""


class Config:
    # ==================== 运动参数 ====================
    VP = 6.0
    VE = 3.0
    ALPHA = VE / VP
    DT = 1.0

    # ==================== 环境参数 ====================
    MAX_STEPS = 100
    CAPTURE_RADIUS = 1.0
    AREA_THRESHOLD = 0.5
    MAP_SIZE = 50.0

    # 恢复中远距离。强制追捕者必须经过约30步的长途奔袭，
    # 才能收集到“如何压缩阿波罗尼斯圆主导区域”的有效经验，避免开局秒杀。
    MIN_INIT_DIST = 15.0
    MAX_INIT_DIST = 20.0

    # ==================== QMIX参数 ====================
    # 扩大经验池和Batch Size，保证梯度的平稳
    BUFFER_SIZE = 50000
    BATCH_SIZE = 64
    GAMMA = 0.99
    LR = 5e-4

    RNN_HIDDEN_DIM = 64
    QMIX_HIDDEN_DIM = 32
    HYPER_HIDDEN_DIM = 64

    GRAD_CLIP = 10.0
    USE_GRAD_CLIP = True

    # 改回多智能体强化学习最稳定的软更新机制(Soft Update)
    TARGET_UPDATE_INTERVAL = 2000
    USE_HARD_UPDATE = False
    TAU = 0.005

    USE_DOUBLE_Q = True

    # 放缓探索率衰减。10万步的衰减约等于前3000个Episode都在逐渐学习。
    # 保证在Epsilon降到最低之前，网络已经见识过足够多的逃跑路线。
    EPSILON_START = 1.0
    EPSILON_END = 0.01
    EPSILON_DECAY = 100000

    USE_ORTHOGONAL_INIT = True
    USE_RNN = False

    # ==================== 训练参数 ====================
    N_EPISODES = 20000
    EVAL_INTERVAL = 100
    SAVE_INTERVAL = 2000
    LOG_INTERVAL = 100

    EARLY_STOP_THRESHOLD = 0.95
    EARLY_STOP_PATIENCE = 10

    VIS_INTERVAL = 5000
    VIS_EPISODES = 3

    SEED = 42

    # 奖励缩放比例
    REWARD_SCALE = 0.01

    @classmethod
    def get_epsilon(cls, step):
        epsilon = cls.EPSILON_START - (cls.EPSILON_START - cls.EPSILON_END) * min(step / cls.EPSILON_DECAY, 1.0)
        return max(epsilon, cls.EPSILON_END)

    @classmethod
    def get_lr(cls, step):
        return cls.LR

    @classmethod
    def print_config(cls):
        print("\n" + "=" * 60)
        print("配置参数（强效收敛修复版）")
        print("=" * 60)
        print(f"环境参数: MIN_INIT_DIST={cls.MIN_INIT_DIST}, MAX_INIT_DIST={cls.MAX_INIT_DIST}")
        print(f"网络更新: USE_HARD_UPDATE={cls.USE_HARD_UPDATE}, TAU={cls.TAU}")
        print(f"学习控制: LR={cls.LR}, EPSILON_DECAY={cls.EPSILON_DECAY} steps")
        print(f"训练总轮数: N_EPISODES={cls.N_EPISODES}")
        print("=" * 60 + "\n")