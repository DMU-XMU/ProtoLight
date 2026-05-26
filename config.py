class Config:
    PRESS_LIGHT = False
    PPO = False
    GRID_WIDTH = 14 - 1 # 进口车道数,除去一个仅右转车道
    GRID_NUM = 30
    GRID_LENGTH = 8
    MAX_GREEN_DURATION = 40
    MAX_RED_DURATION = 60

    YELLOW_DURATION = 3


    # Size of observation
    # observation的维度，
    DIM_OF_OBSERVATION = GRID_WIDTH * GRID_NUM * 2 
    DIM_OF_ACTION_PHASE = 4

    # The dimension of reward
    DIM_OF_REWARD = 2
    
    MIN_DURATION = 3
    MAX_DURATION = 19
    DIM_OF_ACTION_DURATION = MAX_DURATION - MIN_DURATION + 1
    if PRESS_LIGHT:
        DIM_OF_OBSERVATION = 28 + 4 # 各车道车辆数+当前相位
    if PPO:
        DIM_OF_OBSERVATION = GRID_WIDTH * GRID_NUM * 2 + 4

    # The dimension of action space
    DIM_SUB_ACTION_MASK = 24
    DIM_OF_ACT = 3


    # The input dimension of samples on the learner from Reverb varies depending on the algorithm used.
    # For instance, the dimension for Target-DQN is 1128,
    # learner上reverb样本的输入维度, 注意不同的算法维度不一样, 比如示例代码中target_dqn的维度是1128
    # **注意**，此项必须正确配置，应该与definition.py中的NumpyData2SampleData函数数据对齐，否则可能报样本维度错误
    SAMPLE_DIM = 2 * DIM_OF_OBSERVATION + 8


    SOFTMAX = False
    if PPO:
        SOFTMAX = True

    # Algorithm Config
    # 算法的配置
    GAMMA = 0.9
    EPSILON = 0.1
    LR = 5e-4

    START_EPSILON_GREEDY = 1.0
    END_EPSILON_GREEDY = 0.1
    EPSILON_DECAY = 0.995
    LAMBDA = 0.8
    NUMB_HEAD = 2
    TARGET_UPDATE_FREQ = 10

    N_STEP = 1

    BUFFER_SIZE = 1024
    BATCH_SIZE = int(BUFFER_SIZE // 4)
    ALPHA = 0.6
    BETA = 0.4
    END_BETA = 1.0
    BETA_GROWTH = 0.9995
    PRIOR_EPS = 1e-6

    # Environment Config
    # 环境配置
    END_FRAME = 2000
    TRUNCATED_STEP = 10
    MAX_V_NUM = 250
    MODEL_POOL_CAPACITY = 10
    DUMP_FREQ = 3 # 训练3步保存一次模型

    # Meta Training Config
    # 元训练配置
    T_THETA = 500
    BATCH_SIZE_TASK = 2
    META_BATCH_SIZE = int(BUFFER_SIZE // 2)
    TOTAL_TASK_NUM = 3

    # frap Config
    # frap配置
    DIRECTION_INPUT_DIM = [3, 3, 1, 2, 1, 1, 1, 1]
    # 按某个方向车道数量分割:面向南直行3，向北直行3，向东直行1， 向西直行2， 向南左转1，向北左转1，向东左转1，向西左转1，最后有一条纯面向西右转不考虑

    # intinsic reward coef
    ETA = 0.1

    SEED = 42

