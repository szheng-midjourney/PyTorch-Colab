import torch
import numpy as np
import random   

C0 = 1          # for F1
C1 = 44         # F2
C2 = 1936       # F3
C3 = 85184      # F4
C4 = 3748096    # F5
C5 = 164916224  # F6

# 常数
F6Base44Max = 8264898312
F6Base44Min = 1008584457

F5BaseMax = 184003336
F5BaseMin = 19087113

F4BaseMax = 4094728
F4BaseMin = 346633

F3BaseMin = 5897
F3BaseMax = 91080

F2BaseMin = 89
F2BaseMax = 2024

F1BaseMin = 1
F1BaseMaX = 1980

LottoryDivisor = 43
F2BaseInterval = 1935.0
F2BaseMin = 89.0
F3BaseInterval = 85183.0
F3BaseMin = 5897.0
F4BaseInterval = 3748095.0
F4BaseMin = 346633.0
F5BaseInterval = 164916223.0
F5BaseMin = 19087113.0
F6Base44Interval = 7256313855.0
F6Base44Min = 1008584457.0


 #1. 最先设置随机种子（在所有随机操作前）
def set_seed(seed=42):
    torch.manual_seed(seed)          # PyTorch 的 CPU 随机种子
    torch.cuda.manual_seed_all(seed) # PyTorch 的 GPU 随机种子
    np.random.seed(seed)             # NumPy 的随机种子
    random.seed(seed)                # Python 内置随机种子
    torch.backends.cudnn.deterministic = True  # 固定 cuDNN 的行为
    torch.backends.cudnn.benchmark = False     # 关闭自动优化    


def fromF6Base44ToF6(x):
    y = x / C5
    return y + 6

def fromF5Base44ToF5(x):
    y = x / C4     
    return y + 5

def fromF4Base44ToF4(x):
    y = x / C3
    return y + 4   

def fromF3Base44ToF3(x):
    y = x // C2
    return y + 3 

def fromF2Base44ToF2(x):
    y = x // C1
    return y + 2

def getSubstant(label):
    if label == 'F1':
        return 1
    if label== 'F2':
        return 2
    if label == 'F3':
        return 3
    if label == 'F4':
        return 4
    if label == 'F5':
        return 5
    if label == 'F6':
        return 6

    else:
        return 0    