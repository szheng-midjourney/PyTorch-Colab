# 方法1：推荐方式 - 使用项目根目录
import sys
import os
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)  # 关键！

from project_modules import DoublePredictors
from project_modules.DoubleDataSet import *
from project_modules import DataBuilderRoot
from project_modules.general_Constrants import *
from project_modules.DataBuilderRoot import set_seed
import torch
import os

device = torch.device('cpu')
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # 屏蔽所有 GPU
set_seed(seed=2666) 

predictor = DoublePredictors('F2', 4356, title='Double-F2')
predictor.setNumLayers(2)
predictor.setHiddenSize(64)
predictor.moduleBody(substandt=2)

# for id in [4357]:      # [4358, 4359, 4360]:[4363, 4364 4365]
#     for label in ['F6']:       #['F1', 'F2', 'F3', 'F4', 'F5', 'F6']:  # 4357	2025-11-26	11	23	28	30	44	45	42
#         predictor = DoublePredictors(label, 4357, title='Double-F2-F1')
#         predictor.setNumLayers(4)
#         predictor.setHiddenSize(256)
#         sub = getSubstant(label)
#         predictor.moduleBody(substandt=sub)

