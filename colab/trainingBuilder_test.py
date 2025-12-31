from pathlib import Path
import importlib.util
import sys
import os
import torch
import numpy as np
from datetime import datetime

# 方法1：推荐方式 - 使用项目根目录
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)  # 关键！

from utils.TrainingBuilder import TrainingBuilder
from utils.common import set_seed
from utils.common import F6Base44Interval, F6Base44Min   

device = torch.device('cpu')
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # 屏蔽所有 GPU
set_seed(seed=2666) 

#===================== 开始训练模型 ======================= 
start = datetime.now()
colfeatures = ['F1', 'F2', 'F3', 'F4','F5','F6']
collabel = 'F6Base44'
document = f'trainingBuilder_test'

dataprocessor = TrainingBuilder(colfeatures, collabel)
dataprocessor.setDivisor(F6Base44Interval, F6Base44Min) 
#dataprocessor.setNumLayers(6)
num_layers = dataprocessor.getNumLayers()
hidden_size = dataprocessor.getHiddenSize()
seed=2666

train_loader, test_loader, X_test, y_test, X_predict= dataprocessor.prepareTrainingData(colfeatures, collabel, rows=4356)

model, criterion, optimizer = dataprocessor.builLstmModel(train_loader, hiddensize=64, num_layers=2, dropout=0.03)

epochs = 1000
train_losses, test_losses = dataprocessor.training(model, epochs, train_loader,test_loader, criterion, optimizer, title='training_test', NumLayers=2)
print(f'Training completed. Final train loss: {train_losses[-1]}, Final test loss: {test_losses[-1]}')

dataprocessor.plot_loss_horizontal(train_losses, test_losses)
predict_loader = torch.DoubleTensor(X_test).to(device)  
predictions, actuals, std, mean_err = dataprocessor.Predict(model, test_loader)
dataprocessor.DrawTraining(predictions, actuals)

min_loss = np.min(test_losses)
mean_loss = np.mean(test_losses)
loss_std = np.std(test_losses)
training = datetime.now()
print(f'训练时间：{training-start}')

print(f'****************** 现在开始预测 **************** ')

predict, raw = dataprocessor.predictUpcoming( model, predict_loader)
#predict = predict.item()
print(f'预测值： {predict}')
print(f'预测相对平均误差：{mean_err}, 预测均方误差：{std}')
dataprocessor.postProcess(document, predict, raw, mean_err, std, num_layers, seed,hidden_size, mean_err)
