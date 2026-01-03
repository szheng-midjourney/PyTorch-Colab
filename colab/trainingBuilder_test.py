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

theseed=2666
device = torch.device('cpu')
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # 屏蔽所有 GPU
set_seed(seed=theseed) 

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

train_loader, test_loader, X_test, y_test, X_predict= dataprocessor.prepareTrainingData(colfeatures, collabel, rows=4356)
predictTensor = torch.DoubleTensor(X_predict).to(device)
print(f'预测张量形状：{predictTensor.shape}, | X_predict.shape: {X_predict.shape}')  #预测张量形状：(1, 6)
model, criterion, optimizer = dataprocessor.builLstmModel(train_loader, hiddensize=64, num_layers=2, dropout_rate=0.03)
model.saveTrainedModel(optimizer, 1.0, document)
epochs = 2000
train_losses, test_losses = dataprocessor.training(model, epochs, train_loader,test_loader, criterion, optimizer, title='training_test', NumLayers=2)
print(f'Training completed. Final train loss: {train_losses[-1]}, Final test loss: {test_losses[-1]}')

dataprocessor.plot_loss_horizontal(train_losses, test_losses)
predictions, actuals, std, mean_err = dataprocessor.Predict(model, test_loader)
dataprocessor.DrawTraining(predictions, actuals)

min_loss = np.min(test_losses)
mean_loss = np.mean(test_losses)
loss_std = np.std(test_losses)
training = datetime.now()
print(f'训练时间：{training-start}')

print(f'****************** 现在开始预测 **************** ')
print(f'预测数据：{X_predict}') #For unbatched 2-D input, hx and cx should also be 2-D but got (3-D, 3-D) tensors
predict, raw = dataprocessor.predictUpcoming( model, X_predict)
print(f'预测值{predict}')
print(f'预测相对平均误差：{mean_err}, 预测均方误差：{std}')

dataprocessor.postProcess(document, predict, raw, mean_err, std, num_layers, theseed,hidden_size, mean_err)
