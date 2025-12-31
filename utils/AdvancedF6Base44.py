import matplotlib.pyplot as plt
from pathlib import Path
import importlib.util
import numpy as np
import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
# 方法1：推荐方式 - 使用项目根目录
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)  # 关键！

from data import DataProcess
from .DoubleDataSet import DoubleDataSet
from torch.utils.data import DataLoader
from .DataBuilderRoot import DataBuilderRoot
from .DoubleLstmModel import DoubleLstmModel
from utils.common import F6Base44Interval, F6Base44Min
from datetime import datetime

defaultFeatures = ['F1', 'F2', 'F3', 'F4', 'F6']
defaultLabel = 'F6Base44'

class AdvancedF6Base44(DataBuilderRoot):
    def __init__(self, lastId, featureName, label,title, sequence_size=8, batchsize=32):
        super().__init__(featureName, label, sequence_size, batchsize)
        self.Label = defaultLabel
        self.Features = defaultFeatures
        self.Document = ''
        self.Epochs = 2000
        self.Learn_rates = 0.0005
        self.LastId = lastId
        self.HiddenSize = 64
        self.NumLayers = 2
        self.TrainRatio = 0.8
        self.SequenceSze = 8
        self.Batchs = 4 * self.SequenceSze
        self.Seed = seed = 666
        self.Title = title          # 不包括 .py
        self.Document = f'{title}.py'
        self.ModelFile = f'{self.Title}_model.pth'
        self.Divisor = F6Base44Interval
        self.Subtrahend = F6Base44Min
        self.EvaluateId = lastId

     # 预测双精度数据的反向运算
    def inverse_transform(self, data):
        x = np.int64(self.Divisor * data + self.Subtrahend)
        return x
            
    def setHiddenSize(self, hidden_size): 
        self.hidden_size = hidden_size
    
    def setNumLayers(self, layers):
        self.NumLayers = layers

    def moduleBody(self, substandt=F6Base44Min, divisor=F6Base44Interval):
        start = datetime.now()
        dataLoader = DataBuilderRoot(self.Features, self.Label)
        dataLoader.setLearnRate(self.learn_rate)
        dataLoader.setHiddensize(self.HiddenSize)
        dataLoader.setTrainingRatio(self.TrainRatio)
        dataLoader.setScaler(F6Base44Interval, F6Base44Min)
        train_loader, test_loader, X_test, y_test = dataLoader.prepareTrainingData(self.LastId)
        preloader = dataLoader.getPredictingTensor()
        model, criterion, optimizer = dataLoader.builLstmModel(train_loader, self.hidden_size,num_layers=self.NumLayers)

        losses, test_losses = dataLoader.training(model, self.Epochs, train_loader, test_loader, criterion, optimizer, self.Document, self.NumLayers)
        # dataLoader.plot_loss_horizontal(losses, test_losses)

        predictions, actuals, std, mean_err = dataLoader.Predict(model, test_loader)
        # dataLoader.DrawTraining(predictions, actuals)

        training = datetime.now()
        print(f'训练时间：{training-start}')

        print(f'****************** 现在开始预测 **************** ')
        print(f'preloader: {preloader}')
        predict, raw = dataLoader.predictUpcoming( model, preloader)
        predict = predict.item()
        F6 = dataLoader.fromF6Base44ToF6(predict)
        print(f'预测值： {predict}, F6: {F6} -- {self.EvaluateId}')
        print(f'预测相对平均误差：{mean_err}, 预测均方误差：{std}')
                                                    
        dataLoader.postProcess(self.Document, predict, raw, mean_err, std, self.NumLayers, self.Seed,self.HiddenSize)
        model.saveTrainedModel(optimizer, mean_err, self.Title)

        
        return eval
            