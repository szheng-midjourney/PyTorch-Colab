import numpy as np
import random
import torch
import torch.nn as nn
import os
import matplotlib.pyplot as plt

class DoubleLstmModel(nn.Module): 
    def __init__(self, input_size, num_classes=1, hidden_size=64, num_layers=1): 
        super(DoubleLstmModel, self).__init__()
        self.LearnRate = 0.001
        self.dropout = 0.3
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        # LSTM 层（在多层LSTM之间添加dropout）
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                           batch_first=True, dropout=self.dropout if num_layers > 1 else 0)
        
        # 额外的 dropout 层
        self.dropout = nn.Dropout(self.dropout)
        
        # 全连接层
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # 初始化隐藏状态，使用与输入相同的数据类型
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, dtype=x.dtype, device=x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, dtype=x.dtype, device=x.device)
        # LSTM 前向传播
        out, _ = self.lstm(x, (h0, c0))
        
        # 取最后一个时间步的输出
        out = out[:, -1, :]
        
        # 应用 dropout
        out = self.dropout(out)
        
        # 全连接层
        out = self.fc(out)
        return out
    
    def getDoubleLstmModelNumLayers(self):
        return self.num_layers
    
    def getDoubleLstmModelHiddens(self):
        return self.hidden_size
        
    def saveTrainedModel(self, optimizer, loss, title):
        modelfile = f'{title}_model.pth'
        torch.save(self, modelfile)  # 直接保存整个模型对象
        torch.save({
                        'model_state_dict': self.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'loss': loss,
                    }, modelfile)   
         
        return modelfile		
    
    # 载入模型文件
    def loadModel(self, model_file, model, optimizer):
        if os.path.exists(model_file):  # 载入模型参数
            checkpoint = torch.load(model_file, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])  # 加载保存的参数
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print(f'我们使用模型文件: {model_file} ！！！')
        else:
            print(f'{model_file} does not exist')    