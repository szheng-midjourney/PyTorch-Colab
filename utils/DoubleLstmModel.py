import numpy as np
import random
import torch
import torch.nn as nn
import os
import matplotlib.pyplot as plt

class DoubleLstmModel(nn.Module): 
    def __init__(self, input_size, num_classes=1, hidden_size=64, num_layers=1, dropout_rate = 0.3): 
        super(DoubleLstmModel, self).__init__()
        self.LearnRate = 0.001
        self.dropout_rate = dropout_rate  # 改名为 dropout_rate
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        
        # LSTM 层
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                           batch_first=True, 
                           dropout=self.dropout_rate if num_layers > 1 else 0)
        
        # Dropout 层
        self.dropout_layer = nn.Dropout(self.dropout_rate)  # 改名为 dropout_layer
        
        # 全连接层
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # 确保模型权重与输入类型一致
        if x.dtype == torch.float64:
            # 将模型权重临时转换为 float64
            self.double()
        # 检查维度：如果是 2D，添加 batch 维度
        if x.dim() == 2:
            x = x.unsqueeze(0)  # 从 (seq_len, features) 变为 (1, seq_len, features)
        batch_size = x.shape[0]
        device = x.device
        
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, 
                        dtype=x.dtype, device=device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size,
                        dtype=x.dtype, device=device)
        
        out, _ = self.lstm(x, (h0, c0))
        out = out[:, -1, :]
        out = self.dropout_layer(out)
        out = self.fc(out)
        return out
    # def forward(self, x):
    #     # 初始化隐藏状态，使用与输入相同的数据类型
    #     batch_size = x.shape[0]  # 安全，不会被覆盖
    
    #     h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, 
    #                     dtype=x.dtype, device=x.device)
    #     c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, 
    #                     dtype=x.dtype, device=x.device)
    
    #     # h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, dtype=x.dtype, device=x.device)
    #     # c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, dtype=x.dtype, device=x.device)
    #     out, _ = self.lstm(x, (h0, c0))
    #     out = out[:, -1, :]
    #     out = self.dropout_layer(out)
    #     out = self.fc(out)
     
    #     # LSTM 前向传播
    #     # out, _ = self.lstm(x, (h0, c0))
    #     return out
    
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