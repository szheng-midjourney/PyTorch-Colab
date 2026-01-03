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
from datetime import datetime
import pandas as pd

class TrainingBuilder(DataBuilderRoot):
    def __init__(self, featureName, label, epochs=2000, batchsize=32, sequence_size=8, hidden_size=64, numlayers=1, learnrate=0.0005, trainratio=0.8):
        super().__init__(featureName, label, epochs, batchsize, sequence_size, hidden_size, numlayers, learnrate, trainratio)

    def buildTrainingData(self, featureName, label, rows):
        self.featureName = featureName
        self.label = label  
        dataprocessor = DataProcess.DataProcess()
        features = dataprocessor.Read_features_rows(self.featureName, num_rows=rows)
        labels = dataprocessor.Read_Labels_rows(self.label, num_rows=rows)  
        labels = labels.reshape(-1,1)      
        dataIds = dataprocessor.read_Id_row('DataId', num_rows=rows)
        evaluate = dataprocessor.Read_AIModel_data(self.label, dataIds)
        self.setEvaluateId(dataIds)
        self.setFeaturesData(features)
        self.setLabelsData(labels)
        self.setDataIds(dataIds)
        self.setEvaluates(evaluate) 
        referenceLabel = dataprocessor.Query_Reference_data(dataIds+1, self.label)
        if referenceLabel is not None:
            self.setReferenceLabel(torch.DoubleTensor([referenceLabel]))
        else:
            self.setReferenceLabel(torch.DoubleTensor([0.0]))

        return features, labels, dataIds, evaluate
    
    # 构造训练数据格式
    def Construct_training_data(self, scaled_features, scaled_labels):
        xs = []
        ys = []
        window_size = self.WindowSize

        for i in range(window_size, len(scaled_labels)): # i 的取值在 0 ~ scaled_labels的长度-1
            c = scaled_features[i - window_size:i]
            xs.append(c) #最后索引最大只会是 （scaled_labels的长度-1） - pace_length
                                                        #假设window_size= 8
            ys.append(scaled_labels[i])

        X = np.array(xs)            
        y = np.array(ys)
        self.Xshape = X.shape  
        self.yshape = y.shape         
        return X, y           

    # 划分双精度训练集和测试集：
    def ConstructDataLoader(self, X, y):
        train_size = int(len(X) * self.trainRatio)
        X_test = X[train_size:]
        y_test = y[train_size:]
        train_dataset = DoubleDataSet(X, y)
        test_dataset  = DoubleDataSet(X_test, y_test)
        
        X_predict = X[-1]  # 取最后一行数据进行预测
        # 要确保 shuffle=False。这样预测数据才能保证一致性                 
        train_loader = DataLoader(train_dataset, batch_size=self.BATCH_SIZE, shuffle=False)
        test_loader  = DataLoader(test_dataset, batch_size=self.BATCH_SIZE, shuffle=False)  
          
        return train_loader, test_loader, X_test, y_test, X_predict
    
    # 集成数据生成训练数据全过程
    def prepareTrainingData(self, featureName, label, rows):
        features, labels, dataIds, evaluate = self.buildTrainingData(featureName, label, rows) 
        print(f'特征数据形状: {features.shape}, 标签数据形状: {labels.shape}, 数据Id: {dataIds}, 评估值: {evaluate} ')
        self.setFeaturesData(features)
        self.setLabelsData(labels)  
        self.setDataIds(dataIds)  
        self.setEvaluates(evaluate)  
        X, y   = self.Construct_training_data(features, labels)
        train_loader, test_loader, X_test, y_test, X_predict = self.ConstructDataLoader(X, y)
        return train_loader, test_loader, X_test, y_test, X_predict

    # 构建 LSTM 模型
    def builLstmModel(self, train_loader, hiddensize,num_layers=1, dropout_rate=0.01):      
            self.hidden_size = hiddensize
            self.NumLayers = num_layers
            
            input_size = train_loader.dataset[0][0].shape[1]  
            print(f'输入特征维度: {input_size}')
            model = DoubleLstmModel(input_size, num_classes=1,hidden_size=hiddensize, num_layers=num_layers).double() 
            criterion = nn.MSELoss()        # nn.CrossEntropyLoss() nn.HuberLoss()  # 对异常值更鲁棒的损失函数
            
            optimizer = optim.AdamW(model.parameters(), lr=self.learn_rate, weight_decay=1e-4)
            return model, criterion, optimizer
    
    def training(self, model, epochs, train_loader, test_loader, criterion,optimizer, title): 
        NumLayers = self.getNumLayers()
        self.epochs =  epochs              
        train_losses = []
        test_losses = []
        model = model.double()
        print("开始训练模型...")
        for epoch in range(epochs):
            # 训练阶段
            model.train()
            train_loss = []
            batch_count = 0

            for batch_idx, (batch_x, batch_y) in enumerate(train_loader):
                
                batch_x = batch_x.double()
                batch_y = batch_y.double()
                # print(f'batch_x.shape: {batch_x.shape}, batch_y.shape: {batch_y.shape}')  # 调试信息
                optimizer.zero_grad()
                outputs = model(batch_x).double()

                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                train_loss.append(loss.item())

            # 测试阶段
            model.eval()
            test_loss = 0
            with torch.no_grad():
                for batch_idx, (batch_x, batch_y) in enumerate(test_loader):
                    batch_x = batch_x.double()
                    outputs = model(batch_x)
                    
                    loss = criterion(outputs, batch_y)
                    test_loss += loss.item()
            
            avg_train_loss = np.sum(train_loss) / len(train_loader)
            avg_test_loss = np.sum(test_loss) / len(test_loader)
            train_losses.append(avg_train_loss)
            test_losses.append(avg_test_loss)
                        
            if (epoch + 1) % 20 == 0:
                print(f'Epoch [{epoch+1}/{epochs}], Train Loss: {avg_train_loss:.10f}, Test Loss: {avg_test_loss:.10f} | ir= {self.learn_rate} | {title} | layers={NumLayers} | hedden_size={self.hidden_size} | 窗口：{self.WindowSize}')
        
        return train_losses, test_losses
    
    # 双精度测试集预测， 提供评估之用
    def Predict(self, model, data_loader):
        model = model.double()
        model.eval()
        predictions = []
        actuals = []
        delta = []
        with torch.no_grad():
            for data, targets in data_loader:
                data = data.double()
                targets = targets.double()
                outputs = model(data)
                t = self.inverse_transform(outputs.numpy())
                y = self.inverse_transform(targets.numpy())
                predictions.extend(outputs.numpy())
                actuals.extend(targets.numpy())
                s = np.absolute((t - y)/y).flatten() 
                delta.extend(s)
        arr = np.array(delta)              
        mean_err = np.mean(arr)
        std = np.std(arr) 
        return np.array(predictions), np.array(actuals), std, mean_err
    
    def saveTrainedModel(self, model, optimizer, loss, title):
        modelfile = f'{title}_model.pth'
        torch.save({
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'loss': loss,
                    }, modelfile)   
         
    
    # 载入模型文件
    def loadModel(self, model_file, model, optimizer):
        if os.path.exists(model_file):  # 载入模型参数
            checkpoint = torch.load(model_file, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])  # 加载保存的参数
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print(f'我们使用模型文件: {model_file} ！！！')
        else:
            print(f'{model_file} does not exist')  

    # 双精度未来预测. X_predict 必须是二维的 [窗口， 特征数], 因为没有象 Predictor那样批量处理
    def predictUpcoming(self, model, X_predict):
        model = model.double()        
        prediction =0
        model.eval()
        with torch.no_grad():
            # 准备输入数据
            outputs = model(X_predict)   # outputs: tensor([[0.7690]], dtype=torch.float64)   
            prediction = self.inverse_transform(outputs.numpy()).flatten()        
        return prediction, outputs.numpy()
    
    # 显示 预测结果       (document,predict, raw, mean_loss, loss_std,seed, hidden_size)
    def postProcess(self, document, predict, raw,mean_loss, loss_std,num_layers,seed,hiddenSize,meanErr):
        winval = self.getEvaluates()      # 长整数标签值
        doubleval = self.getReferenceLabel().item() # 双精度标签值
        if doubleval > 0 :
            realx = np.abs(doubleval - raw) * 100 / doubleval
            realx = realx.flatten()
            realy = np.abs(winval - predict) * 100 / winval
            print(f'长整数相对误差：{realy} %')    
            print(f'双精度标签值: {doubleval}, 预测双精度值: {raw.flatten()}')
            print(f'双精度相对误差：{realx} %, 测试集相对误差%: {meanErr}')
            
        print(f'预测的数据：{predict}, 实际值: {winval}, 平均绝对误差(MRE): {mean_loss}')
        self.SaveResuts(document, predict, winval,loss_std, mean_loss,realy,num_layers,seed,hiddenSize, meanErr) 

    # 保存训练/测试结果于数据库 document, predict, winval,loss_std, mean_loss,realy,num_layers,seed,hidden_size
    def SaveResuts(self, modulename, PredictValue, WinningValue, std, mean_loss,relErr, num_layers, seed,hiddenSize,meanErr):        
        today = datetime.today().strftime("%Y-%m-%d")
        resultFile = f'TrainResults-{today}.csv'
        data = [{  # 注意这里的方括号
            'TrainDate': today,
            'ProgramName': f'{modulename}',
            'FeatureName': f'{self.FeatureName}',
            'LabelName': f'{self.LabelName}',
            'TrainEpochs': self.epochs,
            'EvaluateLottoryId': self.getEvaluateId(),
            'EvaluateVal': WinningValue,
            'PredictValue': PredictValue,
            'Std': std,
            'MRE': mean_loss, 
            'HiddenSize': hiddenSize,
            'Num_Layers': num_layers,
            'LearnRate': self.learn_rate,
            'Seed': seed,
            'SequenceSize': self.WindowSize,
            'MAPE': f'{meanErr:.4f}'
        }]
        df = pd.DataFrame(data)
        df.to_csv(resultFile, mode='w', index=True)

    # 图示训练损失
    def plot_loss_horizontal(self, losss, train_loss):
        plt.figure(figsize=(14,8))
        plt.subplot(1, 2, 1)
        plt.plot(losss, label='learn loss', color='blue')
        plt.subplot(1, 2, 2)
        plt.plot(train_loss, label='test loss', color='red')
        # 设置图表标题和坐标轴标签
        plt.title('Training Error')
        plt.xlabel('Epoch')
        plt.ylabel('Error')
        plt.legend()
        plt.tight_layout()        
        plt.show() 

    # 图示测试集
    def DrawTraining(self, train_predictions, labels):
        plt.figure(figsize=(16,8))
        plt.title('Target value Prediction with LSTM')
        plt.xlabel('Time')
        plt.ylabel('Lottory')
        plt.plot(labels, label='Actual Lottory', color='blue')
        plt.plot(train_predictions, label='Train Predictions', color='orange', alpha=0.7)
        plt.legend()
        plt.show()