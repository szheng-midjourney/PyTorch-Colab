from DoubleModule.DataBuilderRoot import *
from datetime import datetime
from DoubleModule.general_Constrants import *


device = torch.device('cpu')
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # 屏蔽所有 GPU
set_seed(seed=566) 

seed = 566
lastId = 4356 # 预测目标 
labelName = 'F5Base44'
Features = ['F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F5Base44']   #['F5Base44']     #['F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F5Base44']

epochs = 2000
rate = 0.0005
hidden_size = 64
num_layers = 2
train_ratio = 0.8
sequence_size = 8
batchsize = 4 * sequence_size
title = f'F5-Double.py'
model_file ='F5-Double_model.pth'
document = f'F:\\MachineLearnings\\WinLottory\\{title}'

start = datetime.now()
dataLoader = DataBuilderRoot(Features, labelName)
dataLoader.setTrainingRatio(train_ratio)
dataLoader.setScaler(F5BaseInterval, F5BaseMin)
dataLoader.setLearnRate(rate)
dataLoader.setHiddensize(hidden_size)

train_loader, test_loader, X_test, y_test = dataLoader.prepareTrainingData(lastId)
                                            
model, criterion, optimizer = dataLoader.builLstmModel(train_loader,num_layers=num_layers)

losses, test_losses = dataLoader.training(model, epochs, train_loader, test_loader, criterion, optimizer, title)
dataLoader.plot_loss_horizontal(losses, test_losses)

predictions, actuals, std, mean_err = dataLoader.Predict(model, test_loader)
dataLoader.DrawTraining(predictions, actuals)

min_loss = np.min(test_losses)
mean_loss = np.mean(test_losses)
loss_std = np.std(test_losses)
training = datetime.now()
print(f'训练时间：{training-start}')

modelfile = model.saveTrainedModel(optimizer, mean_loss, 'F5-Double')
print(f'****************** 现在开始预测 **************** ')
preloader = dataLoader.getPredictingTensor()
predict, raw = dataLoader.predictUpcoming( model, preloader)
predict = predict.item()
print(f'预测值： {predict}') 
F5 = dataLoader.fromF5Base44ToF5(predict)
print(f'预测的乐透彩-F5: {F5:.3f}')
print(f'预测相对平均误差：{mean_err}, 预测均方误差：{std}')
dataLoader.postProcess(document, predict, raw, mean_err, std, num_layers, seed)


