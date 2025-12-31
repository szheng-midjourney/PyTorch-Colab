from DoubleModule.DataBuilderRoot import *
from datetime import datetime
from DoubleModule.general_Constrants import *


device = torch.device('cpu')
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # 屏蔽所有 GPU
set_seed(seed=666) 

seed = 666
lastId = 4359 # 预测目标 
#Features = ['F1', 'F2', 'F3', 'F4', 'F5', 'F6']   # ['F5']     #['F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F5Base44'] ['F5Base44']   #
Features = ['F6Base44']  
labelName = 'F6Base44'
epochs = 2000
rate = 0.0005
hidden_size = 64
num_layers = 2
train_ratio = 0.8
sequence_size = 3
batchsize = 32  # 4 * sequence_size
title = f'F6-Double.py'
model_file ='F6-Double_model.pth'
document = f'F:\\MachineLearnings\\WinLottory\\{title}'

start = datetime.now()
dataLoader = DataBuilderRoot(Features, labelName)
dataLoader.setTrainingRatio(train_ratio)
dataLoader.setWindowSize(sequence_size)
dataLoader.setScaler(F6Base44Interval, F6Base44Min)
dataLoader.setLearnRate(rate)
dataLoader.setHiddensize(hidden_size)

train_loader, test_loader, X_test, y_test = dataLoader.prepareTrainingData(lastId)
                                            
model, criterion, optimizer = dataLoader.builLstmModel(train_loader,hidden_size,num_layers=num_layers)
print(f'layers: {dataLoader.NumLayers}, hiddensize: {dataLoader.hidden_size}')
layers = model.getDoubleLstmModelNumLayers()

losses, test_losses = dataLoader.training(model, epochs, train_loader, test_loader, criterion, optimizer, title, num_layers)
dataLoader.plot_loss_horizontal(losses, test_losses)

predictions, actuals, std, mean_err = dataLoader.Predict(model, test_loader)
dataLoader.DrawTraining(predictions, actuals)

min_loss = np.min(test_losses)
mean_loss = np.mean(test_losses)
loss_std = np.std(test_losses)
training = datetime.now()
print(f'训练时间：{training-start}')

modelfile = model.saveTrainedModel(optimizer, mean_loss, 'F6-Double')
print(f'****************** 现在开始预测 **************** ')
preloader = dataLoader.getPredictingTensor()
predict, raw = dataLoader.predictUpcoming( model, preloader)
predict = predict.item()
F6 = dataLoader.fromF6Base44ToF6(predict)
print(f'预测值： {predict}, F6: {F6}')
dataLoader.postProcess(document,predict, raw, mean_loss, loss_std,num_layers, seed, hidden_size,meanErr=mean_err)
test_mean_error_percentage = 100 * mean_err
print(f'预测的乐透彩-F6: {F6:.3f}, 测试集相对误差(%)：{test_mean_error_percentage}')  # 乘以 100 才是 %
print(f'预测相对平均误差：{mean_loss}, 预测均方误差：{std}') #, 预测相对误差： {relativeErr}')