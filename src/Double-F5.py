from DoubleModule.DataBuilderRoot import *
from datetime import datetime
from DoubleModule.general_Constrants import *
from DoubleModule.LottoryPro import *

device = torch.device('cpu')
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # 屏蔽所有 GPU
set_seed(seed=566) 

seed = 566
lastId = 4356 # 预测目标 
labelName = 'F5'
Features = ['F1', 'F2', 'F3', 'F4', 'F6']   #['F5Base44']     #['F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F5Base44']

epochs = 2000
rate = 0.0005
hidden_size = 64 # 不要改变这个
num_layers = 1
train_ratio = 0.8
sequence_size = 8
batchsize = 4 * sequence_size
title = f'Double-F5.py'
model_file ='Double-F5_model.pth'
document = f'F:\\MachineLearnings\\WinLottory\\{title}'
model_file = 'Double-F5_model.pth'

start = datetime.now()
dataLoader = LottroyPro(Features, labelName)
dataLoader.setTrainingRatio(train_ratio)
dataLoader.setScaler(43, 5)
dataLoader.setLearnRate(rate)
dataLoader.setHiddensize(hidden_size)
dataLoader.setEvaluateScript(ReferenceDataScript)

train_loader, test_loader, X_test, y_test = dataLoader.prepareTrainingData(lastId)
preloader = dataLoader.getPredictingTensor()
model, criterion, optimizer = dataLoader.builLstmModel(train_loader,num_layers=num_layers)
#dataLoader.loadModel(model_file,model, optimizer) 

losses, test_losses = dataLoader.training(model, epochs, train_loader, test_loader, criterion, optimizer, title)
dataLoader.plot_loss_horizontal(losses, test_losses)

predictions, actuals, std, mean_err = dataLoader.Predict(model, test_loader)
dataLoader.DrawTraining(predictions, actuals)

min_loss = np.min(test_losses)
mean_loss = np.mean(test_losses)
loss_std = np.std(test_losses)
training = datetime.now()
print(f'训练时间：{training-start}')

print(f'****************** 现在开始预测 **************** ')
print(f'preloader: {preloader}')
predict, raw = dataLoader.predictUpcoming( model, preloader)
predict = predict.item()
print(f'预测值： {predict}') 
print(f'预测的乐透彩-F5: {F5:.3f}')
print(f'预测相对平均误差：{mean_err}, 预测均方误差：{std}')
dataLoader.postProcess(document, predict, raw, mean_err, std, num_layers, seed,hidden_size)
model.saveTrainedModel(optimizer, mean_loss, 'Double-F5')


