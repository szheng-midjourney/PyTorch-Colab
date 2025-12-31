from pathlib import Path
import importlib.util
import sys
current_dir = Path(__file__).parent
Modules_dir = current_dir.parent / 'Modules'
sys.path.append(str(Modules_dir))
from datetime import datetime

from LottoryModule.TrainingData import *
from LottoryModule.LstmLottoryModel import *
from LottoryModule.TrainAIData import *

# ----------- 参数和种子 -------------------------------
device = torch.device('cpu')
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # 屏蔽所有 GPU
set_seed(seed=566) 

seed = 566
lastId = 4358 # 预测目标
Features = ['F1', 'F2', 'F3', 'F4', 'F5']   # ['F5']     #['F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F5Base44']
labelName = 'F5'
learnRate = 0.0005
epochs = 2000
window_size = 8
batchsize = 4 * window_size
document = f'F:\\MachineLearnings\\WinLottory\\F5-train.py'
title = 'F5-train.py'

start = datetime.now()
dataLoader = TrainingData(featureName=Features, label=labelName, sequence_size=window_size, batchsize=batchsize) 
dataLoader.set_inverse_transform(6)
dataLoader.setTrainingRatio(0.2)
scaled_features, scaled_labels = dataLoader.get_feature_labels(lastId)
EvaluateId = dataLoader.getEvaluateId()
WinningValue = dataLoader.getEvaluateVal()
#dataLoader.data_debugs()
#sys.exit()
X, y = dataLoader.Construct_training_data(scaled_features, scaled_labels)

train_loader, test_loader, X_test, y_test = dataLoader.ConstructDataLoader(X, y)
model = LstmLottoryModel(input_size=X.shape[2]).to(device)
model.setEpochs(epochs)
model.setLearningRate(learnRate)
optimizer = torch.optim.Adam(model.parameters(), lr=model.LearnRate)
# model_file = 'LottoryTraining-2025-12-05-F6_model.pth'
# loadModel(model_file, model, optimizer) 

losses, test_losses =  model.ModelTraining(optimizer, train_loader, X_test, y_test, title)
model.plot_loss_horizontal(torch.tensor(losses), torch.tensor(test_losses))

test_predictions, test_actuals, std = dataLoader.Predict(model, test_loader)

#model.DrawTraining(test_predictions, test_actuals)
min_loss = np.min(test_losses)
mean_loss = np.mean(test_losses)
loss = test_losses[-2]
print(f'loss: {test_losses[-2]}')
loss_std = np.std(test_losses)

test_predictions, test_actuals, std = dataLoader.Predict(model, test_loader)

model.DrawTraining(test_predictions, test_actuals)
min_loss = np.min(test_losses)
mean_loss = np.mean(test_losses)
loss = test_losses[-2]
print(f'loss: {test_losses[-2]}')
loss_std = np.std(test_losses)

print(f'****************** 现在开始预测 **************** ')
shape = [1, X_test.shape[1], X_test.shape[2]]
Xpredict = dataLoader.getPredictFeatures(shape)     
print(f'Xpredict.shape: {Xpredict.shape}')
predLoader = torch.FloatTensor(Xpredict)
predict = dataLoader.PredictFuture(model, predLoader)
predict = np.int32(predict.flatten().item())
print(f'预测的数据：{predict}, 实际值： {WinningValue}')
relErr = np.abs(predict.item() - WinningValue) * 100 / WinningValue
print(f'最后一行特征数据：{dataLoader.lastFeatureData}')
print(f'最后用于预测的数据：{dataLoader.getPredictFeatures(shape)}')
print(f'预测结果： {predict} - {dataLoader.getEvaluateId()}')
featurename = dataLoader.getFeatureName()
labelname = dataLoader.getLabelName()
print(f'featurename: {featurename}, labelname: {labelname}, EvaluateId: {EvaluateId}, WinningValue:{WinningValue}')
dataLoader.SaveResuts(document, epochs, predict, featurename, labelname, EvaluateId, WinningValue, loss, learnRate,relErr,seed,window_size) 
end = datetime.now()
print(f'完成训练, 全程耗时： {end - start}')