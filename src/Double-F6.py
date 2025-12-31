from DoubleModule.AdvancedF6Base44 import *

device = torch.device('cpu')
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # 屏蔽所有 GPU
set_seed(seed=666) 

lastId = 4356
title = 'Double-F6'
label = 'F6Base44'
features = ['F1', 'F2', 'F3', 'F4', 'F5', 'F6']
# lastId, featureName, label,title,
dataloader = AdvancedF6Base44(lastId, features,label, title)

dataloader.moduleBody()

# for m in [4357, 4358, 4359, 4360, 4361,4362,4363,4364]:

#     predictor = AdvancedF6Base44('F6', m, title='Double-F6')
#     predictor.setNumLayers(1)
#     predictor.setHiddenSize(128)
#     predictor.moduleBody(substandt=6)
    
# for m in range([1,2,3,4,5,6]):
#     label = getLabel(m)
#     predictor = DoublePredictors(label, 4356, title='Double-{label}')
#     predictor.setNumLayers(2)
#     predictor.moduleBody(substandt=m)