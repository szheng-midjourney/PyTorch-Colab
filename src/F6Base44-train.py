from DoubleModule.AdvancedF6Base44 import *

# =================== 这个模块暂时不能用。 F6Base44 只能用 F6-double.py  ==========================

device = torch.device('cpu')
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # 屏蔽所有 GPU
set_seed(seed=666) 

predictor = AdvancedF6Base44(4356,defaultFeatures,defaultLabel, 'F6Base44-train')
predictor.setNumLayers(6)
predictor.setHiddenSize(256)

predictor.moduleBody(substandt=F6Base44Min,divisor=F6Base44Interval)

# for m in [4357, 4358, 4359, 4360, 4361,4362,4363,4364]:

#     predictor = AdvancedF6Base44(m,defaultFeatures,defaultLabel, 'F6Base44-train')
#     predictor.setNumLayers(2)
#     predictor.setHiddenSize(64)
#     predictor.moduleBody(substandt=F6Base44Min,divisor=F6Base44Interval)