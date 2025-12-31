from DoubleModule.DoublePredictors import *

predictor = DoublePredictors('F3', 4356, title='Double-F3')
predictor.setNumLayers(2)
predictor.setHiddenSize(128)
predictor.moduleBody(substandt=3)