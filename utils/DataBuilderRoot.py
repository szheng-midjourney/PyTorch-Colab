import numpy as np

class DataBuilderRoot:
    def __init__(self, featureName, label, epochs=2000, batchsize=32,sequence_size=8,hidden_size=64, numlayers=1, learnrate=0.0005, trainratio=0.8):
        self.name = "DataBuilderRoot"
        self.BATCH_SIZE = batchsize
        self.epochs = epochs
        self.hidden_size = hidden_size
        self.LabelName = label
        self.learn_rate = learnrate
        self.LabelFullData = []
        self.FeatureName = featureName
        self.Features = []
        self.NumLayers = numlayers
        self.trainRatio = trainratio  
        self.WindowSize = sequence_size
        self.Divisor = 43
        self.Subtrahend = 0
        self.Evaluates = 0
        
    def getBatchSize(self):
        return self.BATCH_SIZE
    
    def setBatchSize(self, batchsize):
        self.BATCH_SIZE = batchsize

    def getDataIds(self):
        return self.DataIds
    
    def setDataIds(self, dataids):
        self.DataIds = dataids
        
    def getLabelName(self):
        return self.LabelName
    
    def setLabelName(self, labelname):
        self.LabelName = labelname

    def getLabelsData(self):
        return self.LabelFullData
    
    def setLabelsData(self, labels):
        self.LabelFullData = labels
    
    def getEpochs(self):
        return self.epochs
    
    def setEpochs(self, epoches):
        self.epochs = epoches

    def setEvaluates(self, evaluates):
        self.Evaluates = evaluates

    def getEvaluates(self):
        return self.Evaluates
    
    def getFeaturesData(self):
        return self.Features
    
    def getEvaluateId(self):
        return self.EvaluateId
    
    def setEvaluateId(self, evaluateid):
        self.EvaluateId = evaluateid
        
    def setFeaturesData(self, features):
        self.Features = features

    def getHiddenSize(self):
        return self.hidden_size
    
    def setHiddenSize(self, hiddensize):
        self.hidden_size = hiddensize

    def getLearnRate(self):
        return self.learn_rate
    
    def getNumLayers(self):
        return self.NumLayers
    
    def setNumLayers(self, numlayers):
        self.NumLayers = numlayers

    def setLearnRate(self, learnrate):
        self.learn_rate = learnrate

    def getTrainRatio(self):
        return self.trainRatio
    
    def setTrainRatio(self, trainratio):
        self.trainRatio = trainratio

    def getWindowSize(self):
        return self.WindowSize

    def setWindowSize(self, windowsize):
        self.WindowSize = windowsize

    def getDivisor(self):
        return self.Divisor, self.Subtrahend

    def setDivisor(self, divisor, subtrahend):
        self.Divisor = divisor
        self.Subtrahend = subtrahend
        
    def setDivisor(self, divisor, subtrahend):
        self.Divisor = divisor
        self.Subtrahend = subtrahend

    def inverse_transform(self, data):
        x = np.int64(self.Divisor * data + self.Subtrahend)    
        return x
                    
    def getReferenceLabel(self):
        return self.ReferenceLabel

    def setReferenceLabel(self, referencelabel):
        self.ReferenceLabel = referencelabel                    