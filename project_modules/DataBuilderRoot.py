

class DataBuilderRoot:
    def __init__(self,sequence_size, featureName, label, batchsize):
        self.name = "DataBuilderRoot"
        self.BATCH_SIZE = batchsize
        self.epochs = 2000
        self.hidden_size = 64
        self.LabelName = label
        self.learn_rate = 0.0005
        self.LabelFullData = []
        self.FeatureName = featureName
        self.Features = []
        self.NumLayers = 1
        self.trainRatio = 0.8  
        self.scaledMax = 49 # it was 50 that works
        self.scaleMin = 0
        self.WindowSize = sequence_size
        self.Divisor = 43
        self.Subtrahend = 0

    def getBatchSize(self):
        return self.BATCH_SIZE
    
    def setBatchSize(self, batchsize):
        self.BATCH_SIZE = batchsize

    def getNumLayers(self):
        return self.NumLayers
    
    def getEpochs(self):
        return self.epochs
    
    def setEpochs(self, epoches):
        self.epochs = epoches

    def setNumLayers(self, numlayers):
        self.NumLayers = numlayers

    def getHiddenSize(self):
        return self.hidden_size
    
    def setHiddenSize(self, hiddensize):
        self.hidden_size = hiddensize

    def getLearnRate(self):
        return self.learn_rate
    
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
        
                    