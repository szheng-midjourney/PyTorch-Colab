import numpy as np 
import torch
from torch.utils.data import DataLoader, TensorDataset, Dataset

# 创建 双精度 数据集和数据加载器. 
class DoubleDataSet(Dataset):
    def __init__(self, feature_data, target_labels, sequence_length=8):
        super(DoubleDataSet, self).__init__()
        self.sequence_length = sequence_length
        self.features = torch.tensor(feature_data, dtype=torch.float64)   # self.data = data.astype(np.float64)
        self.target_labels = torch.tensor(target_labels, dtype=torch.float64)
        
    def __len__(self):
        return len(self.features) - self.sequence_length  # - self.prediction_days + 1 
    
    def __getitem__(self, idx):
        return self.features[idx], self.target_labels[idx]
    
    
def custom_collate_fn(batch):
    """自定义collate函数来保持数据类型"""
    features, targets = zip(*batch)
    
    # 保持原始数据类型
    features_batch = torch.stack(features)
    targets_batch = torch.stack(targets)
    
    return features_batch, targets_batch
