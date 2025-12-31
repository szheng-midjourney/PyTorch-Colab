from pathlib import Path
import importlib.util
import sys
import os

# 方法1：推荐方式 - 使用项目根目录
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)  # 关键！

from data import DataProcess

dataprocessor = DataProcess.DataProcess()
colfeatures = ['F1', 'F2', 'F3', 'F4', 'F6']
collabel = 'F6Base44'       
colId = 'DataId'
rows = 4356 

evaluate_label = dataprocessor.Read_AIModel_data(collabel, rows)
print(f'Evaluate label: {evaluate_label}')

f6value = dataprocessor.Read_Evaluate_data('F6', rows)
print(f'F6 value: {f6value}')
# features = dataprocessor.Read_features_rows(colfeatures, num_rows=rows)
# labels = dataprocessor.Read_Labels_rows(collabel, num_rows=rows)        
# Id = dataprocessor.read_Id_row(colId, rows)
# print(f'Id: {Id}')

# print(features.head())
# print(features.info())          

# print(features.describe())  
# print(labels.head())
# print(labels.describe())    
    