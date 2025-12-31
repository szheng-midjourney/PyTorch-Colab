from pathlib import Path
import importlib.util
import sys
current_dir = Path(__file__).parent
Modules_dir = current_dir.parent / 'data'
sys.path.append(str(Modules_dir))
from data.DataProcess import *

dataprocessor = DataProcess()
colfeatures = ['F1', 'F2', 'F3', 'F4', 'F6']
collabel = 'F6Base44'
colId = 'DataId'
rows = 4356

features = dataprocessor.Read_features_rows(colfeatures, num_rows=rows)
labels = dataprocessor.Read_Labels_rows(collabel, num_rows=rows)
Id = dataprocessor.read_Id_row(colId, rows)
print(f'Id: {Id}')
print(features.head())
print(features.info())
print(features.describe())
print(labels.head())
print(labels.describe())