from pathlib import Path
import importlib.util
import sys
current_dir = Path(__file__).parent
Modules_dir = current_dir.parent / 'data'
sys.path.append(str(Modules_dir))
import numpy as np
import pandas as pd
import os
import os.path

class DataProcess():
    def __init__(self):
        file_dir = os.path.dirname(os.path.abspath(__file__))
        dataFile = os.path.join(file_dir, 'ScaledData.csv')
        self.dataFile = dataFile

    # 从 csv 文件，读取数据。如果 num_rows = 0 读取全部数据，如果 num_rows > 0 只读取前 num_rows 行数据
    # 数据类型默认为双精度，
    def Read_features_rows(self, features, num_rows=0):
        rows = num_rows -1
        if rows > 0:
            df = pd.read_csv(self.dataFile)      
            return df.head(rows)[features]
        else:
            df = pd.read_csv(self.dataFile, dtype=np.float64)  
            return df[features]
        
    def Read_Labels_rows(self, label,  num_rows):
        rows = num_rows -1
        if rows > 0:
            df = pd.read_csv(self.dataFile, nrows=rows)      
            return df[label].values.reshape(-1,1)
        else:
            df = pd.read_csv(self.dataFile)  
            return df[label].values.reshape(-1,1)

    def Query_Reference_data(self, Id, label):
        df = pd.read_csv(self.dataFile)  
        query_df = df[df['DataId'] == Id]
        if not query_df.empty:
            return query_df[label].values[0]
        else:
            return None  
        
    def read_Id_row(self, Id, num_rows):
        df = pd.read_csv(self.dataFile, nrows=num_rows)     
        dataIds = df[Id].values.reshape(-1,1).flatten()
        return dataIds[-1]
    
    def Read_Evaluate_data(self, label, Id):
        file_dir = os.path.dirname(os.path.abspath(__file__))
        dataFile = os.path.join(file_dir, 'EvaluateData.csv')
        df = pd.read_csv(dataFile, nrows=Id+1)  
        val = df[label].values.reshape(-1,1).flatten()
        dataLabels = val[-1]

        return dataLabels, Id
    
    def Read_AIModel_data(self, label, Id):
        file_dir = os.path.dirname(os.path.abspath(__file__))
        dataFile = os.path.join(file_dir, 'AIModelData.csv')
        df = pd.read_csv(dataFile, nrows=Id)  
        val = df[label].values.reshape(-1,1).flatten()
        dataLabels = val[-1]
        return dataLabels