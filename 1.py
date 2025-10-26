import pandas as pd
dataroot = './cora'
import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
content = pd.read_csv(f'{dataroot}/cora.content',sep='\t')
cites = pd.read_csv(f'{dataroot}/cora.cites',sep='\t')

class MyDataset(Dataset):
    def __init__(self, content,cites):
        self.content = content
        self.cites = cites
        self.features = content.iloc[:,1:-1].values
        self.labels = content.iloc[:,-1].values
        print("Features shape:",self.features.shape)
   
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, index):
        features = torch.tensor(self.features[index],dtype=torch.float)
        label = torch.tensor(self.labels[index],dtype=torch.long)
        return features,label
dataset = MyDataset(content=content,cites=cites)
print(len(dataset))



    