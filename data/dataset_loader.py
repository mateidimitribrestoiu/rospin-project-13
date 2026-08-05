import torch
from breizhcrops import BreizhCrops
from torch.utils.data import DataLoader

def get_breizhcrops_dataloader(region="frh01", root="./data", batch_size=32, shuffle=True):
    dataset = BreizhCrops(region=region, root=root)
    
    dataloader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle
    )
    
    return dataloader, dataset