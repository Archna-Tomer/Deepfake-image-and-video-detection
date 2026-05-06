import torch.nn as nn
from torchvision import models

def get_model():
 model = models.resnet50(weights=None)

 model.fc = nn.Sequential(
 nn.Linear(2048, 1024),
 nn.BatchNorm1d(1024),
 nn.ReLU(),
 nn.Dropout(0.5),

 nn.Linear(1024, 512),
 nn.BatchNorm1d(512),
 nn.ReLU(),
 nn.Dropout(0.5),

 nn.Linear(512, 1) 
 )

 return model