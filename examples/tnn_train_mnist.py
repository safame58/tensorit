'''
This file contains the functions to create and train the TNN model. The model is trained on the MNIST dataset. 
The model is trained using the Adam optimizer and the cross-entropy loss function
author: Safa Hamreras
'''

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tensorit.tensor_models import Tensor_mlp
from tensorit.train import full_train
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch.nn import functional as F
import numpy as np
import time



seed = 42
torch.manual_seed(seed)

# Tensorized neural network hyperparameters:
bond_d = [2,5,5,5]
IN_DIM = 28*28 # image dimensions for mnist
OUT_DIM = 10
tensor_count = 5


### Data preparation: loading the MNIST dataset and creating data loaders for training and testing ###

def prepare_data(batch_size=100):

    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader



train_loader, val_loader = prepare_data(batch_size=100)


### Creating the Tensorized neural network model ###

tnn_model = Tensor_mlp(tensor_count,bond_d,IN_DIM,OUT_DIM)

### Setting hyperparameters for training ###

learning_rate = 0.01
epochs = 5
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(tnn_model.parameters(), lr=learning_rate)
patience = 5

### Training the Tensorized neural network ###

print("\nStarting the training of the Tensorized neural network model...\n")
full_train(epochs,optimizer,criterion,tnn_model,train_loader,val_loader,patience)