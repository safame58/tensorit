'''
This file contains the functions to create and train the TNN model. The model is trained on the MNIST dataset. 
The model is trained using the Adam optimizer and the cross-entropy loss function
author: Safa Hamreras
'''

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tensorit.tensor_models import Tensor_mlp
from tensorit.train import full_train, layerwise_train
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

import matplotlib.pyplot as plt



seed = 42
torch.manual_seed(seed)

# Tensorized neural network hyperparameters:
bond_d = [20]
IN_DIM = 28*28 # image dimensions for mnist
OUT_DIM = 10 # number of classes in mnist
tensor_count = 2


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
patience = 3

### Training the Tensorized neural network ###

print("\nStarting the training of the Tensorized neural network model...\n")
acc_train, acc_val, loss_train, loss_val, _ = full_train(epochs,optimizer,criterion,tnn_model,train_loader,val_loader,patience)


### Plotting the training and validation accuracy and loss curves ###

def plot_training_curves(acc_train, acc_val, loss_train, loss_val):
    epochs = range(1, len(acc_train) + 1)

    plt.figure(figsize=(12, 5))

    # Plot accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs, acc_train, label='Training Accuracy')
    plt.plot(epochs, acc_val, label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs, loss_train, label='Training Loss')
    plt.plot(epochs, loss_val, label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.show()

plot_training_curves(acc_train, acc_val, loss_train, loss_val)


# example of layer-wise training (uncomment the following lines to perform layer-wise training):
print("\nStarting the layer-wise training of the Tensorized neural network model...\n")

layer_specifications = {
    "layers_count": 2,  # number of layers to be added
    "bond_d": [20],  # bond dimensions for the added layers
    "tensor_count": 2  # number of tensors for the added layers
}   

layerwise_train(epochs,optimizer,criterion,tnn_model,train_loader, val_loader, patience, layer_specifications )

