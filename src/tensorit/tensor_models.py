'''
This file contains the tensorized neural network classes.
author: Safa Hamreras
'''


from .tensor_layers import mpo_layer
import torch.nn as nn


class Tensor_mlp(nn.Module):

    ''''
    This class defines the tensorized neural network model. 
    It consists of two tensorized layers (mpo_layer) with a batch normalization and ReLU activation function in between. 
    The model takes an input of size in_dim and outputs a tensor of size out_dim.
    '''
    def __init__(self,tensor_count,bond_d,in_dim,out_dim):
        super(Tensor_mlp, self).__init__()
        self.flatten = nn.Flatten()
        self.fc_in = mpo_layer(tensor_count,bond_d,in_dim,10)

        self.batch = nn.BatchNorm1d(10)
        self.relu = nn.ReLU()
        self.hidden = nn.Sequential()  # layers added by add_mpo_layer

        self.fc_out = mpo_layer(tensor_count,bond_d,10,out_dim)


    def forward(self, x):
        x = self.flatten(x)
        x = self.fc_in(x)
        x = self.batch(x)
        x = self.relu(x)
        x = self.hidden(x)
        x = self.fc_out(x)
        return x 

    def get_layers(model):
        layers = []
        for name, module in model.named_children():
            layers.append((name,module))
        return layers

    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)


    def add_mpo_layer(self, bond_d, tensor_count):

        '''
        This function adds a new tensorized MPO layer to the model before the output layer for layer-wise training.
        '''
        output_layer = list(self.children())[-1]  # get the last layer (output layer)
        hidden_dim = output_layer.in_dim  # get the input dimension of the output layer

        new_layer = mpo_layer(tensor_count, bond_d, hidden_dim, hidden_dim)  # create the new layer 
        new_layers = nn.Sequential(new_layer, nn.BatchNorm1d(hidden_dim), nn.ReLU(), output_layer)  # create the new layers
        
        self.requires_grad_(False)  # freeze the existing layers
        new_layers.requires_grad_(True)  #unfreeze the new layers for training

        self.hidden.extend(new_layers[:-1])  # add the new layers before the output layer

        return self

