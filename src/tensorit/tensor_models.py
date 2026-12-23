'''
This file contains the tensorized neural network classes.
author: Safa Hamreras
'''


from .tensor_layers import mpo_layer
import torch.nn as nn


class Tensor_mlp(nn.Module):
    def __init__(self,tensor_count,bond_d,in_dim,out_dim):
        super(Tensor_mlp, self).__init__()
        self.flatten = nn.Flatten()
        self.fc_in = mpo_layer(tensor_count,bond_d,in_dim,10)

        self.batch = nn.BatchNorm1d(10)
        self.relu = nn.ReLU()

        self.fc_out = mpo_layer(tensor_count,bond_d,10,out_dim)


    def forward(self, x):
        x = self.flatten(x)
        x = self.fc_in(x)
        x = self.batch(x)
        x = self.relu(x)
        x = self.fc_out(x)
        return x 

    def get_layers(model):
        layers = []
        for name, module in model.named_children():
            layers.append((name,module))
        return layers

    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
