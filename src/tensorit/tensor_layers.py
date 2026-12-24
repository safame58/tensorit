'''
This file contains the classes for the tensorized layers used in the TNN model.
author: Safa Hamreras
'''

import torch.nn as nn
from .tensor_networks import *
import torch

class mpo_layer(nn.Module):

    '''
    This class defines a tensorized layer using the matrix product operator (MPO) decomposition.
    It takes an input of size in_dim and outputs a tensor of size out_dim.
    '''

    def __init__(self, tensors_count: int, bond_dims: list, in_dim: int, out_dim: int):
        super().__init__()

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.mpo =  Mpo(tensors_count, bond_dims, in_dim, out_dim).tensors
        self.weights = nn.ParameterList([nn.Parameter(torch.Tensor(self.mpo[i]), requires_grad=True) for i in range(len(self.mpo))])
        self.bias = nn.Parameter(torch.zeros(out_dim,), requires_grad=True)


    def forward(self, x):

        '''
        This function defines the forward pass of the tensorized layer. 
        Contracts the input tensor with the MPO weights and adds a bias term.
        '''
        x = x.view(x.shape[0], *(self.mpo[i].shape[1] for i in range(len(self.mpo))))
        #contract input with weight:
        result_tensor =  torch.tensordot(x, self.weights[0],dims=([1], [1])) 
        i = 0
        while i < len(self.weights)-1:
            result_tensor = torch.tensordot(result_tensor, self.weights[i+1],dims=([1,-1], [1,0])) 
            i += 1

        out = result_tensor.view(x.shape[0],self.out_dim) + self.bias

        return out
