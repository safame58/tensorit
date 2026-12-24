'''
This module contains the implementation of different tensor networks, given a matrix. For now, it only contains the implementation of the matrix product operator (MPO) decomposition. The MPO decomposition is a way to represent a matrix as a product of tensors, which can be useful for various applications in quantum physics and machine learning.

Author: Safa Hamreras
'''
import numpy as np
import tntorch as tn
from array_split.split import shape_factors
import torch
import torch.nn as nn

class Mpo:

    '''
    This class implements the matrix product operator (MPO) decomposition of a given matrix.
    It takes a matrix and decomposes it into a product of tensors.
    '''
    
    def __init__(self, tensors_count: int, bond_dims: list, in_dim: int, out_dim: int):
        if len(bond_dims) != tensors_count - 1:
            raise ValueError("The length of bond_dims must be equal to tensors_count - 1.")
        self.tensors_count = tensors_count
        self.bond_dims = bond_dims
        self.data = nn.init.xavier_normal_(torch.empty(np.prod(in_dim), np.prod(out_dim)))
        self.in_dims = shape_factors(self.data.shape[0], self.tensors_count)
        self.out_dims = shape_factors(self.data.shape[1], self.tensors_count)

        self.tensors = tn.TTMatrix(self.data, self.bond_dims, self.in_dims, self.out_dims).cores


    def get_mpo(self):
        return self.tensors

    def to_matrix(self):
        return self.tensors.to_matrix()

    def get_bond_dims(self):
        return self.bond_dims

    def get_in_dims(self):
        return self.in_dims 

    def get_out_dims(self):
        return self.out_dims
    


