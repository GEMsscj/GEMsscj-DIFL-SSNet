from easydl import *
from typing import  Optional
import torch.nn as nn
import torch.nn.functional as F

import torch

class FE1(nn.Module):
    def __init__(self, input_channels, num_hidden ,embedding_dimension, kernel_size = 4, stride = 1, dropout = 0.5):
        super(FE1, self).__init__()

        self.conv_block1 = nn.Sequential(
            nn.Conv1d(input_channels, num_hidden, kernel_size=kernel_size,
                      stride=stride, bias=False, padding=(kernel_size//2)),
            nn.BatchNorm1d(num_hidden),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
        )

        self.conv_block2 = nn.Sequential(
            nn.Conv1d(num_hidden, 128, kernel_size=4, stride=1, bias=False, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1)
        )

        self.conv_block3 = nn.Sequential(
            nn.Conv1d(128, embedding_dimension, kernel_size=4, stride=1, bias=False, padding=3),
            nn.BatchNorm1d(embedding_dimension),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=1, padding=1),
        )
    def forward(self, x):
#        x = x.permute(0, 2, 1)
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        return x


class CLS(nn.Module):

    def __init__(self, in_dim, out_dim):
        super(CLS, self).__init__()
        self.main = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(inplace=False),
            nn.Linear(256, 128),
            nn.ReLU(inplace=False),
            nn.Linear(128, out_dim),
        )

    def forward(self, x):
#        x = x.reshape(x.size(0), 1, -1)
#        x = x.squeeze(1)
        x = x.view(x.size(0), -1)
        y = self.main(x)
        return x,y


from torch.autograd import Function

class GradReverse(Function):
    @staticmethod
    def forward(ctx, x, lambd):
        """
        Gradient Reversal Layer (GRL)
        """
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        lambd = ctx.lambd
        return grad_output * -lambd, None

def grad_reverse(x, lambd):
    return GradReverse.apply(x, lambd)

class AdversarialNetwork(nn.Module):

    def __init__(self, in_feature):
        super(AdversarialNetwork, self).__init__()
        self.main = nn.Sequential(
            nn.Linear(in_feature, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256,256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, x, lambd):
        x_ = grad_reverse(x, lambd)
        y = self.main(x_)
        return y


class Selector_Network(nn.Module):
    def __init__(self, input_channels, num_hidden , kernel_size = 4, stride = 1, dropout = 0):
        super(Selector_Network, self).__init__()

        self.conv_block1 = nn.Sequential(
            nn.Conv1d(input_channels, num_hidden, kernel_size=kernel_size,
                      stride=stride, bias=False, padding=(kernel_size//2)),
            nn.BatchNorm1d(num_hidden),
            nn.ReLU()
        )

        self.block3 = nn.Sequential(
            nn.Linear(176, 256),
            nn.ReLU(inplace=True),
#            nn.Dropout(0.5),
            nn.Linear(256, 2),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.conv_block1(x)
        x = x.view(x.size(0), -1)
        x = self.block3(x)
        return x




