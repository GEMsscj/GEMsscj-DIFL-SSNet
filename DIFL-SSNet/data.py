from config import *
from torch.utils.data import DataLoader


a, b, c = args.data.dataset.n_share, args.data.dataset.n_source_private, args.data.dataset.n_total
c = c - a - b
common_classes = [i for i in range(a)]
source_private_classes = [i + a for i in range(b)]
target_private_classes = [i + a + b for i in range(c)]



source_classes = common_classes + source_private_classes
target_classes = common_classes + target_private_classes


import numpy as np
import torch
from torch.utils.data import DataLoader



from utils import build_TEP_dataset
output_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class TimeseriesDataset(torch.utils.data.Dataset):
    def __init__(self, X, y=[]):

        self.X = X
        self.X = torch.as_tensor(np.array([X.cpu().detach().numpy() for X in self.X])).to(output_device)
        if y is not None:
            self.y = torch.as_tensor(y, dtype=torch.long)
        else:
            self.y = y

    def __len__(self):

        return self.X.__len__()

    def __getitem__(self, index):

        return self.X[index], self.y[index]


def dataset_process(self, X, y=[], z=[], seq_len=10):
    self.X = torch.tensor(X.values)
    if y is not None:
        self.y = torch.tensor(y, dtype=torch.long)
    else:
        self.y = y

    self.z = z
    self.seq_len = seq_len

    features, labels = [], []

    for index in range(len(X)):
        start = index
        end = start + self.seq_len

        for i in range(len(self.z)):
            if i == 0:
                if end <= self.z[i]:
                    if len(self.y) > 0:
                        features.append(self.X[start:end].transpose(1, 0)), labels.append(self.y[end - 1].squeeze())
                    else:
                        features.append(self.X[start:end].transpose(1, 0))
            elif i != 0:
                if (start >= self.z[i - 1]) and (end <= self.z[i]):
                    if len(self.y) > 0:
                        features.append(self.X[start:end].transpose(1, 0)), labels.append(self.y[end - 1].squeeze())
                    else:
                        features.append(self.X[start:end].transpose(1, 0))

    return features, labels

'''''''''''''''
def dataset_process(self, X, y=[], z=[], seq_len=200):
    self.X = torch.tensor(X.values)
    if y is not None:
        self.y = torch.tensor(y, dtype=torch.long)
    else:
        self.y = y

    self.z = z
    self.seq_len = seq_len

    features, labels = [], []

    # 初始化 start 为 0
    start = 0
    while start + self.seq_len <= len(X):
        end = start + self.seq_len

        for i in range(len(self.z)):
            if i == 0:
                if end <= self.z[i]:
                    if len(self.y) > 0:
                        features.append(self.X[start:end].transpose(1, 0))
                        labels.append(self.y[end - 1].squeeze())
                    else:
                        features.append(self.X[start:end].transpose(1, 0))
            elif i != 0:
                if (start >= self.z[i - 1]) and (end <= self.z[i]):
                    if len(self.y) > 0:
                        features.append(self.X[start:end].transpose(1, 0))
                        labels.append(self.y[end - 1].squeeze())
                    else:
                        features.append(self.X[start:end].transpose(1, 0))

        # 更新 start 为上一个子序列的结束位置
        start = end

    return features, labels
'''''''''

class Dataloader:
    def __init__(self, args):
       # if args.data.dataset.name == 'myTE':
            train, y_train, train_sizes, train_class_index, test, y_test, test_sizes, test_class_index = build_TEP_dataset(
                args)

            train, y_train = dataset_process(self, X=train, y=y_train, z=train_class_index, seq_len=args.seq_length)
            test, y_test = dataset_process(self, X=test, y=y_test, z=test_class_index, seq_len=args.seq_length)

            self.train_dataset = TimeseriesDataset(X=train, y=y_train)
            self.test_dataset = TimeseriesDataset(X=test, y=y_test)

            train_size = len(self.train_dataset)
            test_size = len(self.test_dataset)
            print(train_size)
            print(test_size)

    def train_loader(self, args):
        return DataLoader(self.train_dataset, batch_size=args.data.dataloader.batch_size, shuffle=True ,drop_last=True)

    def test_loader(self, args):
        return DataLoader(self.test_dataset, batch_size=args.data.dataloader.batch_size, shuffle=True,drop_last=True)

dataloader=Dataloader(args)
source_train_dl = dataloader.train_loader(args)
target_train_dl = dataloader.test_loader(args)
source_test_dl = dataloader.train_loader(args)
target_test_dl = dataloader.test_loader(args)


