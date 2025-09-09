import numpy as np
import pandas as pd
from net import *
from config import *
from sklearn.preprocessing import normalize
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import torch
from sklearn.metrics import roc_auc_score

output_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def build_TEP_dataset(args):
 # Load .dat files
 def _get_dat_file(filename):
  res = pd.read_csv(filename, sep=' ', header=None, skipinitialspace=True, dtype=(np.float32))
  return res

 # Concatenate TEP training/test .dat files
 def _concat_files(is_training=None, postfix=''):

  dataset_list = []
  dims = []
  path = '/home/neuq/data/sc/pythonProject4090/data/myTE/'

  m = [14,17,19,20,10,3,4,5]


  if not is_training:
      m = [14,17,19,20]





  for i in m:
    file_name = path + 'd' + "{:02d}".format(i) + postfix + '.dat'
    x = _get_dat_file(file_name)
    x = x.iloc[400:1209,:]
    dims.append(x.shape[0])
    dataset_list.append(x)

  return pd.concat(dataset_list), dims



 # Build labels
 def _get_labels(sizes, rows ,is_training=None):
  start = 0
  labels = np.ones((rows, 1))


  m = [0,1,2,3,4,5,6,7]
  k = [0,1,2,3,4,5,6,7]

  if not is_training:
      m = [0,1,2,3]
      k = [0,1,2,3]
  for i,j in zip(m,k):


    end = sizes[j] + start
    labels[start:end] = (i-0) * np.ones((sizes[j], 1))
    start = end
  return labels


 train_dataset, train_sizes = _concat_files(is_training=True, postfix='')
 train_labels = _get_labels(train_sizes , train_dataset.shape[0] ,is_training=True)

 test_dataset, test_sizes = _concat_files(is_training=False , postfix='_te')
 test_labels = _get_labels(test_sizes, test_dataset.shape[0] ,is_training=False)

 train_dataset , test_dataset = TEP_normalize(train_dataset,test_dataset)



 train_class_index ,test_class_index = [] ,[]
 train_sum,test_sum = 0,0

 for i in range(len(train_sizes)):
  train_sum = train_sum + train_sizes[i]
  train_class_index.append(train_sum)

 for i in range(len(test_sizes)):
  test_sum = test_sum + test_sizes[i]
  test_class_index.append(test_sum)


 return train_dataset, train_labels, train_sizes, train_class_index, test_dataset, test_labels, test_sizes, test_class_index


def TEP_normalize(train ,test):
 mean1 = np.mean(train.iloc[:, :], axis=0)
 std1 = np.std(train.iloc[:, :], axis=0)
 train = (train-mean1)/std1
 mean2 = np.mean(test.iloc[:, :], axis=0)
 std2 = np.std(test.iloc[:, :], axis=0)
 test = (test-mean2)/std2
 return train ,test

def get_lambda_discriminator(x):
    if x>= 1.0:
        return 1.0
    den = 1.0 + math.exp(-10 * x)
    lamb = (2.0 / den) - 1.0
    return lamb



def entropy_weight(feat, lamda=1.0):
    # Entropy contioning weights
    feat = F.softmax(feat, dim=1)
    feat = feat.clamp(1e-15, 1-1e-15)
    loss_ent = -lamda * (torch.sum(feat * (torch.log(feat)), 1))
    return loss_ent


class CrossEntropyLabelSmooth(nn.Module):
    def __init__(self, num_classes, epsilon=0.1, use_gpu=True, size_average=True):
        super(CrossEntropyLabelSmooth, self).__init__()
        self.num_classes = num_classes
        self.epsilon = epsilon
        self.use_gpu = use_gpu
        self.size_average = size_average
        self.logsoftmax = nn.LogSoftmax(dim=1)

    def forward(self, inputs, targets):
        # Cross Entropy loss after smoothing the labels
        log_probs = self.logsoftmax(inputs)
        targets = torch.zeros(log_probs.size()).scatter_(1, targets.unsqueeze(1).cpu(), 1)
        if self.use_gpu: targets = targets.to(output_device)
        targets = (1 - self.epsilon) * targets + self.epsilon / self.num_classes
        if self.size_average:
            loss = (- targets * log_probs).mean(0).sum()
        else:
            loss = (- targets * log_probs).sum(1)

        return loss


def make_variable(tensor, gpu_id=0):
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    return tensor

def mixup_data(x, y, alpha=2.0, use_cuda=True):
    # Returns mixed inputs, pairs of targets, and lambda' -- For Intra-domain MixUp
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size()[0]
    if use_cuda:
        index = torch.randperm(batch_size).cuda()
    else:
        index = torch.randperm(batch_size)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]

    return mixed_x, y_a, y_b, lam, index



