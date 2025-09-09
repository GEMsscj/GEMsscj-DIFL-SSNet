
import torch
import torch.nn as nn
import torch.nn.functional as F

output_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def entropy(feat, lamda=1.0):
    # Obtain entropy loss value
    feat = F.softmax(feat, dim=0)
    feat = feat.clamp(1e-15, 1-1e-15)
    loss_ent = -lamda * torch.mean(torch.sum(feat * (torch.log(feat)), 0))
    return loss_ent



class TripletLoss(nn.Module):
    def __init__(self, margin=100.0):
        super(TripletLoss, self).__init__()
        self.margin = margin
        self.avg_hd = AveragedHausdorffLoss()

    def forward(self, source_feat, target_feat, activation_rates):
        """
        Triplet Loss function

        """
        distance_positive = self.avg_hd.forward(source_feat, target_feat, activation_rates)
        distance_negative = self.avg_hd.forward(source_feat, target_feat, 1.0 - activation_rates)
        losses = torch.relu(distance_positive - distance_negative + self.margin)
        return losses.mean()


class AveragedHausdorffLoss(nn.Module):
    def __init__(self):
        super(nn.Module, self).__init__()

    def forward(self, set1, set2, activation_rates):
        """
        Average Hausdorff Loss computation

        """
        assert set1.ndimension() == 2, 'got %s' % set1.ndimension()
        assert set2.ndimension() == 2, 'got %s' % set2.ndimension()

        assert set1.size()[1] == set2.size()[1], \
            'The points in both sets must have the same number of dimensions, got %s and %s.' \
            % (set2.size()[1], set2.size()[1])

        d2_matrix = torch.cdist(set1, set2) * activation_rates

        term_1 = torch.mean(torch.min(d2_matrix, 1)[0])
        term_2 = torch.mean(torch.min(d2_matrix, 0)[0])
        res = term_1 + term_2

        return res


def Entropy(input_):
    # Obtain entropy loss value
    bs = input_.size(0)
    entropy = -input_ * torch.log(input_ + 1e-5)
    entropy = torch.sum(entropy, dim=1)
    return entropy

def soft_cross_entropy(preds, target, reduction=None):
    # Cross entropy loss for soft labels
    log_probs = F.log_softmax(preds, dim=-1)
    return - (target * log_probs)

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

