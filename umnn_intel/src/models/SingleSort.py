"""
Evaluate basic model score
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SingleSort(nn.Module):

    def __init__(self, args, task):
        super().__init__()
        self.choose_list = task

    def forward(self, data):
        score_list = data["pxtr"].float()
        if self.choose_list == "click":
            ens_score = score_list[:, :, 0].squeeze()
        elif self.choose_list == "like":
            ens_score = score_list[:, :, 1].squeeze()
        elif self.choose_list == "follow":
            ens_score = score_list[:, :, 2].squeeze()
        elif self.choose_list == "comment":
            ens_score = score_list[:, :, 3].squeeze()
        elif self.choose_list == "forward":
            ens_score = score_list[:, :, 4].squeeze()
        else:
            ens_score = score_list[:, :, 5].squeeze()

        return ens_score, 0
