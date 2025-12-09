import torch
import torch.nn as nn
import importlib
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from tensorboardX import SummaryWriter
import logging

# class BPRLoss(nn.Module):
#     def __init__(self):
#         super().__init__()
#         # self.weight = torch.tensor([1, w2, w3, w4, w5, w6])
#     def forward(self, enscore, data):
#         label =  torch.sum(data["label"], dim=-1)
#         session_len = data['session_len']
#         # batch_size, max_len = label.shape
#         # loss = 0
#         # pair_count = 0

#         # for b in range(batch_size):
#         #     seq_len = session_len[b]
#         #     lbl = label[b, :seq_len]          # [session_len_b]
#         #     scr = enscore[b, :seq_len]        # [session_len_b]

#         #     # 构造所有 (i, j) 对，满足 label[i] > label[j]
#         #     for i in range(seq_len):
#         #         for j in range(seq_len):
#         #             if lbl[i] > lbl[j]:
#         #                 loss += -F.logsigmoid(scr[i] - scr[j])
#         #                 pair_count += 1

#         # if pair_count == 0:
#         #     return torch.tensor(0.0, device=label.device)
#         # return loss / pair_count
#         B, T = label.shape
#         device = label.device

#         # mask: [B, T]，True 表示有效位置
#         mask = torch.arange(T, device=device).unsqueeze(0) < session_len.unsqueeze(1)

#         # 设置无效位置为很小的值，不参与排序
#         enscore_masked = enscore.masked_fill(~mask, -1e9)
#         label_masked = label.masked_fill(~mask, -1)

#         # 获取所有 pair (i, j)
#         # [B, T, 1] vs [B, 1, T] => pairwise label comparison
#         label_i = label_masked.unsqueeze(2)  # [B, T, 1]
#         label_j = label_masked.unsqueeze(1)  # [B, 1, T]
#         score_i = enscore_masked.unsqueeze(2)
#         score_j = enscore_masked.unsqueeze(1)

#         # valid pair where label[i] > label[j]
#         pair_mask = (label_i > label_j) & (label_i >= 0) & (label_j >= 0)  # [B, T, T]

#         # 计算 BPR loss: -log(sigmoid(score_i - score_j))
#         diff = score_i - score_j  # [B, T, T]
#         loss_mat = -F.logsigmoid(diff)

#         # 仅保留有效的 pairs
#         loss = loss_mat[pair_mask]

#         if loss.numel() == 0:
#             return torch.tensor(0.0, device=device)
#         return loss.mean()


# 你自己的自定义损失
class BPRLoss(nn.Module):

    def __init__(self):
        super().__init__()
        self.weight = torch.tensor([10, 30, 1000, 1000, 1000, 15])

    def bpr_loss(self, ens_diff, diff_mask, rankings):
        max_rank = diff_mask.max()

        rank_similarity = (max_rank + 1 - diff_mask) * (diff_mask > 0)
        select_similarity = rank_similarity.max(dim=-1)[0]
        possible_mask = (
            (rank_similarity == select_similarity[:, :, None]) * (diff_mask > 0)
        ).int()
        random_mask = torch.rand_like(possible_mask, dtype=torch.float32) / 10
        select_index = (possible_mask + random_mask).argmax(dim=-1)
        select_mask = F.one_hot(select_index)
        select_mask = F.pad(
            select_mask, (0, ens_diff.size(-1) - select_mask.size(-1)), "constant", 0
        )

        loss_item = (-ens_diff.sigmoid().log() * select_mask).sum(dim=-1) * (
            rankings > 0
        )

        loss_list = loss_item.sum(dim=-1) / (rankings > 0).sum(
            dim=-1
        )  # average of the list
        return loss_list.mean(), select_mask

    def convert_labels(self, labels, priority=[4, 2, 3, 1, 5, 0]):
        # labels: [batch, session, 6]
        batch, session, num_actions = labels.shape
        output = torch.full(
            (batch, session), fill_value=0, dtype=torch.long, device=labels.device
        )

        for idx, action in enumerate(priority):
            mask = (labels[:, :, action] == 1) & (output == 0)
            output[mask] = len(priority) - idx

        return output  # [batch, session], each in [0–5], or -1 if no 1 in row

    def forward(self, ens_scores, data, writer = None):
        device = ens_scores.device
        batch_size = 512
        valid = (
            torch.arange(ens_scores.size(1)).to(device)[None, :]
            < data["session_len"][:, None]
        )
        self.weight = self.weight.to(device)
        data["ranking"] = torch.sum(data["label"] * self.weight, dim=-1)
        # click_label = data["label"][:,:,0]
        # like_label = data["label"][:,:,1]
        # follow_label = data["label"][:,:,2]
        # comment_label = data["label"][:,:,3]
        # forward_label = data["label"][:,:,4]
        # long_view_label = data["label"][:,:,5]
        # data["ranking"] = (like_label + follow_label + comment_label + forward_label) * 10 + (click_label + long_view_label)
        # import pdb
        # pdb.set_trace()
        # data["ranking"] = data["label"][:, :, 0]

        # label = [
        #     "is_click",
        #     "is_like",
        #     "is_follow",
        #     "is_comment",
        #     "is_forward",
        #     "long_view",
        # ]
        # data["ranking"] = self.convert_labels(data["label"])
        # data["ranking"] = (data["label"] * weights).sum(dim=-1)
        valid_mask = valid.unsqueeze(2) * valid.unsqueeze(2).transpose(1, 2)
        rankings = torch.clamp(data["ranking"], 0, max=data["ranking"].max())
        ens_diff = ens_scores.unsqueeze(2) - ens_scores.unsqueeze(2).transpose(1, 2)
        diff_mask = (
            (rankings.unsqueeze(2) - rankings.unsqueeze(2).transpose(1, 2))
        ) * valid_mask
        loss, select_mask = self.bpr_loss(ens_diff, diff_mask, rankings)
        return loss


class MSELoss(nn.Module):

    def __init__(self):
        super().__init__()
        self.weight = torch.tensor([10, 100, 100, 100, 100, 15])

    def forward(self, ens_scores, data, writer = None):
        device = ens_scores.device
        self.weight = self.weight.to(device)
        # click_label = data["label"][:,:,1]
        # like_label = data["label"][:,:,1]
        # follow_label = data["label"][:,:,2]
        # comment_label = data["label"][:,:,3]
        # forward_label = data["label"][:,:,4]
        # long_view_label = data["label"][:,:,5]
        # data["ranking"] = click_label 
        data["ranking"] = torch.sum(data["label"] * self.weight, dim=-1)
        valid = (
            torch.arange(ens_scores.size(1)).to(device)[None, :]
            < data["session_len"][:, None]
        )
        rankings = torch.clamp(data["ranking"], 0, max=data["ranking"].max())
        loss_list = (((ens_scores - rankings) ** 2) * valid).sum(dim=-1) / valid.sum(
            dim=-1
        )
        loss = loss_list.mean()
        return 0.01 * loss

import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

class AdaptiveMSELoss(nn.Module):
    def __init__(self, num_tasks=6, init_weight=torch.tensor([0.0235, 0.2353, 0.2353, 0.2353, 0.2353, 0.0353]), alpha=0.3, beta=0.1, update_after_step=20, writer=None):
        super().__init__()
        if init_weight is None:
            init_weight = torch.ones(num_tasks)
        self.register_buffer("weight", init_weight.clone() / init_weight.sum())  # 初始化时归一化
        self.prev_auc = [0.5 for _ in range(num_tasks)]
        self.alpha = alpha
        self.beta = beta
        self.update_after_step = update_after_step
        self.writer = writer
        self.global_step = 0
        self.epoch_auc_buffer = [[] for _ in range(num_tasks)]

    def compute_auc_per_task(self, ens_scores, labels, session_len):
        B, L = ens_scores.shape
        T = labels.shape[2]
        task_aucs = [[] for _ in range(T)]  # 每个任务一个 AUC 列表

        for b in range(B):
            slen = session_len[b].item()
            for t in range(T):
                y_true = labels[b, :slen, t].cpu().numpy()
                y_pred = ens_scores[b, :slen].cpu().detach().numpy()

                if len(set(y_true)) < 2:
                    continue  # 跳过全为正/负的 session

                try:
                    auc = roc_auc_score(y_true, y_pred)
                    task_aucs[t].append(auc)
                except:
                    continue

        return task_aucs

    def finalize_epoch(self, writer=None):
        # 平均每个任务的 AUC
        mean_aucs = []
        for t, task_aucs in enumerate(self.epoch_auc_buffer):
            if len(task_aucs) == 0:
                auc = 0.5
            else:
                auc = sum(task_aucs) / len(task_aucs)
            mean_aucs.append(auc)

        # 更新权重
        self.update_weights_by_auc(mean_aucs, writer)
        # 清空缓存
        self.epoch_auc_buffer = [[] for _ in range(len(mean_aucs))]

    def update_weights_by_auc(self, curr_aucs, writer=None):
        if self.global_step < self.update_after_step:
            self.prev_auc = curr_aucs
            return  # 初期不更新

        new_weights = []
        for i, (curr, prev) in enumerate(zip(curr_aucs, self.prev_auc)):
            delta = -1 * (prev - curr) # AUC下降为正，提升为负
            factor = 1.0 + self.alpha * delta / max(prev, 1e-6) + self.beta * (1.0 - curr)
            factor = max(0.1, factor)  # 限制最小缩放
            new_w = self.weight[i] * factor
            new_weights.append(new_w)

        new_weights = torch.tensor(new_weights, device=self.weight.device)
        new_weights = new_weights / new_weights.sum()  # 保证和为1

        log_str = f"[Step {self.global_step}] AUCs: {['%.4f' % x for x in curr_aucs]} | New Weights: {['%.4f' % x.item() for x in new_weights]}"
        logging.info(log_str)

        if writer is not None:
            for i, (curr_auc, norm_w) in enumerate(zip(curr_aucs, new_weights)):
                writer.add_scalar(f"AUC/task_{i}", curr_auc, self.global_step)
                writer.add_scalar(f"Weight/task_{i}", norm_w.item(), self.global_step)

        self.weight = new_weights
        self.prev_auc = curr_aucs

    def forward(self, ens_scores, data, writer = None):
        device = ens_scores.device
        labels = data["label"]  # [B, L, 6]
        session_len = data["session_len"]

        # 动态调整权重
        batch_task_aucs = self.compute_auc_per_task(ens_scores, labels, session_len)
        for t in range(labels.shape[2]):
            self.epoch_auc_buffer[t].extend(batch_task_aucs[t])  # 按任务拼接 AUCs

        weight = self.weight.to(device)

        # 加权排名标签
        data["ranking"] = torch.sum(labels * weight, dim=-1)

        valid = (
            torch.arange(ens_scores.size(1), device=device)[None, :]
            < session_len[:, None]
        )

        rankings = torch.clamp(data["ranking"], 0, max=data["ranking"].max())
        loss_list = (((ens_scores - rankings) ** 2) * valid).sum(dim=-1) / valid.sum(dim=-1)
        loss = loss_list.mean()

        return  200 * loss


class BCELoss(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, ens_scores, data, writer = None):
        device = ens_scores.device
        label = data["label"][:, :, 0]
        session_len = data["session_len"]
        """
        pre: [batch, session]
        label: [batch, session]
        session_len: [batch]
        """
        batch_size, session_max = label.shape
        device = label.device

        # 构造 mask
        mask = torch.arange(session_max, device=device).expand(
            batch_size, session_max
        ) < session_len.unsqueeze(
            1
        )  # [batch, session]

        # 只保留有效位置的数据
        ens_scores_valid = ens_scores[mask]  # shape: [total_valid_positions]
        label_valid = label[mask].float()  # shape: [total_valid_positions]

        # 直接用 BCE 计算
        loss = F.binary_cross_entropy(ens_scores_valid, label_valid, reduction="mean")
        return loss


# 动态获取损失函数
def get_loss_fn(loss_name: str, custom_module: str = None):
    """
    根据名字返回损失函数实例。优先查 torch.nn，其次查自定义模块（如当前文件或指定模块）。

    参数：
        loss_name (str): 损失函数的类名，如 'CrossEntropyLoss' 或 'BPRLoss'
        custom_module (str, optional): 其他模块名（字符串），如 'my_custom_losses'

    返回：
        实例化的损失函数
    """

    # 优先从当前文件找（losses.py）
    if hasattr(__import__(__name__), loss_name):
        return getattr(__import__(__name__), loss_name)()

    # 再尝试从 torch.nn 中找
    if hasattr(nn, loss_name):
        return getattr(nn, loss_name)()

    # 如果指定了其他模块，尝试从那里导入
    if custom_module:
        module = importlib.import_module(custom_module)
        if hasattr(module, loss_name):
            return getattr(module, loss_name)()

    raise ValueError(f"Loss function '{loss_name}' not found.")
