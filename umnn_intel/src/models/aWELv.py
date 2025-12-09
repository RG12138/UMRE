import torch
import torch.nn as nn
from modules import *
import torch.nn.functional as F
import matplotlib.pyplot as plt
import os
from datetime import datetime
from sklearn.metrics import roc_auc_score

class aWELv(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.device = args.device
        self.model_num = 6
        self.user_num = 1000
        self.umnn_transformer = args.umnn
        self.uid_embeddings = torch.nn.Embedding(self.user_num, 32)
        self.model_embeddings = torch.nn.Embedding(self.model_num, 32)

        # umnn
        self.hidden_dims = [64, 64]
        self.num_integration_steps = 20
        self.u_emb_size = 32
        self.im_emb_size = 16
        self.i_emb_size = 16
        self.in_d = self.u_emb_size + self.im_emb_size + self.i_emb_size + 1
        # UMNN单调神经网络
        self.umnn_networks = nn.ModuleList(
            [
                MonotonicNN(
                    in_d=self.in_d,
                    hidden_layers=self.hidden_dims,
                    nb_steps=self.num_integration_steps,
                )
                for _ in range(self.model_num)
            ]
        )
        # user embedding
        self.item_id_vocab_size = 4371899
        self.item_class_vocab_size = 69
        self.emb_dim = 16
        self.item_embeddings = nn.Embedding(self.item_class_vocab_size, self.emb_dim)
        self.uid_embeddings = nn.Embedding(self.user_num, self.u_emb_size)
        self.iid_embeddings = nn.Embedding(self.item_id_vocab_size, self.i_emb_size)
            
    def Monotonic_loss(self, input_list, output_list, session_len, margin=0.0):
        device = input_list.device
        total_loss = 0.0
        total_pairs = 0
        start_idx = 0

        for slen in session_len:
            slen = slen.item()
            if slen <= 1:
                continue

            # Slice current session
            x = input_list[start_idx : start_idx + slen]  # [L]
            y = output_list[start_idx : start_idx + slen]  # [L]
            start_idx += slen

            # Vectorized pairwise matrices
            x_i, x_j = x.unsqueeze(0), x.unsqueeze(1)  # [L, L]
            y_i, y_j = y.unsqueeze(0), y.unsqueeze(1)

            # Compare all i < j where x[i] > x[j]
            mask = x_i > x_j  # [L, L]

            # Hinge-style pairwise loss: margin + y[j] - y[i] should be ≤ 0
            pairwise_loss = F.relu(margin + y_j - y_i)

            valid_loss = pairwise_loss[mask]  # [N_pairs_violated]
            total_loss += valid_loss.sum()
            total_pairs += mask.sum()

        if total_pairs == 0:
            return torch.tensor(0.0, device=device)
        else:
            return total_loss / total_pairs

    def umnn(self, pxtr, data):
        session_len = data["session_len"]
        user_id = data["u_id"]
        item_id = data["session_item_id"]
        item_class = data["session_item_class"]
        user_embedding = self.uid_embeddings(user_id)
        item_id_embedding = self.iid_embeddings(item_id)
        item_class_embedding = self.item_embeddings(item_class)
        batch_size, max_session_len, _ = pxtr.shape

        pxtr_out = torch.zeros_like(pxtr)  # [B, T, 6]

        u_loss = 0
        for idx, net in enumerate(self.umnn_networks):
            x_d = pxtr[:, :, idx]  # [B, T]
            # ---- Step 1: Flatten valid parts ----
            mask = (
                torch.arange(max_session_len, device=pxtr.device)[None, :]
                < session_len[:, None]
            )  # [B, T]

            flat_x_d = x_d[mask]  # [Total_Len]
            item_id_idx = item_id_embedding[mask]  # [Total_Len,16]
            item_class_idx = item_class_embedding[mask]  # [Total_Len,16]

            flat_batch_idx = (
                torch.arange(batch_size, device=pxtr.device)
                .unsqueeze(1)
                .expand(-1, max_session_len)[mask]
            )  # [Total_Len]
            # ---- Step 2: Get corresponding user embedding ----
            flat_h = torch.cat(
                [user_embedding[flat_batch_idx], item_id_idx, item_class_idx], dim=-1
            )  # [Total_Len, D]
            flat_x_d_input = flat_x_d.unsqueeze(-1)  # [Total_Len, 1]

            # ---- Step 3: Forward through net ----
            flat_x_d_out = net(flat_x_d_input, flat_h).squeeze(-1)  # [Total_Len]
            u_loss += self.Monotonic_loss(flat_x_d, flat_x_d_out, session_len)

            # ---- Step 4: Scatter back to output ----
            x_d_out = torch.zeros_like(x_d)  # [B, T]
            x_d_out[mask] = flat_x_d_out  # put back valid entries

            pxtr_out[:, :, idx] = x_d_out  # store channel output

        return pxtr_out, u_loss  # [B, T, 6]

    def forward(self, data):
        score_list = data["pxtr"].float()
        u_loss = 0
        if self.umnn_transformer:
            score_list, u_loss = self.umnn(score_list, data)
        user_id = data["u_id"]
        model_num = score_list.size(2)  # batch * list_length * base_num

        h_u = self.uid_embeddings(user_id)  # batch * hidden_size
        weights = []
        for m in range(model_num):
            h_m = self.model_embeddings(
                torch.LongTensor([m]).to(self.device)
            )  # 1 * hidden_size
            weights.append(
                torch.mul(h_u, h_m.squeeze()[None, :]).sum(dim=1).unsqueeze(1)
            )  # batch * hidden_size
        w = (
            torch.cat(weights, dim=1)
            .unsqueeze(1)
            .repeat(1, score_list.size(1), 1)
            .softmax(dim=-1)
        )
        ens_score = torch.mul(w, score_list).sum(dim=2)  # batch * list_length

        if self.training:
            return ens_score, 0, u_loss
        else:
            return ens_score, 0