import torch
import torch.nn as nn
from modules import *
import torch.nn.functional as F
import matplotlib.pyplot as plt
import os
from datetime import datetime
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LinearRegression

def compute_pxtr_auc_per_session(score_list, label, session_len):
    """
    计算每个 pxtr 在所有有效 session 中的 AUC 均值
    输入:
        score_list: [B, S, 6]
        label:      [B, S, 6]
        session_len:[B]
    输出:
        aucs: [6]，每个 pxtr 的平均 AUC
    """
    B, S, K = score_list.shape
    auc_lists = [[] for _ in range(K)]  # 每个 pxtr 一个 list

    for b in range(B):
        valid_len = session_len[b].item()
        if valid_len == 0:
            continue

        for k in range(K):
            preds = score_list[b, :valid_len, k].detach().cpu().numpy()
            targets = label[b, :valid_len, k].detach().cpu().numpy()
            # 仅在正负样本都有时计算 AUC
            if np.any(targets == 0) and np.any(targets == 1):
                try:
                    auc = roc_auc_score(targets, preds)
                    auc_lists[k].append(auc)
                except Exception:
                    pass

    # 求每个 pxtr 的 AUC 均值，若无数据则设为 0.0
    aucs = [float(np.mean(pxtr_aucs)) if len(pxtr_aucs) > 0 else 0.0 for pxtr_aucs in auc_lists]
    return aucs  # shape: [6]

def check_linearRegression(x_vals,y_vals):
    x = x_vals.reshape(-1, 1)
    y = y_vals.reshape(-1, 1)

    reg = LinearRegression().fit(x, y)
    r2 = reg.score(x, y)

    print("斜率:", reg.coef_[0][0])
    print("截距:", reg.intercept_[0])
    print("R^2:", r2)

class UMER(nn.Module):

    def __init__(self, args):
        super().__init__()
        self.device = args.device
        self.umnn_transformer = args.umnn
        self.hidden_dim = 64  # 最终输出维度 dim
        self.item_id_vocab_size = 4371899
        self.item_class_vocab_size = 69
        self.emb_dim = 16  # id 和 class embedding 的维度
        self.user_num = 1000
        self.u_emb_size = 32
        self.intent_emb_size = 16
        self.intent_num = 408 # 6 * 68 六种行为✖68种河图类目
        self.s_emb_size = 32
        self.num_heads = 2
        self.num_layers = 2
        self.i_emb_size = 16
        self.dropout = 0.1
        self.cross_attention = 1
        self.cross_attn_qsize = 32
        self.encoder = "GRU4Rec"
        self.context_emb_size = 0

        # 定义 12 个 embedding 层：每种行为都有 id 和 class
        self.behavior_list = ["is_click", "is_like", "is_follow", "is_comment", "is_forward", "long_view"]
        # self.behavior_list = [
        #     "is_like",
        #     "is_follow",
        #     "is_comment",
        #     "is_forward",
        #     "long_view",
        # ]
        self.model_num = len(self.behavior_list)
        self.id_embeddings = nn.ModuleDict()
        self.class_embeddings = nn.ModuleDict()
        self.behavior_fc = nn.ModuleDict()

        for behavior in self.behavior_list:
            self.id_embeddings[behavior] = nn.Embedding(
                self.item_id_vocab_size, self.emb_dim, padding_idx=0
            )
            self.class_embeddings[behavior] = nn.Embedding(
                self.item_class_vocab_size, self.emb_dim, padding_idx=0
            )
            self.behavior_fc[behavior] = nn.Linear(self.emb_dim * 2, self.hidden_dim)
        # 将六个行为的向量 concat 后降维
        self.his_final_fc = nn.Linear(self.hidden_dim * self.model_num, self.hidden_dim)

        self.intent_linear = nn.Linear(self.hidden_dim, self.hidden_dim)

        # item embedding
        self.iid_embeddings = nn.Embedding(self.item_id_vocab_size, self.i_emb_size)
        self.item_intent_embedding = nn.Embedding(self.intent_num, self.intent_num)
        self.im_emb_size = 0
        if self.item_class_vocab_size > 0:
            self.item_embeddings = nn.Embedding(
                self.item_class_vocab_size, self.emb_dim
            )
            self.im_emb_size = self.emb_dim
        # user embedding
        self.uid_embeddings = nn.Embedding(self.user_num, self.u_emb_size)
        # intent embedding
        self.intent_embeddings = nn.Linear(self.intent_num, self.intent_emb_size)
        # score embedding
        self.score_embeddings = nn.Linear(self.model_num, self.s_emb_size)

        # self attention (from KDA)
        self.head_num = self.num_heads
        self.layer_num = self.num_layers
        # item self-att
        self.item_emb_size = self.i_emb_size + self.im_emb_size
        self.i_attn_head = MultiHeadAttention(
            self.item_emb_size, self.head_num, bias=False
        )
        self.i_W1 = nn.Linear(self.item_emb_size, self.item_emb_size)
        self.i_W2 = nn.Linear(self.item_emb_size, self.item_emb_size)
        self.dropout_layer = nn.Dropout(self.dropout)
        self.i_layer_norm = nn.LayerNorm(self.item_emb_size)

        # score self-att
        self.score_emb_size = self.s_emb_size
        self.s_attn_head = layers.MultiHeadAttention(
            self.score_emb_size, self.head_num, bias=False
        )
        self.s_W1 = nn.Linear(self.score_emb_size, self.score_emb_size)
        self.s_W2 = nn.Linear(self.score_emb_size, self.score_emb_size)
        self.s_layer_norm = nn.LayerNorm(self.score_emb_size)

        # cross attention
        self.act_func = nn.ReLU
        self.cross_attn_qsize = self.cross_attn_qsize
        self.cross_attention = self.cross_attention
        if self.cross_attention:
            self.intent_score_attention = CrossAtt(
                input_qsize=self.intent_num,
                input_vsize=self.score_emb_size,
                query_size=self.score_emb_size,
                key_size=self.score_emb_size,
                value_size=self.score_emb_size,
            )
            self.intent_item_attention = CrossAtt(
                input_qsize=self.intent_num,
                input_vsize=self.item_emb_size,
                query_size=self.item_emb_size,
                key_size=self.item_emb_size,
                value_size=self.item_emb_size,
            )
        else:
            self.intent_score_embeddings = nn.Sequential(
                nn.Linear(self.intent_num, self.cross_attn_qsize),
                self.act_func(),
                nn.Linear(self.cross_attn_qsize, self.score_emb_size, bias=False),
            )

            self.intent_item_embeddings = nn.Sequential(
                nn.Linear(self.intent_num, self.cross_attn_qsize),
                self.act_func(),
                nn.Linear(self.cross_attn_qsize, self.item_emb_size, bias=False),
            )
        # weight
        self.weight_embeddings = nn.Linear(
            self.item_emb_size
            + self.s_emb_size
            + self.intent_emb_size
            + self.u_emb_size,
            self.model_num,
        )

        # encoder
        self.encoder_name = self.encoder
        self.intent_pred_size = self.intent_emb_size + self.context_emb_size
        self.his_item_dim = self.intent_emb_size + self.i_emb_size
        if self.encoder_name == "GRU4Rec":
            self.encoder = GRU4RecEncoder(
                self.intent_pred_size, hidden_size=128
            )
            self.item_encoder = GRU4RecEncoder(
                self.his_item_dim, hidden_size=128
            )
        elif self.encoder_name == "BERT4Rec":
            self.encoder = BERT4RecEncoder(
                self.intent_pred_size, self.max_his, num_layers=2, num_heads=2
            )
            self.item_encoder = BERT4RecEncoder(
                self.his_item_dim, self.max_his, num_layers=2, num_heads=2
            )
        else:
            raise ValueError("Invalid sequence encoder.")
        self.intent_pred_size = 0
        self.pred_layer = nn.Linear(
            self.intent_pred_size
            + self.his_item_dim
            + self.context_emb_size
            + self.u_emb_size,
            self.intent_num,
        )

        self.hidden_dims = [64, 64]
        self.num_integration_steps = 40
        self.in_d = self.u_emb_size + self.im_emb_size+ self.i_emb_size + 1
        # self.in_d = self.u_emb_size  + 1
        #UMNN单调神经网络
        self.umnn_networks = nn.ModuleList([
            MonotonicNN(in_d=self.in_d, hidden_layers=self.hidden_dims, nb_steps=self.num_integration_steps)
            for _ in range(self.model_num)
        ])

    def forward(self, data):
        # use_seq = self.seq_encoder(data)
        # user_intent = self.predict_intent(use_seq)
        user_intent = self.predict_intent(data)
        pxtr_weight, ensemble_score, u_loss = self.predict_ensemble(data, user_intent)
        # ensemble_score = torch.sigmoid(ensemble_score) 
        if self.training:
            return ensemble_score, pxtr_weight, u_loss
        else:
            return ensemble_score, pxtr_weight

    def predict_intent(self, data):
        '''
        # load datas
        history_context = data["his_context_mh"]
        history_intents = data["his_intents"].float()
        lengths = data["history_len"]
        current_context = data["context_mh"]
        batch_size = data["batch_size"]

        # get history encoding
        his_context_emb = self.context_embeddings(history_context)
        his_intents_emb = self.intent_embeddings(history_intents)
        his_embedding = torch.cat([his_context_emb, his_intents_emb], dim=-1)
        his_vector = self.encoder(his_embedding, lengths)
        '''


        # get item history encoding
        his_item_int_id = data["his_item_behavior"] * 68 + data["his_item_class"] - 1
        data["his_item_int"] = self.item_intent_embedding(his_item_int_id)
        # data["his_item_int"] = F.one_hot(his_item_int_id, num_classes=self.intent_num).float()
        his_item_emb = self.iid_embeddings(data["his_item_id"])
        his_item_intents = self.intent_embeddings(data["his_item_int"].float())
        his_item_embedding = torch.cat([his_item_emb, his_item_intents], dim=-1)
        his_item_vector = self.item_encoder(
            his_item_embedding, data["history_len"]
        )

        # other current embeddings
        # context_emb = self.context_embeddings(current_context)
        user_emb = self.uid_embeddings(data["u_id"])

        # current_embeddings = torch.cat(
        #     [context_emb, user_emb], dim=-1
        # )  # batch size * intent num * embedding dim
        current_embeddings = user_emb

        # predict intent probability
        pred_intents = self.pred_layer(
            torch.cat([current_embeddings, his_item_vector], dim=-1)
        ).softmax(dim=-1)

        return pred_intents

    # def seq_encoder(self, data):
    #     history_len = data["history_len"]  # [B, 6]
    #     B = history_len.size(0)
    #     behavior_outputs = []

    #     for i, behavior in enumerate(self.behavior_list):
    #         item_ids = data[f"his_{behavior}_item_id"]  # [B, T]
    #         item_classes = data[f"his_{behavior}_item_class"]  # [B, T]
    #         id_emb = self.id_embeddings[behavior](item_ids)  # [B, T, emb_dim]
    #         class_emb = self.class_embeddings[behavior](item_classes)  # [B, T, emb_dim]

    #         emb_cat = torch.cat([id_emb, class_emb], dim=-1)  # [B, T, 2*emb_dim]
    #         emb_cat = self.behavior_fc[behavior](emb_cat)  # [B, T, hidden_dim]

    #         # Mask padding tokens
    #         valid_len = history_len[:, i].unsqueeze(1)  # [B, 1]
    #         mask = (
    #             torch.arange(item_ids.size(1), device=item_ids.device).unsqueeze(0)
    #             < valid_len
    #         )  # [B, T]
    #         mask = mask.unsqueeze(-1).float()  # [B, T, 1]

    #         emb_masked = emb_cat * mask  # [B, T, hidden_dim]
    #         summed = emb_masked.sum(dim=1)  # [B, hidden_dim]
    #         avg_pooled = summed / (valid_len.float() + 1e-8)  # [B, hidden_dim]
    #         behavior_outputs.append(avg_pooled)

    #     # [B, hidden_dim * 6] -> [B, hidden_dim]
    #     concat = torch.cat(behavior_outputs, dim=1)
    #     final_output = self.his_final_fc(concat)  # [B, hidden_dim]
    #     return final_output
    
    def check_monotonic_consistency(self, a, b):
        """
        检查：如果 a[i] > a[j]，那么是否 b[i] > b[j]
        返回 False 表示不满足单调一致性
        """
        a = a.squeeze(1)
        b = b.squeeze(1)
        n = len(a)
        for i in range(n):
            for j in range(i + 1, n):
                if a[i] > a[j] and b[i] <= b[j]:
                    return False
                if a[i] < a[j] and b[i] >= b[j]:
                    return False
        return True

    def Monotonic_loss(self, input_list, output_list, session_len, margin = 0.0):
        device = input_list.device
        total_loss = 0.0
        total_pairs = 0
        start_idx = 0

        for slen in session_len:
            slen = slen.item()
            if slen <= 1:
                continue

            # Slice current session
            x = input_list[start_idx:start_idx + slen]  # [L]
            y = output_list[start_idx:start_idx + slen]  # [L]
            start_idx += slen

            # Vectorized pairwise matrices
            x_i, x_j = x.unsqueeze(0), x.unsqueeze(1)  # [L, L]
            y_i, y_j = y.unsqueeze(0), y.unsqueeze(1)

            # Compare all i < j where x[i] > x[j]
            mask = (x_i > x_j)  # [L, L]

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
            mask = torch.arange(max_session_len, device=pxtr.device)[None, :] < session_len[:, None]  # [B, T]

            flat_x_d = x_d[mask]  # [Total_Len]
            item_id_idx = item_id_embedding[mask] # [Total_Len,16]
            item_class_idx = item_class_embedding[mask] # [Total_Len,16]

            flat_batch_idx = torch.arange(batch_size, device=pxtr.device).unsqueeze(1).expand(-1, max_session_len)[mask]  # [Total_Len]
            # ---- Step 2: Get corresponding user embedding ----
            flat_h = torch.cat([user_embedding[flat_batch_idx], item_id_idx, item_class_idx], dim=-1)  # [Total_Len, D]
            # flat_h = torch.cat([user_embedding[flat_batch_idx]], dim=-1)
            flat_x_d_input = flat_x_d.unsqueeze(-1)  # [Total_Len, 1]
    
            # ---- Step 3: Forward through net ----
            flat_x_d_out = net(flat_x_d_input, flat_h).squeeze(-1)  # [Total_Len]
            u_loss += self.Monotonic_loss(flat_x_d, flat_x_d_out, session_len)

            
            # # 可视化
            # if (idx==4):
            #     plt.rcParams.update({
            #         "font.family": "serif",        # 学术论文常用字体
            #         "font.size": 12,               # 合理字号
            #         "axes.spines.top": False,      # 去掉顶部边框
            #         "axes.spines.right": False,    # 去掉右侧边框
            #         "axes.grid": True,             # 默认开启网格
            #         "grid.alpha": 0.3              # 网格透明度
            #     })

            #     plt.figure(figsize=(10, 4))

            #     # 绘制原始输入
            #     # plt.plot(
            #     #     flat_x_d[0:session_len[0]].detach().cpu().numpy(),
            #     #     label='Original $pxtr$',
            #     #     marker='o',
            #     #     linestyle='-',
            #     #     linewidth=2,
            #     #     markersize=5,
            #     #     color='steelblue'
            #     # )

            #     # 绘制 UMNN 输出
            #     plt.plot(
            #         flat_x_d_out[0:session_len[0]].detach().cpu().numpy(),
            #         label='UMNN Transformed',
            #         marker='o',
            #         linestyle='-',
            #         linewidth=2,
            #         markersize=5,
            #         color='darkorange'
            #     )

            #     # 设置标题与坐标轴
            #     plt.title('UMNN Transformed Pxtr', fontsize=13, fontweight='semibold')
            #     plt.xlabel('Sequence Index', fontsize=12)
            #     plt.ylabel('Score', fontsize=12)

            #     # 设置图例
            #     plt.legend(loc='upper right', fontsize=11, frameon=False)

            #     # 增加刻度线可读性
            #     plt.xticks(fontsize=11)
            #     plt.yticks(fontsize=11)

            #     # 保存图像
            #     date_str = datetime.now().strftime("%Y-%m-%d-%H-%M")
            #     save_path = f"./picture/UMNN_transformed/{date_str}/pltr.pdf"
            #     os.makedirs(os.path.dirname(save_path), exist_ok=True)
            #     plt.tight_layout()
            #     plt.savefig(save_path, dpi=300, bbox_inches='tight')
            #     print(f"✅ Saved visualization to {save_path}")
            #     import pdb
            #     pdb.set_trace()

            # if (idx == 0):
            #     import matplotlib.pyplot as plt
            #     from datetime import datetime
            #     import os

            #     plt.rcParams.update({
            #         "font.family": "serif",
            #         "font.size": 12,
            #         "axes.spines.top": False,
            #         "axes.spines.right": False,
            #         "axes.grid": True,
            #         "grid.alpha": 0.3
            #     })

            #     plt.figure(figsize=(6, 5))

            #     # 原始输入作为横坐标，UMNN 输出作为纵坐标
            #     x_vals = flat_x_d[0:session_len[0]].detach().cpu().numpy()
            #     y_vals = flat_x_d_out[0:session_len[0]].detach().cpu().numpy()
            #     check_linearRegression(x_vals, y_vals)

            #     plt.scatter(
            #         x_vals,
            #         y_vals,
            #         label='UMNN Transformation',
            #         color='darkorange',
            #         s=40,
            #         edgecolor='k',
            #         alpha=0.8
            #     )

            #     # 设置标题与坐标轴
            #     plt.title('UMNN Transformation: Input vs Output', fontsize=13, fontweight='semibold')
            #     plt.xlabel('Original Pxtr', fontsize=12)
            #     plt.ylabel('UMNN Transformed Pxtr', fontsize=12)

            #     # 设置图例
            #     plt.legend(loc='upper left', fontsize=11, frameon=False)

            #     # 设置刻度
            #     plt.xticks(fontsize=11)
            #     plt.yticks(fontsize=11)

            #     # 保存图像
            #     date_str = datetime.now().strftime("%Y-%m-%d-%H-%M")
            #     save_path = f"./picture/UMNN_transformed/{date_str}/pxtr_mapping.pdf"
            #     os.makedirs(os.path.dirname(save_path), exist_ok=True)
            #     plt.tight_layout()
            #     plt.savefig(save_path, dpi=300, bbox_inches='tight')
            #     print(f"✅ Saved visualization to {save_path}")

            # ---- Step 4: Scatter back to output ----
            x_d_out = torch.zeros_like(x_d)  # [B, T]
            x_d_out[mask] = flat_x_d_out  # put back valid entries

            pxtr_out[:, :, idx] = x_d_out  # store channel output

        return pxtr_out, u_loss  # [B, T, 6]

    def predict_ensemble(self, data, intent):
        # load data
        user_id, item_list = data["u_id"], data["session_item_id"]
        item_metadata, score_list = (
            data["session_item_class"],
            # data["pxtr"][:, :, 1:].float(),
            data["pxtr"].float(),
        )
        #umnn单调变换
        u_loss = 0

        auc_origin = compute_pxtr_auc_per_session(score_list, data["label"], data["session_len"])
        if self.umnn_transformer:
            score_list, u_loss = self.umnn(score_list, data)
        lengths = data["session_len"]
        auc_umnn = compute_pxtr_auc_per_session(score_list, data["label"], data["session_len"])
        valid_mask = (
            torch.arange(item_list.size(1)).to(self.device)[None, :] < lengths[:, None]
        )
        valid_mask2 = valid_mask.unsqueeze(-1) * valid_mask.unsqueeze(-1).transpose(
            -1, -2
        )

        # intent embedding
        h_int = intent.unsqueeze(1)
        # item embedding
        h_iid = self.iid_embeddings(item_list)  # batch * list_length * i_emb_size
        if item_metadata != None:
            h_im = self.item_embeddings(
                item_metadata
            ).squeeze()  # batch * list_length * im_emb_size
            h_i = torch.cat([h_iid, h_im], dim=2)
        else:
            h_i = h_iid

        # user embedding
        h_u = F.relu(
            self.uid_embeddings(user_id).unsqueeze(1).repeat(1, h_i.size(1), 1)
        )  # batch * u_emb_size

        # self attention
        # item self-att
        for i in range(self.layer_num):
            residual = h_i
            h_i = self.i_attn_head(h_i, h_i, h_i)
            h_i = self.i_W1(h_i)
            h_i = self.i_W2(h_i.relu())
            h_i = self.dropout_layer(h_i)
            h_i = self.i_layer_norm(h_i + residual)
        # score self-att

        h_s = self.score_embeddings(score_list)
        for i in range(self.layer_num):
            residual = h_s
            h_s = self.s_attn_head(h_s, h_s, h_s)
            h_s = self.s_W1(h_s)
            h_s = self.s_W2(h_s.relu())
            h_s = self.dropout_layer(h_s)
            h_s = self.s_layer_norm(h_s + residual)

        # cross-attention
        if self.cross_attention:
            item_xatt, item_xatt_w = self.intent_item_attention(
                h_int,
                h_i,
                valid=valid_mask2,
                scale=1
                / torch.sqrt(torch.tensor(self.cross_attn_qsize, dtype=torch.float32)),
                act_v=None,
            )
            score_xatt, score_xatt_w = self.intent_score_attention(
                h_int,
                h_s,
                valid=valid_mask2,
                scale=1
                / torch.sqrt(torch.tensor(self.cross_attn_qsize, dtype=torch.float32)),
                act_v=None,
            )
        else:
            item_intent = self.intent_item_embeddings(h_int)  # B * 1 * d_v
            score_intent = self.intent_score_embeddings(h_int)
            item_xatt = torch.mul(h_i, item_intent)
            score_xatt = torch.mul(h_s, score_intent)

        # to weight
        h_intent = F.relu(self.intent_embeddings(h_int).repeat(1, h_i.size(1), 1))
        all_xatt = torch.cat([item_xatt, score_xatt, h_u, h_intent], dim=-1)
        weights = self.weight_embeddings(all_xatt)
        ens_score = torch.mul(weights, score_list).sum(dim=2)
        return weights, ens_score, u_loss
