import torch
import torch.nn as nn
from modules import *
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, args, input_dim=6, hidden_dims=[32, 16]):
        super(MLP, self).__init__()
        layers = []
        self.s_emb_size = 16
        self.score_embeddings = nn.Linear(input_dim, self.s_emb_size)
        self.umnn_transformer = args.umnn
        dims = [self.s_emb_size] + hidden_dims

        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.ReLU())

        # 输出层：映射为单个分数（不加 bias）
        layers.append(nn.Linear(hidden_dims[-1], 1, bias=False))

        self.mlp = nn.Sequential(*layers)

        # umnn
        self.model_num = 6
        self.hidden_dims = [64, 64]
        self.num_integration_steps = 20
        self.user_num = 1000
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

            """
            # 可视化
            if (idx==4):
                plt.figure(figsize=(10, 4))
                plt.plot(flat_x_d[0:session_len[0]].detach().cpu().numpy(), label='Input x_seq', marker='o')
                plt.plot(flat_x_d_out[0:session_len[0]].detach().cpu().numpy(), label='UMNN Transformed', marker='x')
                plt.title('x_seq vs x_transformed')
                plt.xlabel('Sequence Index')
                plt.ylabel('Value')
                plt.legend()
                plt.grid(True)

                date_str = datetime.now().strftime("%Y-%m-%d-%H-%M")
                save_path = f"./picture/UMNN_transformed/{date_str}/pltr.jpg"
                if save_path:
                    os.makedirs(os.path.dirname(save_path), exist_ok=True)
                    plt.savefig(save_path, dpi=300, bbox_inches='tight')
                    print(f"Saved visualization to {save_path}")

                plt.close()  # prevent plot from displaying in headless mode
                import pdb
                pdb.set_trace()
            """

            # ---- Step 4: Scatter back to output ----
            x_d_out = torch.zeros_like(x_d)  # [B, T]
            x_d_out[mask] = flat_x_d_out  # put back valid entries

            pxtr_out[:, :, idx] = x_d_out  # store channel output

        return pxtr_out, u_loss  # [B, T, 6]

    def forward(self, data):
        """
        Args:
            data: FloatTensor [batch, session, 5]
            session_len: LongTensor [batch]
        Returns:
            probs: FloatTensor [batch, session]
        """
        session_len = data["session_len"]
        pxtr = data["pxtr"].float()
        u_loss = 0
        if self.umnn_transformer:
            pxtr, u_loss = self.umnn(pxtr, data)
        pxtr = self.score_embeddings(pxtr)
        batch_size, session_max_len, _ = pxtr.shape
        device = pxtr.device

        # Flatten to [batch * session, input_dim] for point-wise MLP
        data_flat = pxtr.view(-1, pxtr.size(-1))  # [B*S, 5]

        # Forward through MLP
        logits = self.mlp(data_flat)  # [B*S, 1]
        logits = logits.view(batch_size, session_max_len)  # [B, S]

        # Apply sigmoid
        # probs = torch.sigmoid(logits)
        probs = logits

        # Apply mask
        mask = torch.arange(session_max_len, device=device).unsqueeze(
            0
        ) < session_len.unsqueeze(1)
        probs = probs * mask.float()

        if self.training:
            return probs, 0, u_loss
        else:
            return probs, 0
