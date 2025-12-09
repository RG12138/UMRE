import torch
import torch.nn as nn
from .NeuralIntegral import NeuralIntegral
from .ParallelNeuralIntegral import ParallelNeuralIntegral


def _flatten(sequence):
    flat = [p.contiguous().view(-1) for p in sequence]
    return torch.cat(flat) if len(flat) > 0 else torch.tensor([])


# class IntegrandNN(nn.Module):
#     def __init__(self, in_d, hidden_layers):
#         super(IntegrandNN, self).__init__()
#         self.net = []
#         hs = [in_d] + hidden_layers + [1]
#         for h0, h1 in zip(hs, hs[1:]):
#             self.net.extend(
#                 [
#                     nn.Linear(h0, h1),
#                     nn.ReLU(),
#                 ]
#             )
#         self.net.pop()  # pop the last ReLU for the output layer
#         self.net.append(nn.ELU())
#         self.net = nn.Sequential(*self.net)

#     def forward(self, x, h):
#         return self.net(torch.cat((x, h), 1)) + 1.0

class IntegrandNN(nn.Module):
    def __init__(self, h_dim, hidden_layers, fourier_dim=16):
        super(IntegrandNN, self).__init__()
        h_dim = h_dim - 1
        # 可学习的 Fourier 特征频率
        self.freqs = nn.Parameter(torch.randn(fourier_dim) * 10)

        # h 的归一化
        self.h_norm = nn.LayerNorm(h_dim)

        # h -> FiLM 参数
        self.h_to_scale = nn.Linear(h_dim, hidden_layers[0])
        self.h_to_shift = nn.Linear(h_dim, hidden_layers[0])
        nn.init.constant_(self.h_to_scale.bias, 1.0)  # scale 初值 ≈ 1
        nn.init.constant_(self.h_to_shift.bias, 0.0)  # shift 初值 ≈ 0

        # MLP（只吃 X 特征，不 concat h）
        in_d = 2 * fourier_dim
        net = []
        hs = [in_d] + hidden_layers + [1]
        for h0, h1 in zip(hs, hs[1:]):
            net.append(nn.Linear(h0, h1))
            net.append(nn.ReLU())
        net.pop()  # 去掉最后一层 ReLU
        # net.append(nn.ELU())  # 输出激活
        net.append(nn.Softplus(beta=1))
        self.net = nn.Sequential(*net)

    def forward(self, x, h):
        """
        x: [N,1]
        h: [N,h_dim]
        """
        # Fourier 特征编码 X
        x_proj = x * self.freqs * 1000 # [N, fourier_dim]
        x_enc = torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)  # [N, 2*fourier_dim]

        # 经过 MLP 得到基础特征
        x_feat = self.net[:-2](x_enc)  # 取到倒数第二层（去掉最后 linear+elu）

        # h 归一化并生成调制参数
        h = self.h_norm(h)
        scale = 1.0 + 0.1 * torch.tanh(self.h_to_scale(h))  # 稳定调制
        shift = self.h_to_shift(h)

        # FiLM 调制
        x_mod = scale * x_feat + shift

        # 通过最后的 Linear + ELU
        out = self.net[-2](x_mod)  # linear
        out = self.net[-1](out)    # elu
        # return out + 1.0
        return out

class MLP(nn.Module):
    def __init__(self, input_d, output_d):
        super(MLP, self).__init__()
        self.hidden_dim = 64
        # 定义三层：输入层 -> 隐藏层 -> 输出层
        self.fc1 = nn.Linear(input_d, self.hidden_dim)
        self.act1 = nn.ReLU()
        self.fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.act2 = nn.ReLU()
        self.fc3 = nn.Linear(self.hidden_dim, output_d)


    def forward(self, x):
        x = self.fc1(x)
        x = self.act1(x)
        x = self.fc2(x)
        x = self.act2(x)
        x = self.fc3(x)
        return x


class MonotonicNN(nn.Module):
    def __init__(self, in_d, hidden_layers, nb_steps=50, dev="cpu"):
        super(MonotonicNN, self).__init__()
        self.integrand = IntegrandNN(in_d, hidden_layers)
        # self.h_mlp = MLP(in_d - 1, 2)
        self.net = []
        hs = [in_d - 1] + hidden_layers + [2]
        # hs = [in_d - 1] + hidden_layers + [1]
        for h0, h1 in zip(hs, hs[1:]):
            self.net.extend(
                [
                    nn.Linear(h0, h1),
                    nn.ReLU(),
                ]
            )
        self.net.pop()  # pop the last ReLU for the output layer
        # It will output the scaling and offset factors.
        self.net = nn.Sequential(*self.net)
        self.device = dev
        self.nb_steps = nb_steps

    """
    The forward procedure takes as input x which is the variable for which the integration must be made, h is just other conditionning variables.
    """

    def forward(self, x, h):
        self.device = x.device
        x0 = torch.zeros(x.shape).to(self.device)
        out = self.net(h)
        offset = out[:, [0]]
        scaling = torch.exp(out[:, [1]])

        # h = self.h_mlp(h)
        # h_mean = h.mean()
        # x_mean = x.mean()
        # h = h - h_mean + x_mean

        # scaling = out
        return (
            scaling *
            ParallelNeuralIntegral.apply(
                x0,
                x,
                self.integrand,
                _flatten(self.integrand.parameters()),
                h,
                self.nb_steps,
            )
            + offset
        )
        # return ParallelNeuralIntegral.apply(x0, x, self.integrand, _flatten(self.integrand.parameters()), h, self.nb_steps)
