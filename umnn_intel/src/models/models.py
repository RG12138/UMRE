from .umnn_intel import UMER
from .SingleSort import SingleSort
from .mlp import MLP
from .lr import LR
from .aWELv import aWELv
task_num = 6

def get_model(name, args):
    name = name.lower()
    if name == "umer":
        return UMER(args)
    elif name == "singlesort":
        return SingleSort(args, task = 'click')
    elif name == "lr":
        return LR(args, input_dim = task_num)
    elif name == "mlp":
        return MLP(args)
    elif name == "awelv":
        return aWELv(args)
    else:
        raise ValueError(f"Unknown model name: {name}")
    # return NULL
    # name = name.lower()
    # if name == 'mlp':
    #     return MLPModel(**kwargs)
    # elif name == 'cnn':
    #     return CNNModel(**kwargs)
    # else:
    #     raise ValueError(f"Unknown model name: {name}")
