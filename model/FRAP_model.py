import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple
from config import Config
from torch.nn import functional as F

class FRAPModel(nn.Module):
    def __init__(self, k=8, device=None, softmax=False, phase_mask=True, proto_encode=False):
        'k: number of convertional layers'
        super(FRAPModel, self).__init__()
        self.softmax = softmax
        self.phase_mask = phase_mask
        self.proto_encode = proto_encode
        action_shape = [Config.DIM_OF_ACTION_PHASE, Config.DIM_OF_ACTION_DURATION]
        self.device = device
        
        # phase_demand
        # 相位建模，对每个方向都用一套参数提取信息
        # 8个方向，每个方向用一个MLP提取信息
        self.direction_dim = Config.GRID_NUM * 2 if not proto_encode else 32
        self.direction_transforms = nn.ModuleList([
            nn.Linear(i * self.direction_dim, 32).to(self.device) for i in Config.DIRECTION_INPUT_DIM
        ])
        self.direction_model = MLP([32, 16], "direction_model").to(self.device)
        # 相位信息提取
        self.phase_demand = MLP([16, 8], "phase_demand").to(self.device)
        # phase_pair_representation
        # 相位对建模，对每个相位对都用一套参数提取信息
        self.conv_k = nn.Conv2d(4, k, kernel_size=1, stride=1, padding=0).to(self.device)
        self.phase_representation = MLP([8 * 2, 4], "phase_representation").to(self.device)
        self.relu = nn.ReLU().to(self.device)
        self.conv_1 = nn.Conv2d(k, 1, kernel_size=1, stride=1, padding=0).to(self.device)

        # duration head
        self.duration_head = MLP([8, action_shape[1]], "duration_head").to(self.device) if phase_mask else MLP([8 * 4, action_shape[1]], "duration_head").to(self.device)


    def forward(self, x):
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(
                np.array(x, dtype=np.float32),
                device=self.device,
                dtype=torch.float32,
            ).to(device=self.device)
        else:
            x = x.to(torch.float32).to(device=self.device)
        # phase_demand
        # 相位建模，对每个方向都用一套参数提取信息
        # 分割特征，依次为：向南直行，向北直行，向东直行，向西直行，向南左转，向北左转，向东左转，向西左转
        # 分别提取特征
        if self.proto_encode:
            x = x.reshape(-1, Config.GRID_WIDTH * 32)
        else:
            x = x.reshape(-1, Config.DIM_OF_OBSERVATION)
        if Config.DIM_OF_OBSERVATION > 780:
            x = x[:, :Config.DIM_OF_OBSERVATION - 4]
  
        features = torch.split(x, [i * self.direction_dim for i in Config.DIRECTION_INPUT_DIM], dim=1)
        direction_demand = []
        for i, feature in enumerate(features):
            feature = self.direction_transforms[i](feature)
            feature = self.direction_model(feature)
            direction_demand.append(self.phase_demand(feature))

        demand_0 = torch.add(*direction_demand[:2])
        demand_2 = torch.add(*direction_demand[2:4])
        demand_1 = torch.add(*direction_demand[4:6])
        demand_3 = torch.add(*direction_demand[6:])

        demand_01 = torch.cat((demand_0, demand_1), dim=1).unsqueeze(-1)
        demand_23 = torch.cat((demand_2, demand_3), dim=1).unsqueeze(-1)
        demand_02 = torch.cat((demand_0, demand_2), dim=1).unsqueeze(-1)
        demand_13 = torch.cat((demand_1, demand_3), dim=1).unsqueeze(-1)
        demand_03 = torch.cat((demand_0, demand_3), dim=1).unsqueeze(-1)
        demand_12 = torch.cat((demand_1, demand_2), dim=1).unsqueeze(-1)

        demand_embedding0 = torch.cat([demand_01, demand_02, demand_03], dim=-1).unsqueeze(-1)
        demand_embedding1 = torch.cat([demand_01, demand_12, demand_13], dim=-1).unsqueeze(-1)
        demand_embedding2 = torch.cat([demand_02, demand_12, demand_23], dim=-1).unsqueeze(-1)
        demand_embedding3 = torch.cat([demand_03, demand_13, demand_23], dim=-1).unsqueeze(-1)

        demand_embedding = torch.cat([demand_embedding0, demand_embedding1, demand_embedding2, demand_embedding3], dim=-1)

        demand_embedding = demand_embedding.reshape(-1, 3, 4, 16)
        pair_result = self.phase_representation(demand_embedding).reshape(-1, 4, 3, 4)
        pair_result = self.relu(self.conv_k(pair_result))
        pair_result = self.conv_1(pair_result).reshape(-1, 3, 4)

        phase_score = torch.sum(pair_result, dim=1)

        # duration head
        demands = [demand_0, demand_1, demand_2, demand_3]
        if self.phase_mask:
            phase = phase_score.max(dim=1)[1]
            best_demand = torch.stack([demands[i][batch] for batch, i in enumerate(phase)], dim=0)
            duration_score = self.duration_head(best_demand).reshape(-1, Config.DIM_OF_ACTION_DURATION)
        else:
            all_demand = torch.cat(demands, dim=1)
            duration_score = self.duration_head(all_demand).reshape(-1, Config.DIM_OF_ACTION_DURATION)

        if self.softmax:
            phase_score = F.softmax(phase_score, dim=-1)
            duration_score = F.softmax(duration_score, dim=-1)
            return [phase_score, duration_score]

        return [phase_score, duration_score], None


############################
    

def make_fc_layer(in_features: int, out_features: int, use_bias=True):
    """Wrapper function to create and initialize a linear layer

    Args:
        in_features (int): ``in_features``
        out_features (int): ``out_features``

    Returns:
        nn.Linear: the initialized linear layer
    """
    """ 创建并初始化线性层的包装函数

    参数:
        in_features (int): 输入特征数
        out_features (int): 输出特征数

    返回:
        nn.Linear: 初始化的线性层
    """
    fc_layer = nn.Linear(in_features, out_features, bias=use_bias)

    # initialize weight and bias
    # nn.init.xavier_uniform_(fc_layer.weight)
    nn.init.orthogonal(fc_layer.weight)
    if use_bias:
        nn.init.zeros_(fc_layer.bias)

    return fc_layer


############################
## Building-block classes ##
############################


class MLP(nn.Module):
    """A simple multi-layer perceptron"""

    def __init__(
        self,
        fc_feat_dim_list: List[int],
        name: str,
        non_linearity: nn.Module = nn.ReLU,
        non_linearity_last: bool = False,
    ):
        """Create a MLP object

        Args:
            fc_feat_dim_list (List[int]): ``in_features`` of the first linear layer followed by
                ``out_features`` of each linear layer
            name (str): human-friendly name, serving as prefix of each comprising layers
            non_linearity (nn.Module, optional): the activation function to use. Defaults to nn.ReLU.
            non_linearity_last (bool, optional): whether to append a activation function in the end.
                Defaults to False.
        """
        """ 创建一个MLP对象

        参数:
            fc_feat_dim_list (List[int]): 第一个线性层的输入特征数，后续每个线性层的输出特征数
            name (str): 人类友好的名称，作为每个组成层的前缀
            non_linearity (nn.Module, optional): 要使用的激活函数。默认为 nn.ReLU。
            non_linearity_last (bool, optional): 是否在最后附加一个激活函数。默认为 False。
        """
        super(MLP, self).__init__()
        self.fc_layers = nn.Sequential()
        for i in range(len(fc_feat_dim_list) - 1):
            fc_layer = make_fc_layer(fc_feat_dim_list[i], fc_feat_dim_list[i + 1])
            self.fc_layers.add_module("{0}_fc{1}".format(name, i + 1), fc_layer)
            # no relu for the last fc layer of the mlp unless required
            if i + 1 < len(fc_feat_dim_list) - 1 or non_linearity_last:
                self.fc_layers.add_module("{0}_non_linear{1}".format(name, i + 1), non_linearity())

    def forward(self, data):
        return self.fc_layers(data)


# # Create an instance of the FRAP model
# model = FRAPModel()

# # Print the model structure
# print(model)
