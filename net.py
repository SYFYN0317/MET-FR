import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from einops import rearrange
import math
from timm.models.layers import trunc_normal_ # 来自timm库的截断正态分布初始化函数
import numpy as np
class MambaBlock(nn.Module):
    """优化后的Mamba块实现，修复状态空间计算维度问题"""

    def __init__(self, dim, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.dim = dim
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.inner_dim = inner_dim = int(dim * expand)  # 存储为实例变量

        # 卷积层
        self.conv = nn.Conv1d(
            in_channels=inner_dim,
            out_channels=inner_dim,
            kernel_size=d_conv,
            groups=inner_dim,
            padding=d_conv - 1
        )

        # 状态空间参数 - 修正A的维度
        self.A = nn.Parameter(torch.randn(inner_dim, d_state))  # (inner_dim, d_state)
        self.D = nn.Parameter(torch.ones(inner_dim))
        self.B_proj = nn.Linear(inner_dim, inner_dim * d_state, bias=False)  # 输出足够元素
        self.C_proj = nn.Linear(inner_dim, inner_dim * d_state, bias=False)  # 输出足够元素

        # 投影层
        self.proj_in = nn.Linear(dim, inner_dim * 2, bias=False)
        self.proj_out = nn.Linear(inner_dim, dim, bias=False)

        # 层归一化
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        x = self.norm(x)

        # 投影到更高维度
        x_proj = self.proj_in(x)  # (B, L, inner_dim*2)
        x, gate = x_proj.chunk(2, dim=-1)  # 各 (B, L, inner_dim)

        # 卷积操作
        x = rearrange(x, 'b l d -> b d l')
        x = self.conv(x)[:, :, :-self.d_conv + 1]  # 因果卷积
        x = rearrange(x, 'b d l -> b l d')

        # 状态空间模型 - 修正维度处理
        A = -torch.exp(self.A)  # (inner_dim, d_state)
        B = self.B_proj(x)  # (B, L, inner_dim * d_state)
        C = self.C_proj(x)  # (B, L, inner_dim * d_state)

        # 重塑B和C为(B, L, inner_dim, d_state)
        B = B.view(B.size(0), B.size(1), self.inner_dim, self.d_state)
        C = C.view(C.size(0), C.size(1), self.inner_dim, self.d_state)

        # 离散化状态空间模型
        states = []
        # 初始化状态: (B, inner_dim, d_state)
        h = torch.zeros(x.size(0), self.inner_dim, self.d_state, device=x.device)

        for i in range(x.size(1)):
            # 当前时间步的输入: (B, inner_dim)
            x_i = x[:, i]
            # 更新状态: 广播机制自动处理维度
            h = h * torch.exp(A).unsqueeze(0) + x_i.unsqueeze(-1) * B[:, i]
            # 计算输出: (B, inner_dim)
            y_i = (h * C[:, i]).sum(dim=-1)  # 在d_state维度求和
            states.append(y_i)

        x = torch.stack(states, dim=1)  # (B, L, inner_dim)

        # 门控机制
        x = F.silu(x) * gate

        # 投影回原始维度
        x = self.proj_out(x)

        return x + residual


class MambaEncoder(nn.Module):
    """Mamba编码器，沿着特征维度处理"""

    def __init__(self, dim, depth, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.blocks = nn.ModuleList([
            MambaBlock(dim, d_state, d_conv, expand)
            for _ in range(depth)
        ])

    def forward(self, x: Tensor) -> Tensor:
        for block in self.blocks:
            x = block(x)
        return x





class ViT(nn.Module):
    """添加的ViT模块，处理7x7x1输入"""

    def __init__(self, img_size=7, in_channels=1, embed_dim=64, num_heads=8, depth=3):
        super().__init__()
        self.embed_dim = embed_dim
        self.img_size = img_size
        self.num_patches = img_size * img_size

        # 将图像切分为1x1的patch（每个像素是一个patch）
        self.patch_embed = nn.Linear(in_channels, embed_dim)

        # 位置编码
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
        # self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pixel_pos_embedding_relative = nn.Parameter(torch.randn(img_size * img_size, embed_dim))
        # Transformer编码器层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)

        # 初始化
        self._init_weights()

    def get_position_embedding(self, x, center_index, cls_token=True):
        center_h, center_w = center_index
        b, n, c = x.shape
        x = x.reshape(b, 7,7, c).permute(0, 3, 1, 2)
        b, s, h, w = x.shape
        pos_index = []
        for i in range(h):
            temp_index = []
            for j in range(w):
                temp_index.append(max(abs(i - center_h), abs(j - center_w)))
            pos_index.append(temp_index[:])
        pos_index = np.asarray(pos_index)
        pos_index = pos_index.reshape(-1) + 1
        if cls_token:
            pos_index = np.asarray([-1] + list(pos_index))
        pos_emb = self.pixel_pos_embedding_relative[pos_index, :]
        return pos_emb
    def _init_weights(self):
        # nn.init.normal_(self.cls_token, std=1e-6)
        nn.init.normal_(self.pos_embed, std=0.02)

    def forward(self, x: Tensor) -> Tensor:
        B, H, W, C = x.shape
        assert H == W == self.img_size, f"输入尺寸应为{self.img_size}x{self.img_size}，实际是{H}x{W}"

        # 嵌入图像块 (B, H*W, embed_dim)
        x = x.reshape(B, H * W, C)
        x = self.patch_embed(x)  # (B, num_patches, embed_dim)
        pos_emb = torch.unsqueeze(self.get_position_embedding(x, (3, 3), cls_token=True), dim=0)
        # 添加class token
        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, embed_dim)
        x = torch.cat((cls_tokens, x), dim=1)  # (B, num_patches+1, embed_dim)

        # 添加位置编码
        x = x + pos_emb

        # Transformer处理
        x = self.transformer(x)  # (B, num_patches+1, embed_dim)

        # 只返回class token的输出
        cls_token_out = x[:, 0]  # (B, embed_dim)
        cls_token_out_2 = x[:, 25]  # (B, embed_dim)
        cls_token_out = torch.cat([cls_token_out, cls_token_out_2], dim=1)
        # cls_token_out = x # (B, embed_dim)
        return cls_token_out

class ChannelWeights(nn.Module):
    def __init__(self, dim, reduction=1):
        """
        :param dim: 输入特征的通道数维度（通常为C）
        :param reduction: 通道压缩比例（用于减少MLP层的参数量）
        """
        super(ChannelWeights, self).__init__()  # 调用父类初始化方法
        self.dim = dim  # 保存通道维度参数
        # 自适应平均池化：将空间维度压缩为1x1（保留通道维度信息）
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # 自适应最大池化：同样压缩空间维度，捕捉通道维度的最大值信息
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        # MLP多层感知机：用于将统计特征映射为通道权重
        self.mlp = nn.Sequential(
            # 输入维度：6*dim（因为要拼接avg/std/max三种统计量，各2*dim）
            # 中间层维度：6*dim // reduction（通过reduction压缩参数量）
            nn.Linear(self.dim * 6, self.dim * 6 // reduction),
            nn.ReLU(inplace=True),  # 激活函数增加非线性
            # 输出维度：2*dim（对应两个输入特征的通道权重）
            nn.Linear(self.dim * 6 // reduction, self.dim * 2),
            nn.Sigmoid()  # Sigmoid将输出归一化到[0,1]区间作为权重
        )

    def forward(self, x1, x2):
        """
        :param x1: 输入特征1，形状(B, C, H, W)
        :param x2: 输入特征2，形状(B, C, H, W)
        :return: 通道权重，形状(2, B, C, 1, 1)
        """
        B, _, H, W = x1.shape  # 获取批次大小B和空间尺寸H/W
        x = torch.cat((x1, x2), dim=1)  # 拼接两个特征（通道维度拼接，形状变为(B, 2C, H, W)）

        # 计算三种统计量（捕捉通道维度的全局信息）
        avg = self.avg_pool(x).view(B, self.dim * 2)  # 平均池化后展平：(B, 2C)
        std = torch.std(x, dim=(2, 3), keepdim=True).view(B, self.dim * 2)  # 空间维度标准差：(B, 2C)
        max = self.max_pool(x).view(B, self.dim * 2)  # 最大池化后展平：(B, 2C)

        y = torch.cat((avg, std, max), dim=1)  # 拼接三种统计量：(B, 6C)

        y = self.mlp(y).view(B, self.dim * 2, 1)  # MLP处理后恢复维度：(B, 2C, 1)

        # 调整维度顺序以匹配后续融合操作：
        # 原始形状(B, 2C, 1) -> 重塑为(2, B, C, 1, 1)（对应两个特征的通道权重）
        channel_weights = y.reshape(B, 2, self.dim, 1, 1).permute(1, 0, 2, 3, 4)
        return channel_weights


# 空间权重计算模块（用于生成空间维度的注意力权重）
class SpatialWeights(nn.Module):
    def __init__(self, dim, reduction=1):
        """
        :param dim: 输入特征的通道数维度（通常为C）
        :param reduction: 通道压缩比例
        """
        super(SpatialWeights, self).__init__()
        self.dim = dim  # 保存通道维度参数
        # MLP使用卷积实现（保持空间维度信息）
        self.mlp = nn.Sequential(
            # 输入通道：2C（拼接后的特征）-> 输出通道：C//reduction（压缩通道）
            nn.Conv2d(self.dim * 2, self.dim // reduction, kernel_size=1),
            nn.ReLU(inplace=True),  # 激活函数
            # 输出通道：2（对应两个特征的空间权重）
            nn.Conv2d(self.dim // reduction, 2, kernel_size=1),
            nn.Sigmoid()  # 归一化到[0,1]作为空间权重
        )

    def forward(self, x1, x2):
        """
        :param x1: 输入特征1，形状(B, C, H, W)
        :param x2: 输入特征2，形状(B, C, H, W)
        :return: 空间权重，形状(2, B, 1, H, W)
        """
        B, _, H, W = x1.shape  # 获取批次大小和空间尺寸
        x = torch.cat((x1, x2), dim=1)  # 通道维度拼接特征：(B, 2C, H, W)

        # 通过MLP生成空间权重（保持空间维度HxW）
        spatial_weights = self.mlp(x)  # 形状：(B, 2, H, W)

        # 调整维度顺序以匹配后续融合操作：
        # 原始形状(B, 2, H, W) -> 重塑为(2, B, 1, H, W)（对应两个特征的空间权重）
        spatial_weights = spatial_weights.reshape(B, 2, 1, H, W).permute(1, 0, 2, 3, 4)
        return spatial_weights


# 特征融合模块（主模块，整合空间和通道注意力）
class FCM(nn.Module):
    def __init__(self, dim, reduction=1, eps=1e-8):
        """
        :param dim: 输入特征的通道数维度（通常为C）
        :param reduction: 通道压缩比例（传递给子模块）
        :param eps: 防止除零的极小值
        """
        super(FCM, self).__init__()
        # 可训练的融合权重参数（初始化为[1,1]，训练中自动学习两个特征的重要性）
        self.weights = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)
        self.eps = eps  # 保存极小值参数

        # 初始化空间权重和通道权重子模块
        self.spatial_weights = SpatialWeights(dim=dim, reduction=reduction)
        self.channel_weights = ChannelWeights(dim=dim, reduction=reduction)

        # 应用权重初始化函数（对所有子模块的参数进行初始化）
        self.apply(self._init_weights)

    @classmethod
    def _init_weights(cls, m):
        """ 自定义参数初始化策略（针对不同层类型） """
        if isinstance(m, nn.Linear):
            # 线性层权重：截断正态分布（timm库的实现）
            trunc_normal_(m.weight, std=.02)
            # 线性层偏置：若存在则初始化为0
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            # 层归一化：权重初始化为1，偏置初始化为0
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            # 卷积层权重：根据输出通道数计算正态分布标准差（He初始化）
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups  # 分组卷积时调整
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            # 卷积层偏置：若存在则初始化为0
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x1, x2):
        # 对可训练权重应用ReLU确保非负性，并归一化（保证权重和为1）
        weights = nn.ReLU()(self.weights)  # 形状(2,)
        fuse_weights = weights / (torch.sum(weights, dim=0) + self.eps)  # 归一化：(2,)
        # 计算空间注意力权重（形状(2, B, 1, H, W)）
        spatial_weights = self.spatial_weights(x1, x2)

        # 第一步融合：基于空间权重的特征交互
        # x1_1 = x1 + (fuse_weights[0] * 空间权重[1] * x2)：用x2的空间权重增强x1
        x1_1 = x1 + fuse_weights[0] * spatial_weights[1] * x2
        # x2_1 = x2 + (fuse_weights[0] * 空间权重[0] * x1)：用x1的空间权重增强x2
        x2_1 = x2 + fuse_weights[0] * spatial_weights[0] * x1

        # 计算通道注意力权重（形状(2, B, C, 1, 1)）
        channel_weights = self.channel_weights(x1_1, x2_1)

        # 第二步融合：基于通道权重的特征交互
        main_out = x1_1 + fuse_weights[1] * channel_weights[1] * x2_1
        aux_out = x2_1 + fuse_weights[1] * channel_weights[0] * x1_1

        return main_out, aux_out

class Modulation_Fusion_Module(nn.Module):
    def __init__(self, dim, height=2, reduction=8):
        super(Modulation_Fusion_Module, self).__init__()

        # 保存 height 参数，height 表示特征图的分组数
        self.height = height
        # 计算中间层的维度 d，取 dim 除以 reduction 的结果和 4 中的最大值
        d = max(int(dim / reduction), 4)

        # 定义自适应平均池化层，将输入特征图池化到 1x1 大小
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # 定义一个顺序容器，包含一系列的卷积层和激活函数
        self.mlp = nn.Sequential(
            # 第一个卷积层，输入通道数为 dim，输出通道数为 d，卷积核大小为 1
            nn.Conv2d(dim, d, 1, bias=False),
            # ReLU 激活函数，增加模型的非线性
            nn.ReLU(),
            # 第二个卷积层，输入通道数为 d，输出通道数为 dim * height，卷积核大小为 1
            nn.Conv2d(d, dim * height, 1, bias=False)
        )

        # 定义 Softmax 激活函数，用于在维度 1 上进行归一化
        self.softmax = nn.Softmax(dim=1)

    # 前向传播方法，定义了模块的前向计算逻辑
    def forward(self, in_feats1, in_feats2):
        # 将输入的两个特征图存储在一个列表中
        in_feats = [in_feats1, in_feats2]
        # 获取输入特征图的批次大小 B、通道数 C、高度 H 和宽度 W
        B, C, H, W = in_feats[0].shape

        # 沿着通道维度将两个输入特征图拼接在一起
        in_feats = torch.cat(in_feats, dim=1)
        # 调整输入特征图的形状，将其按照 height 进行分组
        in_feats = in_feats.view(B, self.height, C, H, W)

        # 沿着 height 维度对输入特征图进行求和
        feats_sum = torch.sum(in_feats, dim=1)
        # 对求和后的特征图进行自适应平均池化，然后通过 MLP 网络
        attn = self.mlp(self.avg_pool(feats_sum))
        # 调整注意力图的形状，并通过 Softmax 函数进行归一化
        attn = self.softmax(attn.view(B, self.height, C, 1, 1))

        # 将输入特征图与注意力图逐元素相乘，然后沿着 height 维度求和
        out = torch.sum(in_feats * attn, dim=1)
        # 返回最终的输出特征图
        return out

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Conv2d(in_features, hidden_features, 1)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(hidden_features, out_features, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class LMM(nn.Module):
    def __init__(self, channels):

        super(LMM, self).__init__()
        self.channels = channels
        dim = self.channels  # 特征维度，与通道数相同

        # 水平方向的卷积操作 - 使用3x7的长卷积核，保持空间尺寸不变
        # groups=dim表示使用深度可分离卷积，每个通道单独处理
        self.fc_h = nn.Conv2d(dim, dim, (3, 7), stride=1, padding=(1, 7 // 2), groups=dim, bias=False)
        # 垂直方向的卷积操作 - 使用7x3的长卷积核，保持空间尺寸不变
        self.fc_w = nn.Conv2d(dim, dim, (7, 3), stride=1, padding=(7 // 2, 1), groups=dim, bias=False)

        # 注意力权重生成网络，将特征映射到三个注意力系数
        self.reweight = Mlp(dim, dim // 2, dim * 3)

    def swish(self, x):
        """
        Swish激活函数实现
        """
        return x * torch.sigmoid(x)

    def forward(self, x):
        N, C, H, W = x.shape
        # 水平方向特征提取-使用水平长卷积核
        x_w = self.fc_h(x)
        # 垂直方向特征提取-使用垂直长卷积核
        x_h = self.fc_w(x)
        # 将水平特征、垂直特征和原始特征相加
        x_add = x_h + x_w + x

        # 全局平均池化，将空间维度压缩为1x1，保留通道信息
        att = F.adaptive_avg_pool2d(x_add, output_size=1)
        # 通过多层感知机生成注意力权重，将特征映射到3个通道组
        att = self.reweight(att).reshape(N, C, 3).permute(2, 0, 1)
        # 应用Swish激活函数处理注意力权重
        att = self.swish(att).unsqueeze(-1).unsqueeze(-1)

        # 根据注意力权重对三个特征进行加权融合
        x_att = x_h * att[0] + x_w * att[1] + x * att[2]
        return x_att

class ChannelPool(nn.Module):
    def forward(self, x):
        # 在通道维度上进行最大池化和平均池化，然后在通道维度上拼接
        return torch.cat((torch.max(x, 1)[0].unsqueeze(1), torch.mean(x, 1).unsqueeze(1)), dim=1)

# 基础卷积模块：包含卷积层、批归一化层和激活函数
class Basic(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, relu=True, bn=True, bias=False):
        super(Basic, self).__init__()
        self.out_channels = out_planes
        # 定义卷积层
        self.conv = nn.Conv2d(in_channels=in_planes, out_channels=out_planes, kernel_size=kernel_size, stride=stride,
                              padding=padding, bias=bias)
        # 定义批归一化层（可选）
        self.bn = nn.BatchNorm2d(out_planes, eps=1e-5, momentum=0.01, affine=True) if bn else None
        # 定义LeakyReLU激活函数（可选）
        self.relu = nn.LeakyReLU() if relu else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x

# 通道注意力层：通过学习通道间的依赖关系来增强特征表示
class CALayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(CALayer, self).__init__()

        # 定义宽度方向的自适应平均池化和最大池化
        self.avgPoolW = nn.AdaptiveAvgPool2d((1, None))
        self.maxPoolW = nn.AdaptiveMaxPool2d((1, None))

        # 定义1x1卷积层、批归一化层和激活函数
        self.conv_1x1 = nn.Conv2d(in_channels=2 * channel, out_channels=2 * channel, kernel_size=1, padding=0, stride=1,
                                  bias=False)
        self.bn = nn.BatchNorm2d(2 * channel, eps=1e-5, momentum=0.01, affine=True)
        self.Relu = nn.LeakyReLU()

        # 定义高度方向的激发操作：通过降维和升维来学习通道间的关系
        self.F_h = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=True),
            nn.BatchNorm2d(channel // reduction, eps=1e-5, momentum=0.01, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=True),
        )
        # 定义宽度方向的激发操作
        self.F_w = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=True),
            nn.BatchNorm2d(channel // reduction, eps=1e-5, momentum=0.01, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=True),
        )
        # 定义Sigmoid激活函数，将输出值映射到[0,1]区间
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        N, C, H, W = x.size()  # 获取输入张量的尺寸
        res = x  # 保存输入作为残差连接
        # 对输入进行平均池化和最大池化，并在通道维度上拼接
        x_cat = torch.cat([self.avgPoolW(x), self.maxPoolW(x)], 1)
        # 通过卷积、批归一化和激活函数处理拼接后的特征
        x = self.Relu(self.bn(self.conv_1x1(x_cat)))
        # 将特征拆分为两部分，分别用于高度和宽度方向的注意力计算
        x_1, x_2 = x.split(C, 1)

        x_1 = self.F_h(x_1)  # 高度方向的通道注意力
        x_2 = self.F_w(x_2)  # 宽度方向的通道注意力
        s_h = self.sigmoid(x_1)  # 将高度方向的注意力值归一化
        s_w = self.sigmoid(x_2)  # 将宽度方向的注意力值归一化

        # 将原始输入与注意力权重相乘，增强重要特征
        out = res * s_h.expand_as(res) * s_w.expand_as(res)

        return out

# 空间注意力层：通过学习空间位置的依赖关系来增强特征表示
class spatial_attn_layer(nn.Module):
    def __init__(self, kernel_size=3):
        super(spatial_attn_layer, self).__init__()
        self.compress = ChannelPool()  # 使用通道池化压缩通道维度
        # 定义空间注意力模块，将通道池化的结果映射到一个空间注意力图
        self.spatial = Basic(2, 1, kernel_size, stride=1, padding=(kernel_size - 1) // 2, bn=False, relu=False)

    def forward(self, x):
        x_compress = self.compress(x)  # 压缩通道维度
        x_out = self.spatial(x_compress)  # 生成空间注意力图
        scale = torch.sigmoid(x_out)  # 将注意力图的值归一化到[0,1]
        return x * scale  # 将原始输入与注意力权重相乘


# 残差列空间自校正模块：结合空间注意力和通道注意力来增强特征表示
class RCSSC(nn.Module):
    def __init__(self, n_feat, reduction=16):
        super(RCSSC, self).__init__()
        pooling_r = 4  # 池化比例
        # 定义头部卷积层，提取初始特征
        self.head = nn.Sequential(
            nn.Conv2d(in_channels=n_feat, out_channels=n_feat, kernel_size=3, padding=1, stride=1, bias=True),
            nn.LeakyReLU(),
        )

        # 定义空间校正分支：通过池化和卷积来捕获全局信息
        self.SC = nn.Sequential(
            nn.AvgPool2d(kernel_size=pooling_r, stride=pooling_r),
            nn.Conv2d(in_channels=n_feat, out_channels=n_feat, kernel_size=3, padding=1, stride=1, bias=True),
            nn.BatchNorm2d(n_feat)
        )
        self.SA = spatial_attn_layer()
        self.CA = CALayer(n_feat, reduction)

        # 定义特征融合卷积层：将空间注意力和通道注意力的结果融合
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(n_feat * 2, n_feat, kernel_size=1),
            nn.Conv2d(in_channels=n_feat, out_channels=n_feat, kernel_size=3, padding=1, stride=1, bias=True)
        )
        self.ReLU = nn.LeakyReLU()

        # 定义尾部卷积层：进一步处理特征并生成最终输出
        self.tail = nn.Conv2d(in_channels=n_feat, out_channels=n_feat, kernel_size=3, padding=1)

    def forward(self, x):
        # 图(a)中的第二个3X3
        res = x  # 【最下方的跳跃连接】
        x = self.head(x)  # 图(a)中的第一个3X3

        # CSSC 开始===========
        sa_branch = self.SA(x)  # 空间注意力分支（SAB） 图(b)
        # ca_branch = self.CA(x)  # 列注意力分支（CAB） 图(c)
        # x1 = torch.cat([sa_branch, ca_branch], dim=1)  # 拼接两个注意力分支的结果
        # x1 = self.conv1x1(x1)  # 通过卷积融合两个注意力分支的特征

        # 空间校正：将原始特征与经过池化和卷积处理后的特征相加并通过sigmoid归一化
        A = self.SC(x) # 自校准分支（SCB） 图(d)
        x2 = torch.sigmoid(torch.add(x, F.interpolate(A, x.size()[2:])))
        # CSSC 结束===========

        out = torch.mul(sa_branch, x2)  # 将注意力融合后的特征与空间校正的结果相乘
        out = self.tail(out)  # 通过尾部卷积层处理结果 图(a)中的第二个3X3
        out = out + res  # 添加残差连接
        out = self.ReLU(out)  # 通过激活函数
        return out

class TNT_Mamba_Modified(nn.Module):
    """修复并优化后的TNT-Mamba架构，增加了ViT分支"""

    def __init__(self,
                 input_shape=(7, 7, 63),  # 输入特征形状 (H, W, C)
                 outer_embed_dim=32,
                 inner_embed_dim=32,
                 inner_depth=1,
                 outer_depth=1,
                 num_heads=4,
                 mlp_ratio=4.,
                 num_classes=6):
        super().__init__()

        H, W, C = input_shape
        self.num_visual_tokens = H * W  # 7 * 7=49个视觉令牌
        self.feature_dim = C  # 特征维度 (144)

        # 位置编码
        self.visual_pos_embed = nn.Parameter(torch.zeros(1, self.num_visual_tokens + 1, outer_embed_dim))
        # self.visual_pos_embed = nn.Parameter(torch.zeros(1, self.num_visual_tokens, outer_embed_dim))
        self.feature_pos_embed = nn.Parameter(torch.zeros(1, self.feature_dim, inner_embed_dim))

        # 特征嵌入层
        self.feature_embed = nn.Linear(1, inner_embed_dim)  # 将每个特征值嵌入为向量

        # 内部Mamba结构 (沿着特征维度处理)
        self.inner_mamba = MambaEncoder(
            dim=inner_embed_dim,
            depth=inner_depth,
            d_state=16,  # 状态维度
            d_conv=4,  # 卷积核大小
            expand=2  # 扩展因子
        )

        # 外部Transformer (处理视觉令牌)
        self.outer_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=outer_embed_dim,
                nhead=num_heads,
                dim_feedforward=int(mlp_ratio * outer_embed_dim),
                batch_first=True,
                activation='gelu'
            ),
            num_layers=outer_depth
        )
        self.channel_gate = nn.Sequential(
            nn.Linear(inner_embed_dim, inner_embed_dim // 4),
            nn.ReLU(),
            nn.Linear(inner_embed_dim // 4, 1),
            nn.Sigmoid()
        )
        # 投影层
        self.proj = nn.Sequential(
            nn.Linear(self.feature_dim * inner_embed_dim, 1024),
            nn.GELU(),
            nn.Linear(1024, outer_embed_dim)
        )

        # 添加ViT分支
        self.vit = ViT(
            img_size=7,
            in_channels=1,
            embed_dim=outer_embed_dim,  # 与outer_embed_dim相同的维度
            num_heads=num_heads,
            depth=outer_depth
        )
        self.fcm = FCM(dim=2)
        # 分类头之前的特征融合
        self.lmm = LMM(channels=1)
        self.rcssc = RCSSC(n_feat=1)
        self.mfm = Modulation_Fusion_Module(64)

        self.fusion = nn.Sequential(
            nn.Linear(256, outer_embed_dim),
            nn.GELU(),
            nn.Dropout(0.1)
        )

        # 分类头
        self.norm = nn.LayerNorm(outer_embed_dim)
        self.head = nn.Linear(outer_embed_dim, num_classes)

        # 添加class token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, outer_embed_dim))

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.visual_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.feature_pos_embed, std=0.02)
        self.apply(self._init_weights_module)

    def _init_weights_module(self, module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)

    def forward(self, x: Tensor) -> Tensor:
        """
        输入: (B, H, W, C) = (B, 7, 7, 144)
        输出: (B, num_classes)

        现在输入包含两个部分:
          x[:, :, :, :144] 用于TNT-Mamba分支
          x[:, :, :, 144:] 用于ViT分支 (取最后一个通道作为7x7x1输入)
        """
        # 分离输入: TNT-Mamba部分和ViT部分
        x = x.permute(0, 2, 3, 1)
        tnt_input = x[:, :, :, :self.feature_dim]  # (B, 7, 7, 144)
        vit_input = x[:, :, :, self.feature_dim:]  # (B, 7, 7) 只取最后一个通道
        # vit_input = vit_input.unsqueeze(-1)  # (B, 7, 7, 1)

        vit_input = vit_input.permute(0, 3, 1, 2)
        vit_input = self.rcssc(vit_input)
        vit_input = self.lmm(vit_input)
        vit_input = vit_input.permute(0, 2, 3, 1)
        # ---------------------------
        # TNT-Mamba分支处理
        # ---------------------------
        B, H, W, C = tnt_input.shape

        # 1. 将输入视为视觉令牌 (B, H*W, C) = (B, 49, 144)
        visual_tokens = tnt_input.reshape(B, H * W, C)

        # 2. 处理每个视觉令牌的特征维度
        # 将每个特征值视为一个序列元素 (B*49, C, 1)
        feature_values = visual_tokens.reshape(B * self.num_visual_tokens, C, 1)

        # 3. 嵌入特征值 (B*49, C, inner_embed_dim)
        feature_embeddings = self.feature_embed(feature_values)

        # 4. 添加位置编码并应用Mamba
        feature_embeddings = feature_embeddings + self.feature_pos_embed

        # 4. 通道门控 - 跳过不重要波段
        gate_weights = self.channel_gate(feature_embeddings).squeeze(-1)
        mask = (gate_weights > 0.1).float()
        feature_embeddings = feature_embeddings * mask.unsqueeze(-1)


        feature_embeddings = self.inner_mamba(feature_embeddings)




        # 5. 展平特征嵌入 (B*49, C * inner_embed_dim)
        flat_features = feature_embeddings.reshape(B * self.num_visual_tokens, -1)

        # 6. 投影到外部维度 (B*49, outer_embed_dim)
        projected_features = self.proj(flat_features)

        # 7. 重塑为视觉令牌形状 (B, 49, outer_embed_dim)
        visual_tokens = projected_features.reshape(B, self.num_visual_tokens, -1)

        # 8. 准备视觉令牌 (添加class token)
        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, outer_embed_dim)
        visual_tokens = torch.cat((cls_tokens, visual_tokens), dim=1)  # (B, 50, outer_embed_dim)
        visual_tokens = visual_tokens + self.visual_pos_embed

        # 9. 外部Transformer处理视觉令牌
        visual_tokens = self.outer_transformer(visual_tokens)  # (B, 50, outer_embed_dim)

        # 10. 获取TNT-Mamba分支的class token
        tnt_cls_out = self.norm(visual_tokens[:, 0])  # (B, outer_embed_dim)
        tnt_cls_out_2 = self.norm(visual_tokens[:, 25])  # (B, outer_embed_dim)
        tnt_cls_out = torch.cat([tnt_cls_out, tnt_cls_out_2], dim=1)
        # tnt_cls_out = self.norm(visual_tokens)  # (B, outer_embed_dim)
        # ---------------------------
        # ViT分支处理 (7x7x1输入)
        # ---------------------------
        vit_cls_out = self.vit(vit_input)
        tnt_cls_out = tnt_cls_out.reshape(-1, 2, 64, 1)
        vit_cls_out = vit_cls_out.reshape(-1, 2, 64, 1)
        # # (B, outer_embed_dim)
        tnt_cls_out, vit_cls_out = self.fcm(tnt_cls_out, vit_cls_out)
        #
        tnt_cls_out = tnt_cls_out.reshape(-1, 2,64)
        vit_cls_out = vit_cls_out.reshape(-1, 2,64)
        # ---------------------------
        # 特征融合
        # ---------------------------
        # 拼接两个分支的class token特征
        # tnt_cls_out = tnt_cls_out.reshape(-1, 7, 7, 64)
        # tnt_cls_out = tnt_cls_out.permute(0,3,1,2)
        # vit_cls_out = vit_cls_out.reshape(-1, 7, 7, 64)
        # vit_cls_out = vit_cls_out.permute(0, 3, 1, 2)
        # fused_features = self.mfm(tnt_cls_out, vit_cls_out)
        # fused_features = fused_features.permute(0, 3, 2, 1)
        # fused_features = fused_features.reshape(-1, 49, 64)
        fused_features = torch.cat([tnt_cls_out, vit_cls_out], dim=1)  # (B, outer_embed_dim*2)
        fused_features = fused_features.reshape(-1,4*64)
        # 通过融合模块
        fused_features = self.fusion(fused_features)  # (B, outer_embed_dim)

        # ---------------------------
        # 分类
        # ---------------------------
        out = self.head(fused_features)

        return out


# 示例用法
if __name__ == "__main__":
    # 创建修改版TNT-Mamba模型实例（带ViT分支）
    model = TNT_Mamba_Modified(
        input_shape=(7, 7, 63),  # 增加了一个通道用于ViT输入
        outer_embed_dim=63,
        inner_embed_dim=32,
        inner_depth=3,
        outer_depth=4,
        num_heads=8,
        num_classes=7
    )

    # 随机输入特征 (batch_size=2, 7x7x145)
    # 注意：原始输入144通道 + ViT需要的1通道 = 145
    x = torch.randn(2, 7, 7, 64)

    # 前向传播
    output = model(x)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")  # 应为 (2, 15)

    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params / 1e6:.2f}M")


# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch import Tensor
# from einops import rearrange
# from einops.layers.torch import Rearrange
# #
# #
# class MambaBlock(nn.Module):
#     """优化后的Mamba块实现"""
#
#     def __init__(self, dim, d_state=16, d_conv=4, expand=2):
#         super().__init__()
#         self.dim = dim
#         self.d_state = d_state
#         self.d_conv = d_conv
#         self.expand = expand
#         self.inner_dim = inner_dim = int(dim * expand)
#
#         # 卷积层
#         self.conv = nn.Conv1d(
#             in_channels=inner_dim,
#             out_channels=inner_dim,
#             kernel_size=d_conv,
#             groups=inner_dim,
#             padding=d_conv - 1
#         )
#
#         # 状态空间参数
#         self.A = nn.Parameter(torch.randn(inner_dim, d_state))
#         self.D = nn.Parameter(torch.ones(inner_dim))
#         self.B_proj = nn.Linear(inner_dim, inner_dim * d_state, bias=False)
#         self.C_proj = nn.Linear(inner_dim, inner_dim * d_state, bias=False)
#
#         # 投影层
#         self.proj_in = nn.Linear(dim, inner_dim * 2, bias=False)
#         self.proj_out = nn.Linear(inner_dim, dim, bias=False)
#
#         # 层归一化
#         self.norm = nn.LayerNorm(dim)
#
#     def forward(self, x: Tensor) -> Tensor:
#         residual = x
#         x = self.norm(x)
#
#         # 投影到更高维度
#         x_proj = self.proj_in(x)
#         x, gate = x_proj.chunk(2, dim=-1)
#
#         # 卷积操作
#         x = rearrange(x, 'b l d -> b d l')
#         x = self.conv(x)[:, :, :-self.d_conv + 1]
#         x = rearrange(x, 'b d l -> b l d')
#
#         # 状态空间模型
#         A = -torch.exp(self.A)
#         B = self.B_proj(x)
#         C = self.C_proj(x)
#
#         # 重塑B和C
#         B = B.view(B.size(0), B.size(1), self.inner_dim, self.d_state)
#         C = C.view(C.size(0), C.size(1), self.inner_dim, self.d_state)
#
#         # 离散化状态空间模型
#         states = []
#         h = torch.zeros(x.size(0), self.inner_dim, self.d_state, device=x.device)
#
#         for i in range(x.size(1)):
#             x_i = x[:, i]
#             h = h * torch.exp(A).unsqueeze(0) + x_i.unsqueeze(-1) * B[:, i]
#             y_i = (h * C[:, i]).sum(dim=-1)
#             states.append(y_i)
#
#         x = torch.stack(states, dim=1)
#
#         # 门控机制
#         x = F.silu(x) * gate
#
#         # 投影回原始维度
#         x = self.proj_out(x)
#
#         return x + residual
# #
# # class MambaBlock(nn.Module):
# #     """优化后的Mamba块实现，使用并行扫描加速状态空间计算"""
# #
# #     def __init__(self, dim, d_state=16, d_conv=4, expand=2):
# #         super().__init__()
# #         self.dim = dim
# #         self.d_state = d_state
# #         self.d_conv = d_conv
# #         self.expand = expand
# #         self.inner_dim = inner_dim = int(dim * expand)
# #
# #         # 卷积层
# #         self.conv = nn.Conv1d(
# #             inner_dim, inner_dim,
# #             kernel_size=d_conv,
# #             groups=inner_dim,
# #             padding=d_conv - 1
# #         )
# #
# #         # 状态空间参数
# #         self.A = nn.Parameter(torch.arange(1, d_state + 1, dtype=torch.float32).repeat(inner_dim, 1))
# #         self.D = nn.Parameter(torch.ones(inner_dim))
# #
# #         # 参数共享投影层 - 减少参数数量
# #         self.proj_in = nn.Linear(dim, inner_dim * 2, bias=False)
# #         self.shared_proj = nn.Linear(inner_dim, inner_dim * 2, bias=False)  # 共享投影层
# #
# #         # 输出投影层
# #         self.proj_out = nn.Linear(inner_dim, dim, bias=False)
# #
# #         # 层归一化
# #         self.norm = nn.LayerNorm(dim)
# #
# #         # 简化参数初始化
# #         nn.init.trunc_normal_(self.A, std=0.02)
# #         nn.init.normal_(self.D, mean=1.0, std=0.02)
# #
# #     def parallel_ssm(self, u):
# #         """并行状态空间模型实现 - 使用离散卷积替代循环"""
# #         A = -torch.exp(self.A)  # (inner_dim, d_state)
# #         batch_size = u.size(0)  # 正确获取批量大小
# #         seq_len = u.size(1)  # 正确获取序列长度
# #         inner_dim = u.size(2)
# #         d_state = self.d_state
# #
# #         # 离散化参数
# #         delta_A = torch.exp(A)  # (inner_dim, d_state)
# #         delta_B_u = u  # (batch_size, seq_len, inner_dim)
# #
# #         # 创建卷积核 (batch_size, inner_dim, seq_len, d_state)
# #         d_kernel = torch.empty(batch_size, inner_dim, seq_len, d_state, device=u.device)
# #
# #         # 扩展delta_A以便广播
# #         delta_A_expanded = delta_A.view(1, 1, inner_dim, d_state)  # (1, 1, inner_dim, d_state)
# #
# #         for t in range(seq_len):
# #             # 获取前t+1个时间步的特征
# #             current_delta_B = delta_B_u[:, :t + 1]  # (batch_size, t+1, inner_dim)
# #             # 添加维度以匹配delta_A_expanded
# #             current_delta_B = current_delta_B.unsqueeze(-1)  # (batch_size, t+1, inner_dim, 1)
# #             # 计算乘积（广播机制自动对齐）
# #             product = current_delta_B * delta_A_expanded  # (batch_size, t+1, inner_dim, d_state)
# #             # 沿时间步维度求和
# #             d_kernel[:, :, t] = product.sum(dim=1)  # (batch_size, inner_dim, d_state)
# #
# #         # 卷积运算
# #         h = torch.einsum('bli,bild->bid', delta_B_u, d_kernel)  # (batch_size, inner_dim, d_state)
# #
# #         # 输出计算
# #         C = self.shared_proj(u)  # 形状: (batch_size, seq_len, inner_dim * d_state)
# #         C = C.view(batch_size, seq_len, 64, 16)  # 重塑成 (batch_size, seq_len, inner_dim, d_state)
# #
# #         y = (h.unsqueeze(1) * C).sum(dim=-1)  # (batch_size, seq_len, inner_dim)
# #         return y + self.D * u
# #
# #     def forward(self, x: Tensor) -> Tensor:
# #         residual = x
# #         x = self.norm(x)
# #
# #         # 投影到更高维度
# #         x_proj = self.proj_in(x)
# #         u, gate = x_proj.chunk(2, dim=-1)
# #
# #         # 1D深度可分离卷积
# #         u = rearrange(u, 'b l d -> b d l')
# #         u = self.conv(u)[:, :, :-self.d_conv + 1]  # 因果卷积
# #         u = rearrange(u, 'b d l -> b l d')
# #
# #         # 并行状态空间模型
# #         x = self.parallel_ssm(u)
# #
# #         # 门控机制
# #         x = F.silu(x) * gate
# #
# #         # 投影回原始维度
# #         x = self.proj_out(x)
# #
# #         return x + residual
# class MambaEncoder(nn.Module):
#     """高效Mamba编码器，修复维度问题"""
#
#     def __init__(self, dim, depth, d_state=16, d_conv=4, expand=2, reduction_factors=None):
#         super().__init__()
#         self.blocks = nn.ModuleList()
#         self.downsample_layers = nn.ModuleList()
#         self.dim = dim
#         self.inner_dim = int(dim * expand)
#
#         if reduction_factors is None:
#             reduction_factors = [1] * depth
#         elif isinstance(reduction_factors, int):
#             reduction_factors = [reduction_factors] * depth
#
#         for i in range(depth):
#             self.blocks.append(MambaBlock(
#                 dim=dim,
#                 d_state=d_state,
#                 d_conv=d_conv,
#                 expand=expand
#             ))
#
#             if i < depth - 1 and reduction_factors[i] > 1:
#                 downsample = nn.Sequential(
#                     Rearrange('b l d -> b d l'),
#                     nn.Conv1d(
#                         dim,  # 使用dim而不是inner_dim
#                         dim,
#                         kernel_size=reduction_factors[i] * 2 - 1,
#                         stride=reduction_factors[i],
#                         padding=reduction_factors[i] - 1,
#                         groups=dim
#                     ),
#                     Rearrange('b d l -> b l d'),
#                     nn.GELU(),
#                     nn.LayerNorm(dim)  # 使用dim而不是inner_dim
#                 )
#                 self.downsample_layers.append(downsample)
#             else:
#                 self.downsample_layers.append(nn.Identity())
#
#         # 修正归一化层使用正确的维度
#         self.final_norm = nn.LayerNorm(dim)  # 使用dim而不是inner_dim
#
#         # 全局池化
#         self.global_pool = nn.Sequential(
#             Rearrange('b l d -> b d l'),
#             nn.AdaptiveAvgPool1d(1),
#             Rearrange('b d 1 -> b d')
#         )
#
#         # 最终投影
#         self.final_proj = nn.Linear(dim, dim)  # 保持维度不变
#
#     def forward(self, x: Tensor) -> Tensor:
#         # 处理并下采样序列
#         for block, downsample in zip(self.blocks, self.downsample_layers):
#             x = block(x)
#             x = downsample(x)
#
#         # 归一化并全局池化
#         x = self.final_norm(x)
#         x = self.global_pool(x)
#         return self.final_proj(x)
#
#
# class ViT(nn.Module):
#     """ViT模块，处理7x7x1输入"""
#
#     def __init__(self, img_size=7, in_channels=1, embed_dim=64, num_heads=8, depth=3):
#         super().__init__()
#         self.embed_dim = embed_dim
#         self.img_size = img_size
#         self.num_patches = img_size * img_size
#
#         self.patch_embed = nn.Linear(in_channels, embed_dim)
#         self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
#         self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
#
#         encoder_layer = nn.TransformerEncoderLayer(
#             d_model=embed_dim,
#             nhead=num_heads,
#             dim_feedforward=embed_dim * 4,
#             activation='gelu',
#             batch_first=True
#         )
#         self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
#
#         self._init_weights()
#
#     def _init_weights(self):
#         nn.init.normal_(self.cls_token, std=1e-6)
#         nn.init.normal_(self.pos_embed, std=0.02)
#
#     def forward(self, x: Tensor) -> Tensor:
#         B, H, W, C = x.shape
#         assert H == W == self.img_size, f"输入尺寸应为{self.img_size}x{self.img_size}，实际是{H}x{W}"
#
#         x = x.reshape(B, H * W, C)
#         x = self.patch_embed(x)
#
#         cls_tokens = self.cls_token.expand(B, -1, -1)
#         x = torch.cat((cls_tokens, x), dim=1)
#         x = x + self.pos_embed
#
#         x = self.transformer(x)
#         return x[:, 0]
#
#
# class TNT_Mamba_Modified(nn.Module):
#     """修复并优化后的TNT-Mamba架构"""
#
#     def __init__(self,
#                  input_shape=(7, 7, 144),
#                  outer_embed_dim=32,
#                  inner_embed_dim=32,
#                  inner_depth=1,
#                  outer_depth=1,
#                  num_heads=4,
#                  mlp_ratio=4.,
#                  num_classes=15):
#         super().__init__()
#
#         H, W, C = input_shape
#         self.num_visual_tokens = H * W
#         self.feature_dim = C
#
#         # 位置编码
#         self.visual_pos_embed = nn.Parameter(torch.zeros(1, self.num_visual_tokens + 1, outer_embed_dim))
#         self.feature_pos_embed = nn.Parameter(torch.zeros(1, self.feature_dim, inner_embed_dim))
#
#         # 特征嵌入层
#         self.feature_embed = nn.Linear(1, inner_embed_dim)
#
#         # 内部Mamba结构
#         self.inner_mamba = MambaEncoder(
#             dim=inner_embed_dim,
#             depth=inner_depth,
#             d_state=16,
#             d_conv=4,
#             expand=2
#         )
#
#         # 外部Transformer
#         self.outer_transformer = nn.TransformerEncoder(
#             nn.TransformerEncoderLayer(
#                 d_model=outer_embed_dim,
#                 nhead=num_heads,
#                 dim_feedforward=int(mlp_ratio * outer_embed_dim),
#                 batch_first=True,
#                 activation='gelu'
#             ),
#             num_layers=outer_depth
#         )
#         self.channel_gate = nn.Sequential(
#             nn.Linear(inner_embed_dim, inner_embed_dim // 4),
#             nn.ReLU(),
#             nn.Linear(inner_embed_dim // 4, 1),
#             nn.Sigmoid()
#         )
#
#         # 投影层
#         self.proj = nn.Linear(inner_embed_dim, outer_embed_dim)
#
#         # ViT分支
#         self.vit = ViT(
#             img_size=7,
#             in_channels=1,
#             embed_dim=outer_embed_dim,
#             num_heads=num_heads,
#             depth=outer_depth
#         )
#
#         # 特征融合
#         self.fusion = nn.Sequential(
#             nn.Linear(outer_embed_dim * 2, outer_embed_dim),
#             nn.GELU(),
#             nn.Dropout(0.1)
#         )
#
#         # 分类头
#         self.norm = nn.LayerNorm(outer_embed_dim)
#         self.head = nn.Linear(outer_embed_dim, num_classes)
#
#         # class token
#         self.cls_token = nn.Parameter(torch.zeros(1, 1, outer_embed_dim))
#
#         # 初始化权重
#         self._init_weights()
#
#     def _init_weights(self):
#         nn.init.trunc_normal_(self.cls_token, std=0.02)
#         nn.init.trunc_normal_(self.visual_pos_embed, std=0.02)
#         nn.init.trunc_normal_(self.feature_pos_embed, std=0.02)
#         self.apply(self._init_weights_module)
#
#     def _init_weights_module(self, module):
#         if isinstance(module, nn.Linear):
#             nn.init.trunc_normal_(module.weight, std=0.02)
#             if module.bias is not None:
#                 nn.init.zeros_(module.bias)
#         elif isinstance(module, nn.LayerNorm):
#             nn.init.zeros_(module.bias)
#             nn.init.ones_(module.weight)
#
#     def forward(self, x: Tensor) -> Tensor:
#         # 分离输入
#         x = x.permute(0, 2, 3, 1)
#         tnt_input = x[:, :, :, :self.feature_dim]
#         vit_input = x[:, :, :, -1].unsqueeze(-1)
#
#         # TNT-Mamba分支处理
#         B, H, W, C = tnt_input.shape
#         visual_tokens = tnt_input.reshape(B, H * W, C)
#         feature_values = visual_tokens.reshape(B * self.num_visual_tokens, C, 1)
#         feature_embeddings = self.feature_embed(feature_values)
#
#         # 添加位置编码
#         feature_embeddings = feature_embeddings + self.feature_pos_embed
#
#         # 通道门控
#         gate_weights = self.channel_gate(feature_embeddings).squeeze(-1)
#         mask = (gate_weights > 0.2).float().unsqueeze(-1)
#         feature_embeddings = feature_embeddings * mask
#
#         # Mamba处理
#         feature_embeddings = self.inner_mamba(feature_embeddings)
#
#         # 投影并重塑
#         projected_features = self.proj(feature_embeddings)
#         visual_tokens = projected_features.reshape(B, self.num_visual_tokens, -1)
#
#         # 外部Transformer处理
#         cls_tokens = self.cls_token.expand(B, -1, -1)
#         visual_tokens = torch.cat((cls_tokens, visual_tokens), dim=1)
#         visual_tokens = visual_tokens + self.visual_pos_embed
#         visual_tokens = self.outer_transformer(visual_tokens)
#         tnt_cls_out = self.norm(visual_tokens[:, 0])
#
#         # ViT分支处理
#         vit_cls_out = self.vit(vit_input)
#
#         # 特征融合
#         fused_features = torch.cat([tnt_cls_out, vit_cls_out], dim=1)
#         fused_features = self.fusion(fused_features)
#
#         # 分类
#         out = self.head(fused_features)
#         return out