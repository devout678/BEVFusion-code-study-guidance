import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmcv.runner import BaseModule, auto_fp16

from mmdet.models.builder import NECKS

__all__ = ["GeneralizedLSSFPN"]


@NECKS.register_module()
class GeneralizedLSSFPN(BaseModule):
    def __init__(
        self,
        in_channels,
        out_channels,
        num_outs,
        start_level=0,
        end_level=-1,
        no_norm_on_lateral=False,
        conv_cfg=None,
        norm_cfg=dict(type="BN2d"),
        act_cfg=dict(type="ReLU"),
        upsample_cfg=dict(mode="bilinear", align_corners=True),
    ) -> None:
        super().__init__()
        assert isinstance(in_channels, list)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_ins = len(in_channels)
        self.num_outs = num_outs
        self.no_norm_on_lateral = no_norm_on_lateral
        self.fp16_enabled = False
        self.upsample_cfg = upsample_cfg.copy()
        #这里.copy()是因为python默认使用引用传递，你任何一个改变
        #都会牵一发而动全身，这时候传一个拷贝就好了

        if end_level == -1:
            self.backbone_end_level = self.num_ins - 1
            # assert num_outs >= self.num_ins - start_level
        else:
            # if end_level < inputs, no extra level is allowed
            self.backbone_end_level = end_level
            assert end_level <= len(in_channels)
            assert num_outs == end_level - start_level
        self.start_level = start_level
        self.end_level = end_level

        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()

        for i in range(self.start_level, self.backbone_end_level):
            l_conv = ConvModule(
                in_channels[i]
                + (
                    in_channels[i + 1]
                    if i == self.backbone_end_level - 1
                    else out_channels
                ), #这个是和上一层拼接后的channel数
                out_channels,
                1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg if not self.no_norm_on_lateral else None,
                act_cfg=act_cfg,
                inplace=False,
            )
            fpn_conv = ConvModule(
                out_channels,
                out_channels,
                3,
                padding=1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg,
                inplace=False,
            )

            self.lateral_convs.append(l_conv)
            self.fpn_convs.append(fpn_conv)

    @auto_fp16()
    def forward(self, inputs):
        """Forward function."""
        # upsample -> cat -> conv1x1 -> conv3x3
        assert len(inputs) == len(self.in_channels)

        # build laterals，把Backbone输出的各层特征图存进一个列表lateral列表里面
        # 这里面每一个元素都是一个Tensor
        laterals = [inputs[i + self.start_level] for i in range(len(inputs))]
        # build top-down path
        used_backbone_levels = len(laterals) - 1
        for i in range(used_backbone_levels - 1, -1, -1):
            """
            这里第一步进行的是一个上采样过程,把literal[i+1]的形状变成[i]
            相同，这里.shape[2:]的细节:这些Tensor的形状是B*C*H*W
            C可以不相同,但是H,W要相同,这样好做后续在通道维度的拼接
            **self.upsample_cfg是具体方法,bilinear(双线性插值)(见文件25行)
            """
            x = F.interpolate(
                laterals[i + 1],
                size=laterals[i].shape[2:],
                **self.upsample_cfg,
            )
            """
            self.lateral_convs是一个nn.module类,可以看成是一个专门存贮
            神经网络模块的列表,这个是在初始化的时候定义的,然后我们做一个循环
            往里面填卷积神经网络(因为最后一层处理比较特殊，所以不能都一样)
            """
            laterals[i] = torch.cat([laterals[i], x], dim=1)
            laterals[i] = self.lateral_convs[i](laterals[i]) #先做一个1*1卷积
            laterals[i] = self.fpn_convs[i](laterals[i]) #再做一个3*3卷积

        # build outputs
        outs = [laterals[i] for i in range(used_backbone_levels)]
        #通常这个out在下一层之前会做拼接操作，或者是只取resolution最大的那个
        return tuple(outs)
