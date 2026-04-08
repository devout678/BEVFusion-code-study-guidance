from typing import Tuple

import torch
from mmcv.runner import force_fp32
from torch import nn

from mmdet3d.models.builder import VTRANSFORMS

from .base import BaseDepthTransform

__all__ = ["DepthLSSTransform"]
"""
这个__all__起到一个门卫的性质,对于这个路径文件mmdet3d/models/__init__.py
我们会发现有一个frome .xx import * 这个*表示全部导入，那会导致十分混乱
写了这个语句的话只会导入里面的这个DepthLSSTransform类了(不然什么torch也会
导入进来)

接下来执行的是大名鼎鼎的LSS操作,BEVFusion在其上做了一些改变,
用点云的深度信息辅助了生成(可以看父类的forward函数),事实上这对
模型的性能没有显著的提升，所以论文没有提到"""
@VTRANSFORMS.register_module()
class DepthLSSTransform(BaseDepthTransform):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        image_size: Tuple[int, int],
        feature_size: Tuple[int, int],
        xbound: Tuple[float, float, float],
        ybound: Tuple[float, float, float],
        zbound: Tuple[float, float, float],
        dbound: Tuple[float, float, float],
        downsample: int = 1,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            image_size=image_size,
            feature_size=feature_size,
            xbound=xbound,
            ybound=ybound,
            zbound=zbound,
            dbound=dbound,
        )
        self.dtransform = nn.Sequential(
            nn.Conv2d(1, 8, 1),
            nn.BatchNorm2d(8),
            nn.ReLU(True),
            nn.Conv2d(8, 32, 5, stride=4, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.Conv2d(32, 64, 5, stride=2, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
        )
        self.depthnet = nn.Sequential(
            nn.Conv2d(in_channels + 64, in_channels, 3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(True),
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(True),
            nn.Conv2d(in_channels, self.D + self.C, 1), 
            #最后一个卷积层预测了D个深度概率和C个图像特征
        )
        if downsample > 1:
            assert downsample == 2, downsample
            self.downsample = nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(True),
                nn.Conv2d(
                    out_channels,
                    out_channels,
                    3,
                    stride=downsample,
                    padding=1,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(True),
            )
        else:
            self.downsample = nn.Identity()

    @force_fp32()
    def get_cam_feats(self, x, d): #Frustum Feature Extraction
        B, N, C, fH, fW = x.shape

        d = d.view(B * N, *d.shape[2:])
        """
        *在python里面表示元组的解包,又是由于进来的数据在试验阶段会发生
        变化，所以我们不能把他们写死(具体的数值)，故而我们保证这几个维度
        不变,这样子不管上面怎么动,shape[2:]反正会更着变
        """
        x = x.view(B * N, C, fH, fW) #把几个摄像头的特征图平铺展开

        d = self.dtransform(d)
        x = torch.cat([d, x], dim=1) #把深度图和特征图在Channel方向拼接
        x = self.depthnet(x)
        """
        可以看到depthnet以后x的形状变成了(B*N,self.D+self.C,fH,fW)
        切片的方式在这里是dim = 0保留,dim = 1切片到前self.D个,这样子
        的话就是shape = [B*N,self.D,fH,fW],这样子的话每一个3D目标点
        都有唯一的一个深度概率,这样子softmax(dim=1)表示的意思是对于每一个
        固定的(B,H,W),都会使得他们的depth相加为1
        """
        depth = x[:, : self.D].softmax(dim=1)
        """
        这里depth.unsqueeze(1)得到(B,1,Depth,H,W)的形状
        depth.unsqueeze(1) 表示把第一维度空出来,然后去做广播机制,
        [B,1,D,H,W]  和[B,C,1,H,W] 同时广播到[B,C,D,H,W]然后对应元素
        相乘(这里最好画个图理解一下), 那么每一个C都会乘以深度的概率
        """
        x = depth.unsqueeze(1) * x[:, self.D : (self.D + self.C)].unsqueeze(2)

        x = x.view(B, N, self.C, self.D, fH, fW)
        x = x.permute(0, 1, 3, 4, 5, 2)
        return x

    def forward(self, *args, **kwargs):
        #x来自父类函数的forward()的结果,是一个深度监督的东西
        x = super().forward(*args, **kwargs)
        x = self.downsample(x)
        return x