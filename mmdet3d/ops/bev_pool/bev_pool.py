import torch

from . import bev_pool_ext
#表示从当前文件夹下面获得一个bev_pool_ext的文件
__all__ = ["bev_pool"]


class QuickCumsum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, geom_feats, ranks):
        x = x.cumsum(0)
        kept = torch.ones(x.shape[0], device=x.device, dtype=torch.bool)
        kept[:-1] = ranks[1:] != ranks[:-1]

        x, geom_feats = x[kept], geom_feats[kept]
        x = torch.cat((x[:1], x[1:] - x[:-1]))

        # save kept for backward
        ctx.save_for_backward(kept)

        # no gradient for geom_feats
        ctx.mark_non_differentiable(geom_feats)

        return x, geom_feats

    @staticmethod
    def backward(ctx, gradx, gradgeom):
        (kept,) = ctx.saved_tensors
        back = torch.cumsum(kept, 0)
        back[kept] -= 1

        val = gradx[back]

        return val, None, None


class QuickCumsumCuda(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, geom_feats, ranks, B, D, H, W):
        kept = torch.ones(x.shape[0], device=x.device, dtype=torch.bool)
        kept[1:] = ranks[1:] != ranks[:-1]
        """
        这个是切片过程相当于是错位对齐,举一个ranks = [1,1,20,20,40]的例子,那么ranks[1:]
        =[1,20,20,40],ranks[:-1] = [1,1,20,20]
        新生成的张量为[1!=1,20!=1,20!=20,40!20]
        """
        interval_starts = torch.where(kept)[0].int()
        #这段代码会把kept里面所有值为True的元素拿出来(where函数)
        interval_lengths = torch.zeros_like(interval_starts)
        interval_lengths[:-1] = interval_starts[1:] - interval_starts[:-1]
        #特判最后一个落在同一个格子里面的长度
        interval_lengths[-1] = x.shape[0] - interval_starts[-1]
        geom_feats = geom_feats.int()
        #这个会计算一个前缀和的东西，这里作者自编了些底层算子by c++
        out = bev_pool_ext.bev_pool_forward(
            x,
            geom_feats,
            interval_lengths,
            interval_starts,
            B,
            D,
            H,
            W,
        )

        ctx.save_for_backward(interval_starts, interval_lengths, geom_feats)
        ctx.saved_shapes = B, D, H, W
        return out

    @staticmethod
    def backward(ctx, out_grad):
        interval_starts, interval_lengths, geom_feats = ctx.saved_tensors
        B, D, H, W = ctx.saved_shapes

        out_grad = out_grad.contiguous()
        x_grad = bev_pool_ext.bev_pool_backward(
            out_grad,
            geom_feats,
            interval_lengths,
            interval_starts,
            B,
            D,
            H,
            W,
        )

        return x_grad, None, None, None, None, None, None


def bev_pool(feats, coords, B, D, H, W):
    """
    feats特征形状(N,C),coords表示坐标形状(N,4)分别代表x,y,z,batch_id
    B表示batch_size,D表示depth,H表示height(x),W表示y
    这个是核心代码
    """
    assert feats.shape[0] == coords.shape[0]
    """
    这个切片是这么理解的,我们切第0列会得到一个长度为N的一维Tensor,表示每一个点的x坐标
    这样子再乘以BEVgird的属性W*D*B防止重复,以此类推,这样子落在同一个BEVgrid的点会有
    相连的ranks(which is 1 dimension tensor)落在同一个Voxel里面的rank值是完全相同的
    """
    ranks = (
        coords[:, 0] * (W * D * B) #h
        + coords[:, 1] * (D * B) #w
        + coords[:, 2] * B #d
        + coords[:, 3] #b
    )
    indices = ranks.argsort()
    """indices表示一个形状相同的张量,存储的是一个排名到原来位置的关系
    值得注意的是就算rank相同indices也只能返回相邻的值接下来以
    indices = [2,3,0,1]为例,那么新构造出来的feats[0] = feats[2],feats[1] 
    =feats[3],其实从小到大排个序,可能python就是这么写的"""
    feats, coords, ranks = feats[indices], coords[indices], ranks[indices]

    x = QuickCumsumCuda.apply(feats, coords, ranks, B, D, H, W)
    x = x.permute(0, 4, 1, 2, 3).contiguous() 
    return x
