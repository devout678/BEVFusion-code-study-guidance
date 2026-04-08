import argparse
import copy
import os
import random
import time

import numpy as np
import torch
from mmcv import Config
from torchpack import distributed as dist
from torchpack.environ import auto_set_run_dir, set_run_dir
from torchpack.utils.config import configs

from mmdet3d.apis import train_model
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from mmdet3d.utils import get_root_logger, convert_sync_batchnorm, recursive_eval


def main():
    dist.init() 
    #启动分布式后端，让不同的GPU之间通信(默认多卡)

    parser = argparse.ArgumentParser()
    #允许程序读入我们来自电脑屏幕的输入的参数
    """
    torchpack dist-run -np 8 python tools/train.py 
    configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml 
    --model.encoders.camera.backbone.init_cfg.checkpoint pretrained/swint-nuimages-pretrained.pth 
    --load_from pretrained/lidar-only-det.pth 
    """
    #接下来这一段是标准范式
    parser.add_argument("config", metavar="FILE", help="config file")
    #这一种参数前面没有--的就一定要出现，而且是按出现顺序得到的
    parser.add_argument("--run-dir", metavar="DIR", help="run directory")
    #这种参数是可选的，加了--以后是什么就是什么
    args, opts = parser.parse_known_args()
    #这个函数返回两个参数:args是已知的参数，已经被定义，opts是未定义的
    configs.load(args.config, recursive=True)
    #这个会递归的找到最深处的符合标准的，对于中间出现的ymal文件进行融合
    #入果出现相同的参数我们以内层的覆盖掉外层的(可以去看laod 源码)
    configs.update(opts)

    cfg = Config(recursive_eval(configs), filename=args.config)
    #Config函数把普通的字典变成MMDET可识别的东西,recursive_eval把一些套娃参数变成真的值
    torch.backends.cudnn.benchmark = cfg.cudnn_benchmark
    torch.cuda.set_device(dist.local_rank())

    if args.run_dir is None:
        args.run_dir = auto_set_run_dir()
    else:
        set_run_dir(args.run_dir)
    cfg.run_dir = args.run_dir

    # dump config
    cfg.dump(os.path.join(cfg.run_dir, "configs.yaml"))

    # init the logger before other steps
    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    log_file = os.path.join(cfg.run_dir, f"{timestamp}.log")
    logger = get_root_logger(log_file=log_file)

    # log some basic info
    logger.info(f"Config:\n{cfg.pretty_text}")

    # set random seeds
    if cfg.seed is not None:
        logger.info(
            f"Set random seed to {cfg.seed}, "
            f"deterministic mode: {cfg.deterministic}"
        )
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        if cfg.deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    datasets = [build_dataset(cfg.data.train)]

    model = build_model(cfg.model)
    """这个build_model函数相当于一个总开关,会找到一个,他会把__init__
    .py这个函数里面的东西找到,然后把这些东西加入到注册表里面，这个注册
    表机制是mmdet3D自带的东西,你只要在声明类的时候加了一个装饰器，
    @xxx然后模型自己就会知道这个东西应该注册到哪个里面"""
    #这个MMDET3d自带的东西，会找到
    model.init_weights()
    if cfg.get("sync_bn", None):
        if not isinstance(cfg["sync_bn"], dict):
            cfg["sync_bn"] = dict(exclude=[])
        model = convert_sync_batchnorm(model, exclude=cfg["sync_bn"]["exclude"])

    logger.info(f"Model:\n{model}")
    train_model(
        model,
        datasets,
        cfg,
        distributed=True,
        validate=True,
        timestamp=timestamp,
    )


if __name__ == "__main__":
    main()
