# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

BEVFusion is a multi-task multi-sensor fusion framework for autonomous driving perception. It unifies camera, LiDAR, and radar features in a shared Bird's-Eye View (BEV) representation space. The codebase is built on MMDetection3D with custom extensions for efficient BEV pooling and sensor fusion.

## Installation

### Dependencies
- Python >= 3.8, < 3.9
- PyTorch >= 1.9, <= 1.10.2
- OpenMPI = 4.0.4 and mpi4py = 3.0.3 (for torchpack)
- Pillow = 8.4.0
- mmcv = 1.4.0
- mmdetection = 2.20.0
- nuscenes-dev-kit
- torchpack

### Setup
```bash
# Install package in development mode
python setup.py develop
```

### Docker (Recommended)
```bash
cd docker && docker build . -t bevfusion
nvidia-docker run -it -v `pwd`/../data:/dataset --shm-size 16g bevfusion /bin/bash
# Inside container:
cd home && git clone https://github.com/mit-han-lab/bevfusion && cd bevfusion
python setup.py develop
```

## Common Commands

**Note**: All training and evaluation commands use `torchpack dist-run` for distributed execution. For single GPU, use `-np 1`. The codebase doesn't include a native single-GPU training script.

### Data Preparation
Follow MMDetection3D instructions for nuScenes dataset preparation. The dataset should be organized as:
```
data/nuscenes/
├── maps/
├── samples/
├── sweeps/
├── v1.0-test/
├── v1.0-trainval/
├── nuscenes_database/
├── nuscenes_infos_train.pkl
├── nuscenes_infos_val.pkl
└── nuscenes_infos_test.pkl
```

### Download Pretrained Models
```bash
./tools/download_pretrained.sh
```
Downloads checkpoints to `pretrained/` directory:
- `bevfusion-det.pth`, `bevfusion-seg.pth`
- Camera-only and LiDAR-only baselines
- `swint-nuimages-pretrained.pth` (Swin-T backbone initialization)

### Training
Use `torchpack dist-run` for distributed training:
```bash
# BEVFusion detection model
torchpack dist-run -np 8 python tools/train.py configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml --model.encoders.camera.backbone.init_cfg.checkpoint pretrained/swint-nuimages-pretrained.pth --load_from pretrained/lidar-only-det.pth

# BEVFusion segmentation model
torchpack dist-run -np 8 python tools/train.py configs/nuscenes/seg/fusion-bev256d2-lss.yaml --model.encoders.camera.backbone.init_cfg.checkpoint pretrained/swint-nuimages-pretrained.pth

# Camera-only detection
torchpack dist-run -np 8 python tools/train.py configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/default.yaml --model.encoders.camera.backbone.init_cfg.checkpoint pretrained/swint-nuimages-pretrained.pth

# LiDAR-only detection
torchpack dist-run -np 8 python tools/train.py configs/nuscenes/det/transfusion/secfpn/lidar/voxelnet_0p075.yaml
```

### Evaluation
```bash
# BEVFusion detection evaluation (bbox metrics)
torchpack dist-run -np 8 python tools/test.py configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml pretrained/bevfusion-det.pth --eval bbox

# BEVFusion segmentation evaluation (map metrics)
torchpack dist-run -np 8 python tools/test.py configs/nuscenes/seg/fusion-bev256d2-lss.yaml pretrained/bevfusion-seg.pth --eval map
```

### Single GPU Testing
For debugging or small-scale evaluation, you can run without `torchpack dist-run`:
```bash
python tools/test.py [config] [checkpoint] --eval [metric]
```

### Benchmarking
Profile model inference speed:
```bash
python tools/benchmark.py [config] [checkpoint] --samples 2000
```

### Visualization
Visualize predictions on dataset samples:
```bash
python tools/visualize.py [config] [checkpoint] --show-dir [output_dir]
```

### Model Export
Export to ONNX format:
```bash
python tools/export.py [config] [checkpoint] --cfg-options [options]
```

### TensorRT Deployment
See [CUDA-BEVFusion](https://github.com/NVIDIA-AI-IOT/Lidar_AI_Solution/tree/master/CUDA-BEVFusion) for TensorRT INT8 optimization and deployment achieving 25fps on Jetson Orin.

## Architecture

### BEVFusion Model Structure (`mmdet3d/models/fusion_models/bevfusion.py`)
The model consists of:
1. **Encoders**: Modular sensor encoders (camera, LiDAR, radar)
   - Camera: backbone (Swin-T/ResNet) → neck (LSS/GeneralizedLSS) → view transformer
   - LiDAR: voxelization (Voxelization/DynamicScatter) → backbone (SECOND/SparseEncoder)
   - Radar: similar to LiDAR encoder
2. **Fuser**: Combines multi-modal features (ConvFuser in `mmdet3d/models/fusers/`)
3. **Decoder**: Processes fused BEV features (backbone + neck)
4. **Heads**: Task-specific heads (detection: CenterPoint/TransFusion, segmentation: VanillaHead)

### Key Custom Operators (`mmdet3d/ops/`)
- `bev_pool`: Efficient BEV pooling operator (40x speedup over naive implementation)
- `sparse_conv`: Sparse convolutional networks for LiDAR processing
- `voxel`: Voxelization operations for point clouds
- `iou3d`: 3D IoU calculation

### Configuration System
YAML-based hierarchical configs in `configs/`:
- `configs/default.yaml`: Base training configuration (epochs, checkpoint, logging)
- `configs/nuscenes/default.yaml`: Dataset-specific defaults
- Task-specific configs: `det/` (detection) and `seg/` (segmentation)
- Model variant configs: `camera+lidar/`, `camera/`, `lidar/`

Configs use inheritance and variable substitution (`${variable}`). For example:
```yaml
voxel_size: [0.075, 0.075, 0.2]
point_cloud_range: [-54.0, -54.0, -5.0, 54.0, 54.0, 3.0]
model:
  encoders:
    lidar:
      voxelize:
        point_cloud_range: ${point_cloud_range}
        voxel_size: ${voxel_size}
```

Configs are merged recursively. Override settings via command line: `--model.encoders.camera.backbone.init_cfg.checkpoint pretrained/swint-nuimages-pretrained.pth`

## Development Notes

### Adding New Components
1. **Backbones**: Add to `mmdet3d/models/backbones/` and register with `BACKBONES`
2. **Fusers**: Add to `mmdet3d/models/fusers/` and register with `FUSERS`
3. **Heads**: Add to `mmdet3d/models/heads/` and register with `HEADS`
4. **View Transformers**: Add to `mmdet3d/models/vtransforms/` and register with `VTRANSFORMS`

### Custom CUDA Extensions
The `setup.py` compiles several CUDA extensions. When modifying ops:
1. Update source files in `mmdet3d/ops/[name]/src/`
2. Modify `setup.py` if adding new ops or changing compilation flags
3. Reinstall: `python setup.py develop`

### Dataset Compatibility
The codebase uses a forked version of MMDetection3D from before coordinate system refactoring. Regenerate info files using this codebase's `tools/data_converter/` scripts rather than using MMDetection3D's.

## Development Environment

### Git Ignored Paths
- `models/`, `data/`, `runs/`: Experimental results and datasets
- `*.so`: Compiled CUDA extensions
- `build/`, `dist/`, `*.egg-info/`: Build artifacts
- `__pycache__/`, `*.py[cod]`: Python cache files

### Workspace Setup
1. Clone repository and install dependencies
2. Prepare dataset in `data/` (symlink or copy)
3. Run `python setup.py develop` to compile CUDA extensions
4. Use Docker for reproducible environment

## Troubleshooting

### Common Issues
1. **Pillow version**: Must be exactly 8.4.0 due to compatibility issues
2. **CUDA extension compilation**: Ensure PyTorch CUDA version matches system CUDA
3. **Out of memory**: Reduce batch size in config or use gradient accumulation
4. **Data loading**: Ensure nuScenes dataset is properly symlinked to `data/` directory
5. **torchpack errors**: Install OpenMPI 4.0.4 and mpi4py 3.0.3 exactly

### Performance Tips
- Use the Docker image for consistent environment
- Enable `cudnn_benchmark: true` in config for fixed input sizes
- Use FP16 training with `fp16:` configuration
- The efficient `bev_pool` operator is critical for performance; verify it's compiled