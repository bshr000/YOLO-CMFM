# 文件来源于魔鬼面具

import warnings
warnings.filterwarnings('ignore')
import argparse
import logging
import math
import os
import random
import time
import sys
from copy import deepcopy
from pathlib import Path
from threading import Thread

import numpy as np
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
import torch.utils.data
import yaml
from torch.cuda import amp
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm

from ultralytics import YOLO
from ultralytics.utils.torch_utils import select_device
from ultralytics.nn.tasks import attempt_load_weights

def get_weight_size(path):
    stats = os.stat(path)
    return f'{stats.st_size / 1024 / 1024:.1f}'

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, default='/mnt/data/zxy/YOLOv11-RGBT-vedai/train_program_ogsod/runs/train/yolo11m-hybridfusion-CMFM-400-OGSOD/weights/best.pt', help='trained weights path')
    parser.add_argument('--batch', type=int, default=1, help='total batch size for all GPUs')
    parser.add_argument('--imgs', nargs='+', type=int, default=[640, 640], help='[height, width] image sizes')
    parser.add_argument('--device', default='', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--warmup', default=200, type=int, help='warmup time')
    parser.add_argument('--testtime', default=1000, type=int, help='test time')
    parser.add_argument('--channels', default=4, type=int, help='channels')
    parser.add_argument('--half', action='store_true', default=False, help='fp16 mode.')
    opt = parser.parse_args()
    
    device = select_device(opt.device, batch=opt.batch)
    
    # Model
    weights = opt.weights
    if weights.endswith('.pt'):
        model = attempt_load_weights(weights, device=device, fuse=True)
        print(f'Loaded {weights}')  # report
    else:
        model = YOLO(weights).model
        model.fuse()
        
    model = model.to(device)
    example_inputs = torch.randn((opt.batch, opt.channels, *opt.imgs)).to(device)
    
    if opt.half:
        model = model.half()
        example_inputs = example_inputs.half()

    # ------------------ [新增] 计算 Params 和 GFLOPs ------------------
    print('Computing Params and GFLOPs...')
    try:
        from thop import profile
        # 使用 batch=1 计算标准的 GFLOPs
        flops_input = torch.randn(1, opt.channels, *opt.imgs).to(device)
        if opt.half:
            flops_input = flops_input.half()
        
        # 使用 deepcopy 防止对原模型产生副作用
        # profile 返回的是 MACs, 1 GFLOPs ≈ 2 * MACs / 1e9
        macs, params_count = profile(deepcopy(model), inputs=(flops_input, ), verbose=False)
        
        GFLOPs = macs * 2 / 1e9
        Params_M = params_count / 1e6
        
    except ImportError:
        print("Warning: 'thop' library not found. Installing via 'pip install thop' recommended.")
        # 如果没有thop，回退到仅计算参数量
        Params_M = sum(p.numel() for p in model.parameters()) / 1e6
        GFLOPs = 0.0
    
    print(f'Params: {Params_M:.2f}M, GFLOPs: {GFLOPs:.2f}')
    # ----------------------------------------------------------------

    print('begin warmup...')
    for i in tqdm(range(opt.warmup), desc='warmup....'):
        model(example_inputs)
    
    print('begin test latency...')
    time_arr = []
    
    for i in tqdm(range(opt.testtime), desc='test latency....'):
        if device.type == 'cuda':
            torch.cuda.synchronize()
        start_time = time.time()
        
        model(example_inputs)
        
        if device.type == 'cuda':
            torch.cuda.synchronize()
        end_time = time.time()
        time_arr.append(end_time - start_time)
    
    std_time = np.std(time_arr)
    infer_time_per_image = np.sum(time_arr) / (opt.testtime * opt.batch)
    fps = 1 / infer_time_per_image
    
    # ------------------ [修改] 更新 Print 输出 包含 Params/GFLOPs ------------------
    if weights.endswith('.pt'):
        print(f'model weights:{opt.weights} size:{get_weight_size(opt.weights)}M (bs:{opt.batch}) '
              f'Params:{Params_M:.2f}M GFLOPs:{GFLOPs:.2f} '
              f'Latency:{infer_time_per_image:.5f}s +- {std_time:.5f}s fps:{fps:.1f}')
    else:
        print(f'model yaml:{opt.weights} (bs:{opt.batch}) '
              f'Params:{Params_M:.2f}M GFLOPs:{GFLOPs:.2f} '
              f'Latency:{infer_time_per_image:.5f}s +- {std_time:.5f}s fps:{fps:.1f}')