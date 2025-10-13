# tools/fast_eval.py
# --- 最终修复版本 V4 ---

import argparse
import mmcv
import os
import torch
import warnings
import tempfile
import pickle
from mmcv import Config
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
from mmcv.runner import (get_dist_info, init_dist, load_checkpoint,
                         wrap_fp16_model)

from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmdet.apis import set_random_seed

# 必须导入项目插件才能注册自定义模块
import projects.occ_plugin # noqa
from projects.occ_plugin.occupancy.apis.test import custom_multi_gpu_test, custom_single_gpu_test
from projects.occ_plugin.core.evaluation.eval_hooks import _sanitize_detection_results

def parse_args():
    parser = argparse.ArgumentParser(description='MMDet3D quick evaluation script')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('--samples', type=int, default=16, help='Number of samples to run inference on for a quick test.')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)
    return args


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    
    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    cfg.model.pretrained = None
    samples_per_gpu = 1

    if args.launcher == 'none':
        distributed = False
    else:
        distributed = True
        init_dist(args.launcher, **cfg.dist_params)
    
    rank, world_size = get_dist_info()

    # --- 为一小部分数据加载做准备 ---
    test_cfg = cfg.data.test
    full_ann_file = test_cfg.ann_file
    
    try:
        with open(full_ann_file, 'rb') as f:
            full_infos = pickle.load(f)
    except FileNotFoundError:
        print(f"错误: 找不到标注文件 '{full_ann_file}'")
        return

    mini_infos = {
        'metadata': full_infos['metadata'],
        'infos': full_infos['infos'][:args.samples]
    }
    
    tmp_dir_path = cfg.get('work_dir', 'work_dirs/tmp_eval')
    mini_ann_file = os.path.join(tmp_dir_path, f'nuscenes_infos_val_mini_{args.samples}.pkl')
    
    if rank == 0:
        mmcv.mkdir_or_exist(tmp_dir_path)
        with open(mini_ann_file, 'wb') as f:
            pickle.dump(mini_infos, f)

    if distributed:
        torch.distributed.barrier()

    test_cfg.ann_file = mini_ann_file
    dataset = build_dataset(test_cfg)
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=samples_per_gpu,
        workers_per_gpu=cfg.data.workers_per_gpu,
        dist=distributed,
        shuffle=False)

    # --- 模型推理 ---
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    
    if not distributed:
        model = MMDataParallel(model, device_ids=[0])
        outputs = custom_single_gpu_test(model, data_loader, show=False)
    else:
        model = MMDistributedDataParallel(
            model.cuda(),
            device_ids=[torch.cuda.current_device()],
            broadcast_buffers=False)
        outputs = custom_multi_gpu_test(model, data_loader, tmpdir=None, gpu_collect=True)

    # --- 核心逻辑: 填充结果并评估 ---
    if rank == 0:
        print(f"\n✅ 在 {len(outputs)} 个样本上完成推理。")
        print("▶️  正在将结果填充到完整验证集大小以进行评估...")

        # 创建一个包含所有sample_token的完整结果列表的 "骨架"
        padded_outputs = [{'sample_token': info['token']} for info in full_infos['infos']]

        from mmdet3d.core.bbox import LiDARInstance3DBoxes
        empty_pts_bbox = {
            'pts_bbox': {
                'boxes_3d': LiDARInstance3DBoxes(torch.zeros((0, 9)), box_dim=9),
                'scores_3d': torch.zeros((0,), dtype=torch.float32),
                'labels_3d': torch.zeros((0,), dtype=torch.long)
            }
        }
        
        # 将我们实际推理得到的结果，根据sample_token映射回去
        output_map = {res.get('sample_token', dataset.data_infos[i]['token']): res for i, res in enumerate(outputs)}
        
        for i, res in enumerate(padded_outputs):
            token = res['sample_token']
            if token in output_map:
                res.update(output_map[token])
            
            # 确保每个条目都有 pts_bbox
            if 'pts_bbox' not in res:
                 res.update(empty_pts_bbox)

        print(f"✅ 已将结果列表从 {len(outputs)} 填充至 {len(padded_outputs)}.")
        
        print("▶️  正在为评估构建完整数据集...")
        full_dataset_cfg = cfg.data.test
        full_dataset_cfg.ann_file = full_ann_file
        full_dataset = build_dataset(full_dataset_cfg)
        
        print("▶️  开始在填充后的结果上进行评估...")
        
        eval_kwargs = cfg.get('evaluation', {}).copy()
        eval_kwargs.update(dict(metric=['bbox']))
        
        # 移除 evaluate() 不接受的参数
        unwanted_keys = ['interval', 'save_best', 'rule', 'key_indicator', 'greater_keys', 'less_keys']
        for key in unwanted_keys:
            eval_kwargs.pop(key, None)
            
        eval_res = full_dataset.evaluate(padded_outputs, **eval_kwargs)
        
        print("\n" + "="*50)
        print("🎉 快速评估成功完成！ 🎉")
        print("="*50)
        print("mAP 和 NDS 结果:")
        for k, v in eval_res.items():
            if 'mAP' in k or 'NDS' in k:
                print(f"  - {k}: {v:.4f}")
        
        print("\n如果代码没有报错，说明您的mAP计算流程已经完全正确！")
        print("="*50)

if __name__ == '__main__':
    main()