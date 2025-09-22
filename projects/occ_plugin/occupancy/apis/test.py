# -*- coding: utf-8 -*-
import os.path as osp
import shutil
import tempfile
import time

import mmcv
import numpy as np
import torch
import torch.distributed as dist
from mmcv.runner import get_dist_info
from mmdet.utils import get_root_logger
from fvcore.nn import parameter_count_table

from projects.occ_plugin.utils.formating import cm_to_ious, format_SC_results, format_SSC_results
from projects.occ_plugin.core import save_occ

from mmcv.parallel import DataContainer as DC
from mmdet3d.core.bbox import LiDARInstance3DBoxes

# 只保留这几个键，避免无关键导致 forward 报错
ALLOWED_KEYS = {'img_inputs', 'points', 'img_metas', 'gt_occ', 'visible_mask'}

def _keep_only_allowed_keys(batch):
    if isinstance(batch, dict):
        for k in list(batch.keys()):
            if k not in ALLOWED_KEYS:
                batch.pop(k, None)
    return batch

def _unwrap_dc(x):
    """拿到 DataContainer 内部的 data。"""
    if isinstance(x, DC):
        return x.data
    return x

def _to_tensor_cpu(x, dtype=None):
    """把任意对象变成 CPU Tensor（不带 grad）。"""
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        t = x
    else:
        t = torch.as_tensor(x)
    if dtype is not None:
        t = t.to(dtype=dtype)
    return t.detach().cpu()

def _to_lidar_boxes_compat(boxes, n=None):
    """
    把 boxes 转成 LiDARInstance3DBoxes（CPU），自动兼容 7/9 维。
    支持：LiDARInstance3DBoxes / BaseInstance3DBoxes（有 .tensor）/ Tensor / ndarray / list
    """
    if boxes is None:
        return None

    # 已是 LiDARInstance3DBoxes
    if isinstance(boxes, LiDARInstance3DBoxes):
        t = boxes.tensor.detach().cpu()
        if n is not None:
            t = t[:n]
        # 保持原始维度（7 或 9）
        return LiDARInstance3DBoxes(t, box_dim=t.shape[-1])

    # 有 .tensor（例如其他 boxes3d 类型）
    if hasattr(boxes, 'tensor'):
        t = _to_tensor_cpu(boxes.tensor, dtype=torch.float32)
        if n is not None:
            t = t[:n]
        last = int(t.size(-1))
        if last >= 9:
            return LiDARInstance3DBoxes(t[..., :9].contiguous(), box_dim=9)
        elif last >= 7:
            return LiDARInstance3DBoxes(t[..., :7].contiguous(), box_dim=7)
        else:
            pad = t.new_zeros(t.shape[0], 7 - last)
            return LiDARInstance3DBoxes(torch.cat([t, pad], dim=-1), box_dim=7)

    # Tensor / ndarray / list
    t = _to_tensor_cpu(boxes, dtype=torch.float32)
    if t.numel() == 0:
        return LiDARInstance3DBoxes(torch.zeros((0, 7), dtype=torch.float32), box_dim=7)
    t = t.reshape(-1, t.shape[-1])
    if n is not None:
        t = t[:n]
    last = int(t.size(-1))
    if last >= 9:
        return LiDARInstance3DBoxes(t[..., :9].contiguous(), box_dim=9)
    elif last >= 7:
        return LiDARInstance3DBoxes(t[..., :7].contiguous(), box_dim=7)
    else:
        pad = t.new_zeros(t.shape[0], 7 - last)
        return LiDARInstance3DBoxes(torch.cat([t, pad], dim=-1), box_dim=7)

def _get_token_from_metas(metas_one):
    """从 img_metas 中尽量取 sample token（多重兜底）。"""
    m = metas_one
    if isinstance(m, (list, tuple)) and len(m) > 0:
        m = m[0]
    if isinstance(m, DC):
        m = m.data
        if isinstance(m, (list, tuple)) and len(m) > 0:
            m = m[0]
    if not isinstance(m, dict):
        return ''
    # 常见字段
    for key in ['token', 'sample_idx', 'lidar_token']:
        if key in m and isinstance(m[key], str):
            return m[key]
    # nuScenes 风格：m['curr']['token']
    if 'curr' in m and isinstance(m['curr'], dict) and 'token' in m['curr']:
        return m['curr']['token']
    return ''

# --- 替换 _extract_pts_bbox_from_result ---
def _extract_pts_bbox_from_result(result):
    """将模型单帧输出统一成 NuScenes 期望格式（支持 9 维: 含速度）"""
    def _mk_boxes(boxes):
        boxes = _unwrap_dc(boxes)
        if boxes is None:
            return LiDARInstance3DBoxes(torch.zeros((0, 9), dtype=torch.float32), box_dim=9)
        if isinstance(boxes, LiDARInstance3DBoxes):
            t = boxes.tensor.detach().cpu()
            dim = t.size(-1)
            box_dim = 9 if dim >= 9 else 7
            return LiDARInstance3DBoxes(t[..., :box_dim].contiguous(), box_dim=box_dim)
        t = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, torch.as_tensor(boxes).shape[-1]).cpu()
        if t.numel() == 0:
            return LiDARInstance3DBoxes(torch.zeros((0, 9)), box_dim=9)
        dim = t.size(-1)
        box_dim = 9 if dim >= 9 else 7
        return LiDARInstance3DBoxes(t[..., :box_dim].contiguous(), box_dim=box_dim)

    def _mk_scores_labels(scores, labels, n):
        scores = torch.as_tensor(_unwrap_dc(scores) if scores is not None else [], dtype=torch.float32).view(-1).cpu()
        labels = torch.as_tensor(_unwrap_dc(labels) if labels is not None else [], dtype=torch.long).view(-1).cpu()
        m = min(n, scores.numel(), labels.numel())
        if m == 0:
            return torch.zeros((0,), dtype=torch.float32), torch.zeros((0,), dtype=torch.long)
        return scores[:m], labels[:m]

    if not isinstance(result, dict):
        return None

    # 第一优先：顶层 pts_bbox 三件套
    if 'pts_bbox' in result and isinstance(result['pts_bbox'], dict):
        b = result['pts_bbox']
        boxes = _mk_boxes(b.get('boxes_3d', None))
        n = len(boxes.tensor)
        scores, labels = _mk_scores_labels(b.get('scores_3d', None), b.get('labels_3d', None), n)
        # 对齐长度
        n = min(n, scores.numel(), labels.numel())
        boxes = LiDARInstance3DBoxes(boxes.tensor[:n], box_dim=boxes.box_dim)
        return {'boxes_3d': boxes, 'scores_3d': scores[:n], 'labels_3d': labels[:n]}

    # 次优：散落在顶层
    boxes = None; scores = None; labels = None
    for k in ['boxes_3d', 'boxes', 'det_boxes']:
        if k in result:
            boxes = result[k]; break
    for k in ['scores_3d', 'scores', 'det_scores']:
        if k in result:
            scores = result[k]; break
    for k in ['labels_3d', 'labels', 'det_labels']:
        if k in result:
            labels = result[k]; break
    if boxes is not None and scores is not None and labels is not None:
        boxes = _mk_boxes(boxes)
        n = len(boxes.tensor)
        scores, labels = _mk_scores_labels(scores, labels, n)
        n = min(n, scores.numel(), labels.numel())
        boxes = LiDARInstance3DBoxes(boxes.tensor[:n], box_dim=boxes.box_dim)
        return {'boxes_3d': boxes, 'scores_3d': scores[:n], 'labels_3d': labels[:n]}

    # 兜底：查子字典
    for v in result.values():
        if isinstance(v, dict):
            maybe = _extract_pts_bbox_from_result(v)
            if maybe is not None:
                return maybe
    return None

# --- 替换 custom_single_gpu_test ---
@torch.no_grad()
def custom_single_gpu_test(model, data_loader, show=False, out_dir=None, show_score_thr=0.3):
    model.eval()

    # （如需在外部记录 SC/SSC，可另行返回或写日志；此处聚焦检测评测）
    dataset = data_loader.dataset
    N = len(dataset)
    det_aligned = [None] * N

    prog_bar = mmcv.ProgressBar(N)
    logger = get_root_logger()
    logger.info(parameter_count_table(model))

    for i, data in enumerate(data_loader):
        # 只保留模型需要的键，避免无关键触发 forward 报错
        data = _keep_only_allowed_keys(data)
        result = model(return_loss=False, rescale=True, **data)

        if show:
            save_occ(result.get('pred_c'), result.get('pred_f'),
                     data.get('img_metas'), out_dir,
                     data.get('visible_mask'), data.get('gt_occ'))

        # 读取 sample_idx（整数）用于与 dataset 顺序对齐
        metas = _unwrap_dc(data.get('img_metas', None))
        metas_one = metas[0] if isinstance(metas, (list, tuple)) and len(metas) > 0 else metas
        sid = metas_one.get('sample_idx', None) if isinstance(metas_one, dict) else None

        # 统一抽取 pts_bbox 三件套（含空结果兜底）
        det = _extract_pts_bbox_from_result(result)
        if det is None:
            det = {
                'boxes_3d': LiDARInstance3DBoxes(torch.zeros((0, 9)), box_dim=9),
                'scores_3d': torch.zeros((0,), dtype=torch.float32),
                'labels_3d': torch.zeros((0,), dtype=torch.long)
            }
        entry = {'pts_bbox': det}

        if isinstance(sid, (int, np.integer)) and 0 <= int(sid) < N:
            det_aligned[int(sid)] = entry
        else:
            # 兜底：按迭代顺序填充第一个空位（极少触发）
            first_none = next((k for k in range(N) if det_aligned[k] is None), None)
            if first_none is not None:
                det_aligned[first_none] = entry

        prog_bar.update()

    # 把没填的坑补成空
    empty = {
        'pts_bbox': {
            'boxes_3d': LiDARInstance3DBoxes(torch.zeros((0, 9)), box_dim=9),
            'scores_3d': torch.zeros((0,), dtype=torch.float32),
            'labels_3d': torch.zeros((0,), dtype=torch.long)
        }
    }
    det_aligned = [e if e is not None else empty for e in det_aligned]

    # 关键：直接返回 list[dict]，长度==len(dataset)
    return det_aligned


# --- 替换 custom_multi_gpu_test ---
@torch.no_grad()
def custom_multi_gpu_test(model, data_loader, tmpdir=None, gpu_collect=False, show=False, out_dir=None):
    model.eval()

    dataset = data_loader.dataset
    N = len(dataset)

    # 本卡先收集 (index, entry)，跨卡后汇总并重排
    local_pairs = []

    rank, world_size = get_dist_info()
    if rank == 0:
        prog_bar = mmcv.ProgressBar(N)

    time.sleep(2)
    logger = get_root_logger()
    logger.info(parameter_count_table(model))

    for i, data in enumerate(data_loader):
        data = _keep_only_allowed_keys(data)
        result = model(return_loss=False, rescale=True, **data)

        if show:
            save_occ(result.get('pred_c'), result.get('pred_f'),
                     data.get('img_metas'), out_dir, gt_occ=data.get('gt_occ'))

        metas = _unwrap_dc(data.get('img_metas', None))
        metas_one = metas[0] if isinstance(metas, (list, tuple)) and len(metas) > 0 else metas
        sid = metas_one.get('sample_idx', None) if isinstance(metas_one, dict) else None

        det = _extract_pts_bbox_from_result(result)
        if det is None:
            det = {
                'boxes_3d': LiDARInstance3DBoxes(torch.zeros((0, 9)), box_dim=9),
                'scores_3d': torch.zeros((0,), dtype=torch.float32),
                'labels_3d': torch.zeros((0,), dtype=torch.long)
            }
        entry = {'pts_bbox': det}

        if isinstance(sid, (int, np.integer)) and 0 <= int(sid) < N:
            local_pairs.append((int(sid), entry))

        if rank == 0:
            prog_bar.update(world_size)

    # ---------- 跨卡聚合 ----------
    pairs_all = collect_results_cpu(local_pairs, N, tmpdir, type='list')

    # 只在 rank0 返回最终 list，其它 rank 返回 None（符合 mmcv 习惯）
    if rank == 0:
        det_aligned = [None] * N
        for sid, entry in pairs_all:
            if isinstance(sid, (int, np.integer)) and 0 <= int(sid) < N:
                det_aligned[int(sid)] = entry
        empty = {
            'pts_bbox': {
                'boxes_3d': LiDARInstance3DBoxes(torch.zeros((0, 9)), box_dim=9),
                'scores_3d': torch.zeros((0,), dtype=torch.float32),
                'labels_3d': torch.zeros((0,), dtype=torch.long)
            }
        }
        det_aligned = [e if e is not None else empty for e in det_aligned]
        return det_aligned
    else:
        return None


def collect_results_cpu(result_part, size, tmpdir=None, type='list'):
    """把各进程结果收集到 rank0。"""
    rank, world_size = get_dist_info()

    if tmpdir is None:
        MAX_LEN = 512
        dir_tensor = torch.full((MAX_LEN,), 32, dtype=torch.uint8, device='cuda')
        if rank == 0:
            mmcv.mkdir_or_exist('.dist_test')
            tmpdir = tempfile.mkdtemp(dir='.dist_test')
            tmpdir = torch.tensor(bytearray(tmpdir.encode()), dtype=torch.uint8, device='cuda')
            dir_tensor[:len(tmpdir)] = tmpdir
        dist.broadcast(dir_tensor, 0)
        tmpdir = dir_tensor.cpu().numpy().tobytes().decode().rstrip()
    else:
        mmcv.mkdir_or_exist(tmpdir)

    # 写各自分片
    mmcv.dump(result_part, osp.join(tmpdir, f'part_{rank}.pkl'))
    dist.barrier()

    if rank == 0:
        part_list = []
        for i in range(world_size):
            part_file = osp.join(tmpdir, f'part_{i}.pkl')
            part_list.append(mmcv.load(part_file))

        if type == 'list':
            ordered_results = []
            for res in part_list:
                ordered_results.extend(list(res))
            # 若是 bbox_results（含 'pts_bbox' 键），不强行裁剪长度
            if len(ordered_results) > 0 and isinstance(ordered_results[0], dict) and 'pts_bbox' in ordered_results[0]:
                pass
            else:
                ordered_results = ordered_results[:size]
        else:
            raise NotImplementedError

        shutil.rmtree(tmpdir)

    dist.barrier()

    if rank != 0:
        return None

    return ordered_results
