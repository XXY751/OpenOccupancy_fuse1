# -*- coding: utf-8 -*-
"""
OccEvalHook / OccDistEvalHook
- 保留 mAP 评测
- 评测前“柔性” NuScenes 对齐校验（只告警）
- 评测前**强制修正检测结果类型**：将 None 改为空结构，将 ndarray/tensor/list 强制转为 *Instance3DBoxes
- 若 dataset.box_type_3d 缺失或为 None，强制设为 'LiDAR'（避免 "Invalid box type: None"）
- 解决 metric 重复传参；自动净化 eval_kwargs（只传 dataset.evaluate() 识别的参数）
- 从 eval_res 中稳定抽 key 供 save_best 使用
"""

import os.path as osp
import warnings
import inspect
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.modules.batchnorm import _BatchNorm
from mmcv.runner import EvalHook as BaseEvalHook
from mmcv.runner import DistEvalHook as BaseDistEvalHook
from mmdet3d.core.bbox import (BaseInstance3DBoxes, LiDARInstance3DBoxes,
                               CameraInstance3DBoxes)


# ================= 基础工具 =================
def _normalize_eval_kwargs(eval_kwargs: dict):
    eval_kwargs = dict(eval_kwargs) if eval_kwargs is not None else {}
    if 'metrics' in eval_kwargs and 'metric' not in eval_kwargs:
        eval_kwargs['metric'] = eval_kwargs.pop('metrics')
    for k in list(eval_kwargs.keys()):
        if eval_kwargs[k] is None:
            eval_kwargs.pop(k)
    blacklist = {
        'save_best', 'rule', 'key_indicator', 'greater_keys', 'less_keys',
        'interval', 'tmpdir', 'gpu_collect', 'by_epoch', 'start', 'dynamic_intervals',
        'priority', 'initial', 'test_fn', 'broadcast_bn_buffer',
        'pipeline', 'out_dir', 'out_items', 'show', 'show_score_thr',
        'disable_bbox_eval',
    }
    for k in list(eval_kwargs.keys()):
        if k in blacklist:
            eval_kwargs.pop(k, None)
    return eval_kwargs


def _filter_kwargs_for_func(func, kwargs: dict, extra_logger=None):
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return dict(kwargs), None
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    allowed = set(params.keys())
    if has_var_kw:
        return dict(kwargs), extra_logger
    filtered = {k: v for k, v in kwargs.items() if k in allowed}
    logger_to_use = extra_logger if ('logger' in allowed) else None
    return filtered, logger_to_use


def _safe_dataset_evaluate(dataset, results, runner_logger, eval_kwargs: dict):
    kwargs = _normalize_eval_kwargs(eval_kwargs)
    metric = kwargs.pop('metric', None)

    eval_func = getattr(dataset, 'evaluate')
    filtered_kwargs, logger_to_use = _filter_kwargs_for_func(eval_func, kwargs, extra_logger=runner_logger)

    def call_with(metric_arg: bool):
        if metric_arg and metric is not None:
            sig = inspect.signature(eval_func)
            can_pass_metric = ('metric' in sig.parameters) or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            if can_pass_metric:
                if logger_to_use is not None:
                    return eval_func(results, metric=metric, logger=logger_to_use, **filtered_kwargs)
                else:
                    return eval_func(results, metric=metric, **filtered_kwargs)
        if logger_to_use is not None:
            return eval_func(results, logger=logger_to_use, **filtered_kwargs)
        else:
            return eval_func(results, **filtered_kwargs)

    try:
        return call_with(metric_arg=True)
    except TypeError as e:
        msg = str(e)
        if 'multiple values for keyword argument' in msg and 'metric' in msg:
            return call_with(metric_arg=False)
        try:
            return call_with(metric_arg=False)
        except Exception:
            raise


def _choose_key_and_score(eval_res: dict, prefer_key: str = None):
    def _is_num(x):
        return isinstance(x, (int, float)) and not (x != x)
    if not isinstance(eval_res, dict):
        return None, None
    if prefer_key is not None and prefer_key in eval_res and _is_num(eval_res[prefer_key]):
        return prefer_key, float(eval_res[prefer_key])
    prefer_list = ['bbox_mAP', 'mAP', 'NDS', 'mIoU', 'miou', 'SC_non-empty', 'SSC_mean']
    for k in prefer_list:
        if k in eval_res and _is_num(eval_res[k]):
            return k, float(eval_res[k])
    for k, v in eval_res.items():
        if _is_num(v):
            return k, float(v)
    return None, None


# ================= NuScenes 柔性对齐告警 =================
def _get_dataset_tokens(dataset):
    tokens = []
    di = getattr(dataset, 'data_infos', None)
    if isinstance(di, (list, tuple)) and len(di) > 0 and isinstance(di[0], dict) and 'token' in di[0]:
        return [info['token'] for info in di]
    if hasattr(dataset, 'get_data_info'):
        for i in range(len(dataset)):
            info = dataset.get_data_info(i)
            tok = info.get('token', None) if isinstance(info, dict) else None
            tokens.append(tok)
        return tokens
    return tokens


def _extract_result_tokens_if_any(results):
    res_tokens = []
    if not isinstance(results, (list, tuple)):
        return res_tokens
    for r in results:
        tok = None
        if isinstance(r, dict):
            tok = r.get('token', r.get('sample_token', None))
        res_tokens.append(tok)
    return res_tokens


def _soft_check_nuscenes_alignment(dataset, results):
    n_ds = len(dataset)
    if isinstance(results, (list, tuple)):
        n_rs = len(results)
        if n_ds != n_rs:
            warnings.warn(
                f'[NuScenes] results 数量({n_rs})与数据集样本数({n_ds})不一致。'
                f'请检查 val/test dataloader: shuffle=False, drop_last=False；以及多卡收集逻辑。',
                UserWarning
            )
        ds_tokens = _get_dataset_tokens(dataset)
        res_tokens = _extract_result_tokens_if_any(results)
        if ds_tokens and all(t is not None for t in ds_tokens) and res_tokens and any(t is not None for t in res_tokens):
            ds_set = set(ds_tokens)
            rs_set = set([t for t in res_tokens if t is not None])
            if ds_set != rs_set:
                only_in_ds = list(ds_set - rs_set)[:10]
                only_in_rs = list(rs_set - ds_set)[:10]
                warnings.warn(
                    '[NuScenes] split 的 samples 与预测结果的 samples 可能不匹配：\n'
                    f'  - dataset 独有 token 样例(≤10): {only_in_ds}\n'
                    f'  - results 独有 token 样例(≤10): {only_in_rs}\n'
                    '请核对 ann_file(split) 与预测输出一致性；并确认测试脚本未过滤/重复样本。',
                    UserWarning
                )
    else:
        warnings.warn(
            '[NuScenes] results 不是 list/tuple（可能只写JSON到磁盘）。'
            '跳过长度与token检查，直接进入 dataset.evaluate()。如仍报错，请检查 custom_single/multi_gpu_test。',
            UserWarning
        )


# ================= 检测结果：类型强制修正 =================
def _ensure_dataset_box_type(dataset):
    """若 dataset.box_type_3d 缺失/为 None，强制设为 'LiDAR'。"""
    bt = getattr(dataset, 'box_type_3d', None)
    if bt is None:
        warnings.warn("[NuScenes] dataset.box_type_3d 为空，强制设置为 'LiDAR'。", UserWarning)
        setattr(dataset, 'box_type_3d', 'LiDAR')
    return str(getattr(dataset, 'box_type_3d', 'LiDAR'))


def _as_instance_boxes(x, box_type='LiDAR'):
    """把 ndarray/tensor/list/None 统一转为 *Instance3DBoxes；保持 Nx7；None→0框。"""
    if x is None:
        tensor = torch.zeros((0, 7), dtype=torch.float32)
    elif isinstance(x, BaseInstance3DBoxes):
        return x
    elif isinstance(x, np.ndarray):
        arr = x.astype(np.float32)
        arr = arr.reshape(-1, arr.shape[-1])
        if arr.shape[-1] >= 7:
            arr = arr[:, :7]
        elif arr.shape[-1] < 7:
            pad = np.zeros((arr.shape[0], 7 - arr.shape[-1]), dtype=np.float32)
            arr = np.concatenate([arr, pad], axis=1)
        tensor = torch.from_numpy(arr)
    elif torch.is_tensor(x):
        t = x.to(torch.float32).reshape(-1, x.shape[-1])
        if t.shape[-1] >= 7:
            tensor = t[:, :7]
        else:
            pad = torch.zeros((t.shape[0], 7 - t.shape[-1]), dtype=torch.float32, device=t.device)
            tensor = torch.cat([t, pad], dim=1)
    elif isinstance(x, (list, tuple)):
        arr = np.array(x, dtype=np.float32).reshape(-1, 7)
        tensor = torch.from_numpy(arr)
    else:
        # 不认识的类型，退化为空
        tensor = torch.zeros((0, 7), dtype=torch.float32)

    if str(box_type).lower() == 'camera':
        return CameraInstance3DBoxes(tensor)
    else:
        return LiDARInstance3DBoxes(tensor)
# 位于 projects/occ_plugin/core/evaluation/eval_hooks.py 文件

def _sanitize_detection_results(results, dataset):
    """
    把 pts_bbox 的 None 或 ndarray/tensor/list 统一转为合法的 *Instance3DBoxes，
    并补齐分数/标签。这个版本增加了更强的鲁棒性检查。
    """
    box_type = _ensure_dataset_box_type(dataset)

    if not isinstance(results, (list, tuple)):
        # 只写盘的实现：这里无法修正内存结构，评测器会从 JSON 读；确保导出那边没有 None。
        return results

    for i, r in enumerate(results):
        # 强制创建一个空的、格式正确的 pts_bbox，以防万一
        empty_pts_bbox = dict(
            boxes_3d=_as_instance_boxes(None, box_type),
            scores_3d=torch.zeros((0,), dtype=torch.float32),
            labels_3d=torch.zeros((0,), dtype=torch.long)
        )

        if not isinstance(r, dict) or 'pts_bbox' not in r or r['pts_bbox'] is None or not isinstance(r['pts_bbox'], dict):
            # 如果样本结果本身就有问题，或者没有 'pts_bbox'，直接用标准空结果替换
            results[i] = {'pts_bbox': empty_pts_bbox}
            continue

        pb = r['pts_bbox']

        # 检查核心内容是否有效
        boxes_3d = pb.get('boxes_3d', None)
        scores_3d = pb.get('scores_3d', None)
        labels_3d = pb.get('labels_3d', None)

        if boxes_3d is None:
            # 如果 boxes_3d 是 None，则整个检测结果都应视为空
            results[i]['pts_bbox'] = empty_pts_bbox
            continue
            
        # 1) 统一 boxes_3d 为 Instance3DBoxes
        boxes_3d = _as_instance_boxes(boxes_3d, box_type)

        # 2) 补齐 scores/labels，长度与 boxes 对齐
        N = int(boxes_3d.tensor.shape[0])

        if scores_3d is None:
            scores_3d = torch.zeros((N,), dtype=torch.float32)
        elif isinstance(scores_3d, np.ndarray):
            scores_3d = torch.from_numpy(scores_3d.astype(np.float32)).reshape(-1)
        elif torch.is_tensor(scores_3d):
            scores_3d = scores_3d.to(torch.float32).reshape(-1)
        else: # 对于无法识别的类型，强制置空
            scores_3d = torch.zeros((N,), dtype=torch.float32)
        
        # 如果长度不匹配，也强制置空（这是一个强力保护）
        if scores_3d.numel() != N:
            scores_3d = torch.zeros((N,), dtype=torch.float32)

        if labels_3d is None:
            labels_3d = torch.zeros((N,), dtype=torch.long)
        elif isinstance(labels_3d, np.ndarray):
            labels_3d = torch.from_numpy(labels_3d.astype(np.int64)).reshape(-1)
        elif torch.is_tensor(labels_3d):
            labels_3d = labels_3d.to(torch.long).reshape(-1)
        else: # 对于无法识别的类型，强制置空
            labels_3d = torch.zeros((N,), dtype=torch.long)
            
        # 如果长度不匹配，也强制置空
        if labels_3d.numel() != N:
            labels_3d = torch.zeros((N,), dtype=torch.long)

        results[i]['pts_bbox']['boxes_3d'] = boxes_3d
        results[i]['pts_bbox']['scores_3d'] = scores_3d
        results[i]['pts_bbox']['labels_3d'] = labels_3d

    return results

# ================= Hook 实现 =================
class OccEvalHook(BaseEvalHook):
    def __init__(self, *args, **kwargs):
        super(OccEvalHook, self).__init__(*args, **kwargs)

    def _do_evaluate(self, runner):
        if not self._should_evaluate(runner):
            return

        from projects.occ_plugin.occupancy.apis.test import custom_single_gpu_test
        results = custom_single_gpu_test(runner.model, self.dataloader, show=False)

        _soft_check_nuscenes_alignment(self.dataloader.dataset, results)
        results = _sanitize_detection_results(results, self.dataloader.dataset)

        eval_res = _safe_dataset_evaluate(self.dataloader.dataset, results, runner.logger, self.eval_kwargs)

        if isinstance(eval_res, dict):
            for k, v in eval_res.items():
                runner.log_buffer.output[k] = v
        runner.log_buffer.output['eval_iter_num'] = len(self.dataloader)

        prefer_key = getattr(self, 'key_indicator', None)
        key_name, key_score = _choose_key_and_score(eval_res, prefer_key)
        if key_name is not None and getattr(self, 'key_indicator', None) != key_name:
            self.key_indicator = key_name

        if self.save_best and key_score is not None:
            self._save_ckpt(runner, key_score)


class OccDistEvalHook(BaseDistEvalHook):
    def __init__(self, *args, **kwargs):
        super(OccDistEvalHook, self).__init__(*args, **kwargs)

    def _do_evaluate(self, runner):
        if self.broadcast_bn_buffer:
            model = runner.model
            for _, module in model.named_modules():
                if isinstance(module, _BatchNorm) and module.track_running_stats:
                    dist.broadcast(module.running_var, 0)
                    dist.broadcast(module.running_mean, 0)

        if not self._should_evaluate(runner):
            return

        tmpdir = self.tmpdir or osp.join(runner.work_dir, '.eval_hook')

        from projects.occ_plugin.occupancy.apis.test import custom_multi_gpu_test
        results = custom_multi_gpu_test(
            runner.model, self.dataloader, tmpdir=tmpdir, gpu_collect=self.gpu_collect
        )

        if runner.rank == 0:
            print('\n')

            _soft_check_nuscenes_alignment(self.dataloader.dataset, results)
            results = _sanitize_detection_results(results, self.dataloader.dataset)

            eval_res = _safe_dataset_evaluate(self.dataloader.dataset, results, runner.logger, self.eval_kwargs)

            if isinstance(eval_res, dict):
                for k, v in eval_res.items():
                    runner.log_buffer.output[k] = v
            runner.log_buffer.output['eval_iter_num'] = len(self.dataloader)

            prefer_key = getattr(self, 'key_indicator', None)
            key_name, key_score = _choose_key_and_score(eval_res, prefer_key)
            if key_name is not None and getattr(self, 'key_indicator', None) != key_name:
                self.key_indicator = key_name

            if self.save_best and key_score is not None:
                self._save_ckpt(runner, key_score)
