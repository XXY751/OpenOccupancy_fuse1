import os
import numpy as np
import torch

from mmcv.parallel import DataContainer as DC
from mmdet.datasets import DATASETS
from mmdet3d.datasets import NuScenesDataset
from mmdet3d.core.bbox import LiDARInstance3DBoxes
import os, json, math
import numpy as np
import torch
from mmdet3d.core.bbox import (BaseInstance3DBoxes, LiDARInstance3DBoxes, CameraInstance3DBoxes)


def _unwrap_dc(x):
    return x.data if isinstance(x, DC) or hasattr(x, 'data') else x


def _as_lidar_boxes(boxes):
    boxes = _unwrap_dc(boxes)
    if boxes is None:
        return None
    if isinstance(boxes, LiDARInstance3DBoxes):
        return boxes
    if isinstance(boxes, (torch.Tensor, np.ndarray)):
        if isinstance(boxes, np.ndarray):
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
        boxes = boxes.reshape(-1, boxes.shape[-1])
        assert boxes.shape[-1] >= 7, f'Expect last dim >=7, got {boxes.shape}'
        return LiDARInstance3DBoxes(boxes[:, :7].contiguous(), box_dim=7)
    return boxes


def _pick_gt(results):
    gt_b = results.get('gt_bboxes_3d', None)
    gt_l = results.get('gt_labels_3d', None)
    if gt_b is None or gt_l is None:
        ann = results.get('ann_info', {}) or {}
        if gt_b is None:
            gt_b = ann.get('gt_bboxes_3d', None)
        if gt_l is None:
            gt_l = ann.get('gt_labels_3d', None)
    gt_b = _as_lidar_boxes(gt_b)
    gt_l = _unwrap_dc(gt_l)
    return gt_b, gt_l


def _wrap_gt_into_results(results, gt_b, gt_l):

    results['gt_bboxes_3d'] = DC(gt_b, cpu_only=True)
    results['gt_labels_3d'] = DC(
        gt_l if isinstance(gt_l, torch.Tensor)
        else torch.as_tensor(gt_l, dtype=torch.long)
    )

    ann = results.get('ann_info', {}) or {}
    ann['gt_bboxes_3d'] = gt_b
    ann['gt_labels_3d'] = gt_l if isinstance(gt_l, torch.Tensor) else torch.as_tensor(gt_l, dtype=torch.long)
    results['ann_info'] = ann
    return results


def _sanitize_boxes_anywhere(obj):

    if isinstance(obj, DC):
        return obj  # 已经安全

    if isinstance(obj, LiDARInstance3DBoxes):
        return DC(obj, cpu_only=True)

    if isinstance(obj, dict):
        return {k: _sanitize_boxes_anywhere(v) for k, v in obj.items()}

    if isinstance(obj, (list, tuple)):
        new_list = [_sanitize_boxes_anywhere(v) for v in obj]
        return type(obj)(new_list)

    return obj


@DATASETS.register_module()
class NuscOCCDataset(NuScenesDataset):
    def __init__(self, occ_size, pc_range, occ_root, **kwargs):
        super().__init__(**kwargs)
        self.data_infos = list(sorted(self.data_infos, key=lambda e: e['timestamp']))
        self.data_infos = self.data_infos[:: self.load_interval]
        self.occ_size = occ_size
        self.pc_range = pc_range
        self.occ_root = occ_root
        self._set_group_flag()

    def __getitem__(self, idx):
        if self.test_mode:
            data = self.prepare_test_data(idx)
        else:
            original_idx = idx
            for _ in range(10):
                data = self.prepare_train_data(idx)
                if data is not None:
                    break
                idx = self._rand_another(idx)
            else:
                data = self.prepare_train_data(original_idx)

            if data is None:
                # fallback
                input_dict = self.get_data_info(original_idx)
                self.pre_pipeline(input_dict)
                data = self.pipeline(input_dict)
                empty_boxes = LiDARInstance3DBoxes(torch.zeros((0, 7), dtype=torch.float32), box_dim=7)
                empty_labels = torch.zeros((0,), dtype=torch.long)
                data = _wrap_gt_into_results(data, empty_boxes, empty_labels)

        # ⭐ 最后一步强制包装顶层 GT
        gt_b, gt_l = _pick_gt(data)
        if gt_b is None:
            gt_b = LiDARInstance3DBoxes(torch.zeros((0, 7), dtype=torch.float32), box_dim=7)
            gt_l = torch.zeros((0,), dtype=torch.long)
        data = _wrap_gt_into_results(data, gt_b, gt_l)

        # ⭐ 终极保险：递归把任意位置的裸 LiDARInstance3DBoxes 都包成 DataContainer(cpu_only=True)
        data = _sanitize_boxes_anywhere(data)
        # b = data['gt_bboxes_3d']; b = b.data if isinstance(b, DC) else b
        # print('[DBG] num_boxes =', [len(bb) for bb in (b if isinstance(b, (list,tuple)) else [b])])

        return data

    def prepare_train_data(self, index):
        input_dict = self.get_data_info(index)
        if input_dict is None:
            return None
        self.pre_pipeline(input_dict)
        results = self.pipeline(input_dict)

        gt_b, gt_l = _pick_gt(results)
        if gt_b is None or gt_l is None:
            gt_b = LiDARInstance3DBoxes(torch.zeros((0, 7), dtype=torch.float32), box_dim=7)
            gt_l = torch.zeros((0,), dtype=torch.long)
        results = _wrap_gt_into_results(results, gt_b, gt_l)

        return results

    def prepare_test_data(self, index):
        input_dict = self.get_data_info(index)
        if input_dict is None:
            return None
        self.pre_pipeline(input_dict)
        results = self.pipeline(input_dict)

        gt_b, gt_l = _pick_gt(results)
        if gt_b is None:
            gt_b = LiDARInstance3DBoxes(torch.zeros((0, 7), dtype=torch.float32), box_dim=7)
            gt_l = torch.zeros((0,), dtype=torch.long)
        results = _wrap_gt_into_results(results, gt_b, gt_l)

        return results

    def get_data_info(self, index):
        info = self.data_infos[index]
        input_dict = dict(
            sample_idx=info['token'],
            pts_filename=info['lidar_path'],
            sweeps=info['sweeps'],
            lidar2ego_translation=info['lidar2ego_translation'],
            lidar2ego_rotation=info['lidar2ego_rotation'],
            ego2global_translation=info['ego2global_translation'],
            ego2global_rotation=info['ego2global_rotation'],
            prev_idx=info['prev'],
            next_idx=info['next'],
            scene_token=info['scene_token'],
            can_bus=info['can_bus'],
            timestamp=info['timestamp'] / 1e6,
            occ_size=np.array(self.occ_size),
            pc_range=np.array(self.pc_range),
            lidar_token=info['lidar_token'],
            lidarseg=info['lidarseg'],
            curr=info,
        )

        if self.modality.get('use_camera', False):
            image_paths, lidar2img_rts, lidar2cam_rts, cam_intrinsics = [], [], [], []
            lidar2cam_dic = {}
            for cam_type, cam_info in info['cams'].items():
                image_paths.append(cam_info['data_path'])

                lidar2cam_r = np.linalg.inv(cam_info['sensor2lidar_rotation'])
                lidar2cam_t = cam_info['sensor2lidar_translation'] @ lidar2cam_r.T
                lidar2cam_rt = np.eye(4)
                lidar2cam_rt[:3, :3] = lidar2cam_r.T
                lidar2cam_rt[3, :3] = -lidar2cam_t

                intrinsic = cam_info['cam_intrinsic']
                viewpad = np.eye(4)
                viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
                lidar2img_rt = (viewpad @ lidar2cam_rt.T)

                cam_intrinsics.append(viewpad)
                lidar2img_rts.append(lidar2img_rt)
                lidar2cam_rts.append(lidar2cam_rt.T)
                lidar2cam_dic[cam_type] = lidar2cam_rt.T

            input_dict.update(
                dict(
                    img_filename=image_paths,
                    lidar2img=lidar2img_rts,
                    cam_intrinsic=cam_intrinsics,
                    lidar2cam=lidar2cam_rts,
                    lidar2cam_dic=lidar2cam_dic,
                )
            )

        annos = self.get_ann_info(index)
        input_dict['ann_info'] = annos

        if self.modality.get('use_lidar', False):
            input_dict['pts_filename'] = input_dict['pts_filename'].replace(
                './data/nuscenes/', self.data_root
            )
            for sw in input_dict['sweeps']:
                sw['data_path'] = sw['data_path'].replace(
                    './data/nuscenes/', self.data_root
                )
        return input_dict
    
    def evaluate(self,
                 results,
                 metric='bbox',
                 logger=None,
                 jsonfile_prefix=None,
                 result_names=['pts_bbox'],
                 show=False,
                 out_dir=None,
                 pipeline=None):
        # ---------- 0) 统一输入结构 ----------
        if isinstance(results, dict):
            det_results = results.get('bbox_results', [])
        else:
            det_results = results
        if not isinstance(det_results, (list, tuple)):
            det_results = []
        det_results = list(det_results)

        # ---------- 1) 数据集必需信息 ----------
        # tokens 与 results 的一一对齐（长度必须一致）
        tokens = [info.get('token', '') for info in getattr(self, 'data_infos', [])]
        N_ds = len(tokens)
        if len(det_results) != N_ds:
            # 尝试裁剪/补齐（保守做法）
            if len(det_results) > N_ds:
                det_results = det_results[:N_ds]
            else:
                pad_empty = N_ds - len(det_results)
                det_results += [{} for _ in range(pad_empty)]

        # box_type 兜底
        box_type = getattr(self, 'box_type_3d', None) or 'LiDAR'
        try:
            setattr(self, 'box_type_3d', box_type)
        except Exception:
            pass
        box_type = str(box_type).lower()

        # 类别表（用于 label->name）
        classes = getattr(self, 'CLASSES', None)
        if classes is None:
            classes = tuple(getattr(self, 'classes', ()))
        classes = tuple(classes) if classes is not None else ()
        num_classes = len(classes)

        # ---------- 2) 工具函数 ----------
        def _as_instance_boxes(x):
            """统一成 *Instance3DBoxes（CPU, float32，7或9维）。"""
            if x is None:
                tensor = torch.zeros((0, 7), dtype=torch.float32)
            elif isinstance(x, BaseInstance3DBoxes):
                t = x.tensor.detach().cpu().to(torch.float32)
                last = int(t.size(-1))
                if last >= 9: t = t[:, :9].contiguous()
                elif last < 7:
                    pad = torch.zeros((t.shape[0], 7 - last), dtype=torch.float32)
                    t = torch.cat([t, pad], dim=1)
                tensor = t
            elif torch.is_tensor(x):
                t = x.detach().cpu().to(torch.float32).reshape(-1, x.shape[-1])
                last = int(t.size(-1))
                if last >= 9: tensor = t[:, :9].contiguous()
                elif last >= 7: tensor = t[:, :7].contiguous()
                else:
                    pad = torch.zeros((t.shape[0], 7 - last), dtype=torch.float32)
                    tensor = torch.cat([t, pad], dim=1)
            elif isinstance(x, np.ndarray):
                arr = x.astype(np.float32).reshape(-1, x.shape[-1])
                last = arr.shape[-1]
                if last >= 9: arr = arr[:, :9]
                elif last < 7:
                    pad = np.zeros((arr.shape[0], 7 - last), dtype=np.float32)
                    arr = np.concatenate([arr, pad], axis=1)
                tensor = torch.from_numpy(arr)
            elif isinstance(x, (list, tuple)):
                arr = np.array(x, dtype=np.float32).reshape(-1, 7)
                tensor = torch.from_numpy(arr)
            else:
                tensor = torch.zeros((0, 7), dtype=torch.float32)

            if box_type == 'camera':
                return CameraInstance3DBoxes(tensor)
            else:
                return LiDARInstance3DBoxes(tensor)

        def _as_scores(x, n):
            if x is None:
                return torch.zeros((n,), dtype=torch.float32)
            if torch.is_tensor(x):
                s = x.detach().cpu().to(torch.float32).view(-1)
            else:
                s = torch.as_tensor(x, dtype=torch.float32).view(-1)
            if s.numel() != n:
                s = torch.zeros((n,), dtype=torch.float32)
            return s

        def _as_labels(x, n):
            if x is None:
                return torch.zeros((n,), dtype=torch.long)
            if torch.is_tensor(x):
                l = x.detach().cpu().to(torch.long).view(-1)
            else:
                l = torch.as_tensor(x, dtype=torch.long).view(-1)
            if l.numel() != n:
                l = torch.zeros((n,), dtype=torch.long)
            return l

        def _finite_rows_mask(t: torch.Tensor) -> torch.Tensor:
            if t.numel() == 0:
                return torch.ones((0,), dtype=torch.bool)
            return torch.isfinite(t).all(dim=1)

        # yaw(z) -> quaternion [w, x, y, z]
        def _yaw_to_quat(yaw: float):
            half = yaw * 0.5
            return [math.cos(half), 0.0, 0.0, math.sin(half)]

        # ---------- 3) 内存侧：归一化+逐框净化 ----------
        norm = []  # list of {'boxes_3d','scores_3d','labels_3d'}
        for res in det_results:
            if not isinstance(res, dict):
                res = {}
            pb = res.get('pts_bbox', {})
            if not isinstance(pb, dict):
                pb = {}

            boxes = _as_instance_boxes(pb.get('boxes_3d', None))
            N = int(boxes.tensor.shape[0])
            scores = _as_scores(pb.get('scores_3d', None), N)
            labels = _as_labels(pb.get('labels_3d', None), N)

            mask = torch.ones((N,), dtype=torch.bool)
            # 数值合法
            mask &= _finite_rows_mask(boxes.tensor)
            mask &= torch.isfinite(scores)
            # 尺寸 > 0
            if N > 0:
                dx, dy, dz = boxes.tensor[:, 3], boxes.tensor[:, 4], boxes.tensor[:, 5]
                mask &= (dx > 0) & (dy > 0) & (dz > 0)
            # 分数非负
            mask &= (scores >= 0)
            # label 合法 & 类名非空
            if num_classes > 0 and N > 0:
                mask &= (labels >= 0) & (labels < num_classes)
                labs = labels.cpu().numpy()
                name_ok = []
                for li in labs:
                    ok = 0 <= int(li) < num_classes and isinstance(classes[int(li)], str) and len(classes[int(li)]) > 0
                    name_ok.append(ok)
                mask &= torch.as_tensor(name_ok, dtype=torch.bool)

            if N > 0:
                keep = mask.nonzero(as_tuple=False).view(-1)
                if keep.numel() > 0:
                    boxes = type(boxes)(boxes.tensor[keep], box_dim=boxes.box_dim)
                    scores = scores[keep]
                    labels = labels[keep]
                else:
                    boxes = type(boxes)(torch.zeros((0, boxes.tensor.shape[-1]), dtype=torch.float32), box_dim=boxes.box_dim)
                    scores = torch.zeros((0,), dtype=torch.float32)
                    labels = torch.zeros((0,), dtype=torch.long)

            norm.append(dict(boxes_3d=boxes, scores_3d=scores, labels_3d=labels))

        # ---------- 4) 强制重写 JSON（不走 format_results） ----------
        if jsonfile_prefix is None:
            # 跟 mmdet3d 一样，写到一个临时目录
            tmp_dir = os.path.join(self.data_root if hasattr(self, 'data_root') else '.', 'tmp_nusc_eval')
            os.makedirs(tmp_dir, exist_ok=True)
            out_dir = tmp_dir
        else:
            out_dir = jsonfile_prefix
            os.makedirs(out_dir, exist_ok=True)

        json_path = os.path.join(out_dir, 'results_nusc.json')

        # 组织成 NuScenes 官方格式
        results_obj = {}
        for i, tkn in enumerate(tokens):
            entry = norm[i]
            boxes_t = entry['boxes_3d'].tensor.cpu().numpy().astype(np.float32)  # (M, 7|9)
            scores_t = entry['scores_3d'].cpu().numpy().astype(np.float32)
            labels_t = entry['labels_3d'].cpu().numpy().astype(np.int64)

            items = []
            for k in range(boxes_t.shape[0]):
                x, y, z, dx, dy, dz, yaw = float(boxes_t[k, 0]), float(boxes_t[k, 1]), float(boxes_t[k, 2]), \
                                           float(boxes_t[k, 3]), float(boxes_t[k, 4]), float(boxes_t[k, 5]), \
                                           float(boxes_t[k, 6])
                # 速度（可选）
                vx = float(boxes_t[k, 7]) if boxes_t.shape[1] >= 8 else 0.0
                vy = float(boxes_t[k, 8]) if boxes_t.shape[1] >= 9 else 0.0
                sc = float(scores_t[k])
                lb = int(labels_t[k])

                # 再守一次防线（极端情况下）
                if not (0 <= lb < num_classes):
                    continue
                name = classes[lb]
                if not (isinstance(name, str) and len(name) > 0):
                    continue

                item = dict(
                    sample_token=tkn,
                    translation=[x, y, z],
                    size=[dx, dy, dz],
                    rotation=_yaw_to_quat(yaw),
                    velocity=[vx, vy],
                    detection_name=name,
                    detection_score=sc,
                    attribute_name=''  # 可留空，评测会忽略属性
                )
                # 检查数值有限
                if not (np.isfinite(item['translation']).all() and
                        np.isfinite(item['size']).all() and
                        np.isfinite(item['rotation']).all() and
                        np.isfinite(item['velocity']).all() and
                        np.isfinite(item['detection_score'])):
                    continue
                items.append(item)

            results_obj[tkn] = items  # 合法则为 list；无框则是空列表 []

        payload = dict(meta=dict(
            use_lidar=True, use_camera=True, use_radar=False, use_map=False, use_external=False
        ), results=results_obj)

        with open(json_path, 'w') as f:
            json.dump(payload, f)

        # ---------- 5) 文件级最终校验与清洗（确保没有 null） ----------
        with open(json_path, 'r') as f:
            data = json.load(f)
        fixed = False
        for tkn, items in list(data.get('results', {}).items()):
            if not isinstance(items, list):
                data['results'][tkn] = []
                fixed = True
                continue
            new_items = []
            for it in items:
                if not isinstance(it, dict):
                    fixed = True
                    continue
                name = it.get('detection_name', None)
                if not (isinstance(name, str) and len(name) > 0 and (num_classes == 0 or name in classes)):
                    fixed = True
                    continue
                # 基础键检查
                if not (isinstance(it.get('translation', None), list) and len(it['translation']) == 3):
                    fixed = True; continue
                if not (isinstance(it.get('size', None), list) and len(it['size']) == 3):
                    fixed = True; continue
                if not (isinstance(it.get('rotation', None), list) and len(it['rotation']) == 4):
                    fixed = True; continue
                if not isinstance(it.get('detection_score', None), (int, float)):
                    fixed = True; continue
                # 有限检查
                try:
                    if not (np.isfinite(it['translation']).all() and
                            np.isfinite(it['size']).all() and
                            np.isfinite(it['rotation']).all() and
                            np.isfinite(it['detection_score'])):
                        fixed = True; continue
                except Exception:
                    fixed = True; continue
                new_items.append(it)
            if len(new_items) != len(items):
                data['results'][tkn] = new_items
                fixed = True
        if fixed:
            with open(json_path, 'w') as f:
                json.dump(data, f)


        results_dict = self._evaluate_single(json_path)


        if logger is not None and hasattr(logger, 'info'):
            try:
                logger.info(f'[NuScenes] written & sanitized json: {json_path}')
            except Exception:
                pass

        if show:

            vis_results = []
            for e in norm:
                vis_results.append({'pts_bbox': {
                    'boxes_3d': e['boxes_3d'],
                    'scores_3d': e['scores_3d'],
                    'labels_3d': e['labels_3d'],
                }})
            self.show(vis_results, out_dir, pipeline=pipeline)

        return results_dict
