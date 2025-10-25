# -*- coding: utf-8 -*-
import copy
import time
import numpy as np
import torch
import torch.nn.functional as F

from mmcv.runner import force_fp32
from mmcv.parallel import DataContainer as DC

from mmdet.models import DETECTORS
from mmdet3d.models.detectors import MVXTwoStageDetector
from mmdet3d.ops import Voxelization
from mmdet3d.models.builder import build_fusion_layer, build_backbone, build_neck
from mmdet3d.models import build_head
from mmdet3d.core.bbox import LiDARInstance3DBoxes, Box3DMode


def _unwrap_dc_list(x):
    if isinstance(x, DC):
        x = x.data
    if isinstance(x, (list, tuple)):
        return [t.data if isinstance(t, DC) else t for t in x]
    return x


def _as_lidar_boxes_list(lst):
    """将一批 GT 框统一为 LiDARInstance3DBoxes；优先保留 9 维（含速度），否则退回 7 维。"""
    out = []
    for b in (lst or []):
        if isinstance(b, DC):
            b = b.data
        if isinstance(b, LiDARInstance3DBoxes):
            t = b.tensor
            dim = t.size(-1)
            box_dim = 9 if dim >= 9 else 7
            out.append(LiDARInstance3DBoxes(t[..., :box_dim].contiguous(), box_dim=box_dim))
        elif isinstance(b, (np.ndarray, torch.Tensor)):
            if isinstance(b, np.ndarray):
                b = torch.as_tensor(b, dtype=torch.float32)
            b = b.reshape(-1, b.shape[-1])
            if b.numel() == 0:
                out.append(LiDARInstance3DBoxes(torch.zeros((0, 9), dtype=torch.float32), box_dim=9))
            else:
                box_dim = 9 if b.shape[-1] >= 9 else 7
                out.append(LiDARInstance3DBoxes(b[:, :box_dim].contiguous(), box_dim=box_dim))
        elif b is None:
            out.append(LiDARInstance3DBoxes(torch.zeros((0, 9), dtype=torch.float32), box_dim=9))
        else:
            out.append(LiDARInstance3DBoxes(torch.zeros((0, 9), dtype=torch.float32), box_dim=9))
    return out


def _as_long_tensor_list(lst):
    out = []
    for l in (lst or []):
        if isinstance(l, DC):
            l = l.data
        if l is None:
            out.append(torch.zeros((0,), dtype=torch.long))
            continue
        if not isinstance(l, torch.Tensor):
            l = torch.as_tensor(l, dtype=torch.long)
        else:
            l = l.to(dtype=torch.long)
        out.append(l)
    return out


@DETECTORS.register_module(force=True)
class OCCNetFusion(MVXTwoStageDetector):
    def __init__(self,
                 pts_voxel_layer=None,
                 pts_voxel_encoder=None,
                 pts_middle_encoder=None,
                 pts_fusion_layer=None,
                 img_backbone=None,
                 pts_backbone=None,
                 img_neck=None,
                 pts_neck=None,
                 pts_bbox_head=None,
                 img_roi_head=None,
                 img_rpn_head=None,
                 # occ
                 pts_pillar_layer=None,
                 occ_encoder_backbone=None,
                 occ_encoder_neck=None,
                 occ_fuser=None,
                 loss_norm=False,
                 empty_idx=0,
                 # cfg
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None,
                 init_cfg=None):
        super(OCCNetFusion, self).__init__(
            pts_voxel_layer, pts_voxel_encoder, pts_middle_encoder, pts_fusion_layer,
            img_backbone, pts_backbone, img_neck, pts_neck,
            pts_bbox_head, img_roi_head, img_rpn_head,
            train_cfg, test_cfg, pretrained, init_cfg
        )
        self.pts_pillar_layer = Voxelization(**pts_pillar_layer)
        self.occ_fuser = build_fusion_layer(occ_fuser)
        self.occ_encoder_backbone = build_backbone(occ_encoder_backbone)
        self.occ_encoder_neck = build_neck(occ_encoder_neck)
        self.loss_norm = loss_norm
        self.record_time = False
        self.empty_idx = empty_idx

    @force_fp32()
    def occ_encoder(self, x):
        x = self.occ_encoder_backbone(x)
        x = self.occ_encoder_neck(x)
        return x

    @torch.no_grad()
    @force_fp32()
    def voxelize(self, pts, mode='voxel'):
        assert mode in ['voxel', 'pillar']
        voxels, num_points, coors = [], [], []
        for pt in pts:
            if mode == 'voxel':
                res_voxels, res_coors, res_num_points = self.pts_voxel_layer(pt)
            else:
                res_voxels, res_coors, res_num_points = self.pts_pillar_layer(pt)
            voxels.append(res_voxels)
            num_points.append(res_num_points)
            coors.append(res_coors)
        voxels = torch.cat(voxels, dim=0)
        num_points = torch.cat(num_points, dim=0)
        coor_w_batch = []
        for ii, coor in enumerate(coors):
            pad_coor = F.pad(coor, (1, 0), mode='constant', value=ii)
            coor_w_batch.append(pad_coor)
        coors = torch.cat(coor_w_batch, dim=0)
        return voxels, num_points, coors

    def extract_pts_feat(self, pts):
        # voxel
        voxels, num_points, coors = self.voxelize(pts)
        voxel_features = self.pts_voxel_encoder(voxels, num_points, coors)
        batch_size = coors[-1, 0] + 1
        x = self.pts_middle_encoder(voxel_features, coors, batch_size)

        # pillar (for center features / nonzero)
        pillars, pillar_num_points, pillar_coors = self.voxelize(pts, mode='pillar')
        pillar_features = self.pts_voxel_encoder(pillars, pillar_num_points, pillar_coors)

        if getattr(self.occ_fuser, 'fuse_nonzero', False):
            pc_range = self.pts_pillar_layer.point_cloud_range
            grid_size = self.pts_pillar_layer.grid_size
            H, W, D = grid_size[0], grid_size[1], grid_size[2]
            dtype = pillar_features.dtype
            device = pillar_features.device
            xs = torch.linspace(0.5, H - 0.5, H, dtype=dtype, device=device).view(H, 1, 1).expand(H, W, D) / H
            ys = torch.linspace(0.5, W - 0.5, W, dtype=dtype, device=device).view(1, W, 1).expand(H, W, D) / W
            zs = torch.linspace(0.5, D - 0.5, D, dtype=dtype, device=device).view(1, 1, D).expand(H, W, D) / D
            zeros = torch.zeros((H, W, D), dtype=dtype, device=device)
            ref_3d = torch.stack([xs, ys, zs, zeros], dim=-1).reshape(-1, 4)
            ref_3d[..., 0:1] = ref_3d[..., 0:1] * (pc_range[3] - pc_range[0]) + pc_range[0]
            ref_3d[..., 1:2] = ref_3d[..., 1:2] * (pc_range[4] - pc_range[1]) + pc_range[1]
            ref_3d[..., 2:3] = ref_3d[..., 2:3] * (pc_range[5] - pc_range[2]) + pc_range[2]
            ref_pts = [torch.vstack([pt, ref_3d]) for pt in pts]
            refs, ref_num_points, ref_coors = self.voxelize(ref_pts, mode='pillar')
            mask = ref_num_points == 1
            pts_metas = dict(
                pillar_center=pillar_features,
                pillars=pillars,
                pillar_num_points=pillar_num_points,
                pillar_coors=pillar_coors,
                refs=refs[mask, 0].unsqueeze(1),
                ref_coors=ref_coors[mask],
                pts=pts,
            )
        else:
            pts_metas = dict(
                pillar_center=pillar_features,
                pillars=pillars,
                pillar_num_points=pillar_num_points,
                pillar_coors=pillar_coors,
                pts=pts,
            )

        return x['x'], pts_metas
    
    # ******** START: THIS IS THE FINAL CORRECTED METHOD ********
    def extract_img_feat(self, img, img_metas):
        """Extract features of images."""
        
        # 1. Handle input tensor shape
        if self.with_img_backbone and img.dim() == 5:
            B, N, C, H, W = img.shape
            img = img.view(B * N, C, H, W)
        else:
            # Fallback for cases where img might be a list or already flattened
            if isinstance(img, list):
                img = torch.stack(img, dim=0)
            if img.dim() == 5:
                B, N, C, H, W = img.shape
                img = img.view(B * N, C, H, W)
            else: # Already a 4D tensor
                B, C, H, W = img.shape
                N = self.num_cams if hasattr(self, 'num_cams') else 1
        
        # 2. Extract features
        if self.with_img_backbone and self.with_img_neck:
            x = self.img_backbone(img)
            x = self.img_neck(x)
        else:
            x = None
        
        # 3. Reshape features back to 5D
        if x is not None:
            # The neck (FPN) returns a tuple of feature maps
            x_reshaped = []
            for feat_map in x:
                # feat_map is (B*N, C, H, W)
                _bs, _c, _h, _w = feat_map.shape
                # Reshape back to (B, N, C, H, W)
                x_reshaped.append(feat_map.view(B, N, _c, _h, _w))
            # Return a tuple of 5D tensors
            x = tuple(x_reshaped)
            
        return x
    # ******** END: FINAL METHOD CORRECTION ********
    
    def extract_feat(self, pts, img, img_metas):
        img_feats = self.extract_img_feat(img[0], img_metas)
        pts_feats, pts_metas = self.extract_pts_feat(pts)
        transforms = img[1:8]

        if self.record_time:
            torch.cuda.synchronize()
            t0 = time.time()
        
        # The FPN neck returns a tuple of feature maps, we use the first one for fusion.
        bev_feats = self.occ_fuser(img_feats[0], pts_feats, pts_metas, transforms)
        self.bev_feat = bev_feats
        
        if self.record_time:
            torch.cuda.synchronize()
            t1 = time.time()
            self.time_stats['occ_fuser'].append(t1 - t0)

        voxel_feats_enc = self.occ_encoder(bev_feats)  # 3D encoder for occupancy
        if not isinstance(voxel_feats_enc, list):
            voxel_feats_enc = [voxel_feats_enc]
        
        if self.record_time:
            torch.cuda.synchronize()
            t2 = time.time()
            self.time_stats['occ_encoder'].append(t2 - t1)

        # Pass the full tuple of 5D image features
        return (voxel_feats_enc, img_feats, pts_feats)

    @force_fp32(apply_to=('voxel_feats',))
    def forward_pts_train(self,
                          voxel_feats,
                          gt_occ=None,
                          points_occ=None,
                          img_metas=None,
                          transform=None,
                          img_feats=None,
                          pts_feats=None,
                          visible_mask=None):
        outs = self.pts_bbox_head(
            voxel_feats=voxel_feats,
            points=points_occ,
            img_metas=img_metas,
            img_feats=img_feats,
            pts_feats=pts_feats,
            transform=transform,
        )
        losses = self.pts_bbox_head.loss(
            output_voxels=outs['output_voxels'],
            output_voxels_fine=outs['output_voxels_fine'],
            output_coords_fine=outs['output_coords_fine'],
            target_voxels=gt_occ,
            target_points=points_occ,
            img_metas=img_metas,
            visible_mask=visible_mask,
        )
        return losses

    def forward_test(self,
                     points=None,
                     img_metas=None,
                     img_inputs=None,
                     gt_occ=None,
                     visible_mask=None,
                     **kwargs):
        return self.simple_test(
            img_metas=img_metas,
            img=img_inputs,
            points=points,
            gt_occ=gt_occ,
            visible_mask=visible_mask,
            **kwargs)

    def simple_test(self,
                    img_metas=None,
                    img=None,
                    points=None,
                    rescale=False,
                    points_occ=None,
                    gt_occ=None,
                    visible_mask=None):
        voxel_feats, img_feats, pts_feats = self.extract_feat(
            points, img=img, img_metas=img_metas)
        transform = img[1:8] if img is not None else None
        output = self.pts_bbox_head(
            voxel_feats=voxel_feats,
            points=points_occ,
            img_metas=img_metas,
            img_feats=img_feats,
            pts_feats=pts_feats,
            transform=transform,
        )

        pred_c = output['output_voxels'][0]

        # <<< FIX: 无 GT 时跳过指标计算
        SC_metric = None
        SSC_metric = None
        SSC_occ_metric = None
        if gt_occ is not None:
            SC_metric, _ = self.evaluation_semantic(
                pred_c, gt_occ, eval_type='SC', visible_mask=visible_mask)
            SSC_metric, SSC_occ_metric = self.evaluation_semantic(
                pred_c, gt_occ, eval_type='SSC', visible_mask=visible_mask)

        pred_f = None
        SSC_metric_fine = None
        if output['output_voxels_fine'] is not None:
            if output['output_coords_fine'] is not None:
                fine_pred = output['output_voxels_fine'][0]
                fine_coord = output['output_coords_fine'][0]
                pred_f = self.empty_idx * torch.ones_like(
                    gt_occ)[:, None].repeat(1, fine_pred.shape[1], 1, 1, 1).float() if gt_occ is not None \
                    else output['output_voxels_fine'][0]  # 无 GT 时直接拿网络输出
                if gt_occ is not None:
                    pred_f[:, :, fine_coord[0], fine_coord[1], fine_coord[2]] = fine_pred.permute(1, 0)[None]
            else:
                pred_f = output['output_voxels_fine'][0]
            # <<< FIX: 细分指标同样判空 GT
            if gt_occ is not None:
                _SC_f, _ = self.evaluation_semantic(
                    pred_f, gt_occ, eval_type='SC', visible_mask=visible_mask)
                SSC_metric_fine, _ = self.evaluation_semantic(
                    pred_f, gt_occ, eval_type='SSC', visible_mask=visible_mask)
        
        det_out = {
            'boxes_3d': LiDARInstance3DBoxes(torch.zeros((0, 9), dtype=torch.float32), box_dim=9),
            'scores_3d': torch.zeros((0,), dtype=torch.float32),
            'labels_3d': torch.zeros((0,), dtype=torch.long)
        }
        if hasattr(self, 'det_bbox_head') and (self.det_bbox_head is not None):
            self._patch_centerhead_test_cfg()

            x2d = self._bev3d_to_2d(self.bev_feat)
            xlist = [x2d] if not isinstance(x2d, (list, tuple)) else x2d
            preds_dicts = self.det_bbox_head(xlist)

            if hasattr(self.det_bbox_head, 'bbox_coder') and hasattr(self.det_bbox_head.bbox_coder, 'code_size'):
                self.det_bbox_head.bbox_coder.code_size = 9

            metas_fix = []
            for m in img_metas:
                m = dict(m)
                m['box_type_3d'] = LiDARInstance3DBoxes
                m.setdefault('box_mode_3d', Box3DMode.LIDAR)
                metas_fix.append(m)

            try:
                bboxes_list = self.det_bbox_head.get_bboxes(preds_dicts, metas_fix, rescale=False)
            except TypeError:
                bboxes_list = self.det_bbox_head.get_bboxes(preds_dicts, metas_fix)

            if isinstance(bboxes_list, list) and len(bboxes_list) > 0:
                per = bboxes_list[0]
                if isinstance(per, (list, tuple)) and len(per) >= 3:
                    boxes_3d, scores_3d, labels_3d = per[0], per[1], per[2]
                elif isinstance(per, dict):
                    boxes_3d = per.get('boxes_3d', None)
                    scores_3d = per.get('scores_3d', None)
                    labels_3d = per.get('labels_3d', None)
                else:
                    boxes_3d = scores_3d = labels_3d = None

                if isinstance(boxes_3d, torch.Tensor):
                    if boxes_3d.numel() == 0:
                        boxes_3d = LiDARInstance3DBoxes(torch.zeros((0, 9), dtype=torch.float32), box_dim=9)
                    else:
                        dim = boxes_3d.shape[-1]
                        box_dim = 9 if dim >= 9 else 7
                        boxes_3d = LiDARInstance3DBoxes(boxes_3d[:, :box_dim].contiguous(), box_dim=box_dim)
                
                if boxes_3d is not None and scores_3d is not None and labels_3d is not None:
                    det_out = dict(boxes_3d=boxes_3d, scores_3d=scores_3d, labels_3d=labels_3d)

        test_output = {
            'SC_metric': SC_metric,
            'SSC_metric': SSC_metric,
            'pred_c': pred_c,
            'pred_f': pred_f,
        }
        if SSC_metric_fine is not None:
            test_output['SSC_metric_fine'] = SSC_metric_fine
        if det_out is not None:
            test_output['pts_bbox'] = det_out
        return [test_output]

    def evaluation_semantic(self, pred, gt, eval_type, visible_mask=None):
        # <<< FIX: 判空，兼容无 GT 的评估阶段
        if gt is None:
            return None, None

        _, H, W, D = gt.shape
        pred = F.interpolate(pred, size=[H, W, D], mode='trilinear', align_corners=False).contiguous()
        pred = torch.argmax(pred[0], dim=0).cpu().numpy()
        gt = gt[0].cpu().numpy().astype(np.int64)  # <<< FIX: 避免 np.int 过期

        noise_mask = gt != 255

        if eval_type == 'SC':
            gt_bin = gt.copy()
            pred_bin = pred.copy()
            gt_bin[gt_bin != self.empty_idx] = 1
            pred_bin[pred_bin != self.empty_idx] = 1
            return fast_hist(pred_bin[noise_mask], gt_bin[noise_mask], max_label=2), None

        if eval_type == 'SSC':
            hist_occ = None
            if visible_mask is not None:
                visible_mask = visible_mask[0].cpu().numpy()
                mask = noise_mask & (visible_mask != 0)
                hist_occ = fast_hist(pred[mask], gt[mask], max_label=17)
            hist = fast_hist(pred[noise_mask], gt[noise_mask], max_label=17)
            return hist, hist_occ

    def forward_dummy(self,
                      points=None,
                      img_metas=None,
                      img_inputs=None,
                      points_occ=None,
                      **kwargs):
        voxel_feats, img_feats, pts_feats = self.extract_feat(
            points, img=img_inputs, img_metas=img_metas)
        transform = img_inputs[1:8] if img_inputs is not None else None
        output = self.pts_bbox_head(
            voxel_feats=voxel_feats,
            points=points_occ,
            img_metas=img_metas,
            img_feats=img_feats,
            pts_feats=pts_feats,
            transform=transform,
        )
        return output


@DETECTORS.register_module(force=True)
class OCCNetFusionWithCenter(OCCNetFusion):
    def __init__(self,
                 det_bbox_head=None,
                 allow_no_det_label=False,
                 det_bev_reduce='max',  # 'max' or 'mean'
                 **kwargs):
        super().__init__(**kwargs)
        self.allow_no_det_label = allow_no_det_label
        self.det_bev_reduce = det_bev_reduce
        self.det_bbox_head = build_head(det_bbox_head) if det_bbox_head is not None else None

    def _patch_centerhead_test_cfg(self):
        if self.det_bbox_head is None:
            return
        cfg = getattr(self.det_bbox_head, 'test_cfg', None)
        if cfg is None:
            self.det_bbox_head.test_cfg = {}
            cfg = self.det_bbox_head.test_cfg

        num_tasks = 1
        if hasattr(self.det_bbox_head, 'class_names'):
            if isinstance(self.det_bbox_head.class_names, (list, tuple)):
                num_tasks = len(self.det_bbox_head.class_names) or 1

        cfg.setdefault('post_center_limit_range', getattr(self, 'point_cloud_range', None))
        cfg.setdefault('max_per_img', 500)
        cfg.setdefault('score_threshold', 0.1)
        cfg.setdefault('nms_type', 'circle')
        cfg.setdefault('nms_thr', 0.7)
        cfg.setdefault('out_size_factor', getattr(self, 'out_size_factor', 8))
        cfg.setdefault('voxel_size', getattr(self, 'voxel_size', [0.1, 0.1, 0.1]))
        cfg.setdefault('pc_range', getattr(self, 'point_cloud_range', [-51.2, -51.2, -5, 51.2, 51.2, 3.0]))
        cfg.setdefault('pre_max_size', 1000)
        cfg.setdefault('post_max_size', 500)
        if 'min_radius' not in cfg:
            cfg['min_radius'] = [2] * num_tasks
        elif not isinstance(cfg['min_radius'], (list, tuple)):
            cfg['min_radius'] = [cfg['min_radius']] * num_tasks

    def _normalize_det_losses(self, det_losses: dict):
        out = {}
        if 'loss_heatmap' in det_losses:
            out['loss_center_heatmap'] = det_losses['loss_heatmap']
        if 'loss_bbox' in det_losses:
            out['loss_center_reg'] = det_losses['loss_bbox']
        if 'loss_vel' in det_losses:
            out['loss_center_vel'] = det_losses['loss_vel']
        total = None
        for v in det_losses.values():
            if torch.is_tensor(v):
                total = v if total is None else (total + v)
        if total is not None:
            out['loss_det_total'] = total
        return out

    def _bev3d_to_2d(self, x5d: torch.Tensor) -> torch.Tensor:
        if x5d is None:
            return None
        if x5d.dim() == 4:
            return x5d
        if x5d.dim() != 5:
            raise RuntimeError(f'Unexpected bev_feat dim {x5d.dim()}, expect 4 or 5.')
        if self.det_bev_reduce == 'mean':
            return x5d.mean(dim=-1)
        return torch.amax(x5d, dim=-1)

    def _maybe_det_loss(self, img_metas, gt_bboxes_3d, gt_labels_3d):
        if self.det_bbox_head is None:
            return {}

        gt_b_list = _as_lidar_boxes_list(_unwrap_dc_list(gt_bboxes_3d))
        gt_l_list = _as_long_tensor_list(_unwrap_dc_list(gt_labels_3d))

        x = self.bev_feat
        if x is None:
            if self.allow_no_det_label:
                try:
                    dev = next(self.det_bbox_head.parameters()).device
                except StopIteration:
                    dev = "cpu"
                zero = torch.zeros([], dtype=torch.float32, device=dev)
                return {"loss_det_dummy": zero}
            raise RuntimeError("BEV feature is None.")

        x2d = self._bev3d_to_2d(x)

        def _sum_all_tensors(obj):
            s = None
            if torch.is_tensor(obj):
                s = obj.sum()
            elif isinstance(obj, dict):
                for v in obj.values():
                    sv = _sum_all_tensors(v)
                    if sv is not None:
                        s = sv if s is None else s + sv
            elif isinstance(obj, (list, tuple)):
                for v in obj:
                    sv = _sum_all_tensors(v)
                    if sv is not None:
                        s = sv if s is None else s + sv
            return s

        try:
            preds_dicts = self.det_bbox_head([x2d] if not isinstance(x2d, (list, tuple)) else x2d)
        except Exception:
            if self.allow_no_det_label:
                base = x2d[0] if isinstance(x2d, (list, tuple)) else x2d
                zero_like = base.sum() * 0.0
                return {"loss_det_dummy": zero_like}
            raise

        try:
            try:
                raw = self.det_bbox_head.loss(preds_dicts, gt_b_list, gt_l_list, img_metas)
            except TypeError:
                raw = self.det_bbox_head.loss(
                    preds_dicts=preds_dicts,
                    gt_bboxes_3d=gt_b_list,
                    gt_labels_3d=gt_l_list,
                    img_metas=img_metas
                )
        except Exception:
            if self.allow_no_det_label:
                s = _sum_all_tensors(preds_dicts)
                if s is None:
                    base = x2d[0] if isinstance(x2d, (list, tuple)) else x2d
                    s = base.sum()
                return {"loss_det_dummy": s * 0.0}
            raise

        if isinstance(raw, (list, tuple)) and len(raw) > 0 and isinstance(raw[0], dict):
            merged = {}
            for d in raw:
                for k, v in d.items():
                    merged[k] = merged.get(k, 0) + v
            raw = merged

        if (not raw) and self.allow_no_det_label:
            s = _sum_all_tensors(preds_dicts)
            if s is None:
                base = x2d[0] if isinstance(x2d, (list, tuple)) else x2d
                s = base.sum()
            return {"loss_det_dummy": s * 0.0}

        return raw

    def forward_train(self,
                      points=None,
                      img_metas=None,
                      img_inputs=None,
                      gt_occ=None,
                      points_occ=None,
                      visible_mask=None,
                      gt_bboxes_3d=None,
                      gt_labels_3d=None,
                      **kwargs):
        voxel_feats, img_feats, pts_feats = self.extract_feat(
            points, img=img_inputs, img_metas=img_metas)
        losses = dict()
        transform = img_inputs[1:8] if img_inputs is not None else None

        occ_losses = self.forward_pts_train(
            voxel_feats,
            gt_occ,
            points_occ,
            img_metas,
            transform=transform,
            img_feats=img_feats,
            pts_feats=pts_feats,
            visible_mask=visible_mask
        )
        losses.update(occ_losses)

        det_raw = self._maybe_det_loss(img_metas, gt_bboxes_3d, gt_labels_3d)
        if det_raw:
            losses.update(det_raw)
            losses.update(self._normalize_det_losses(det_raw))
        else:
            zero = torch.zeros([], dtype=torch.float32, device=voxel_feats[0].device)
            losses.setdefault('loss_center_heatmap', zero)
            losses.setdefault('loss_center_reg', zero)
            losses.setdefault('loss_center_vel', zero)
            losses.setdefault('loss_det_total', zero)

        if self.loss_norm:
            for k, v in list(losses.items()):
                if k.startswith('loss') and torch.is_tensor(v):
                    losses[k] = v / (v.detach() + 1e-9)

        return losses


def fast_hist(pred, label, max_label=18):
    pred = copy.deepcopy(pred.flatten())
    label = copy.deepcopy(label.flatten())
    bin_count = np.bincount(max_label * label.astype(int) + pred,
                             minlength=max_label ** 2)
    return bin_count[:max_label ** 2].reshape(max_label, max_label)
