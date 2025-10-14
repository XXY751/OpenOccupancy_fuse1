# -*- coding: utf-8 -*-
from typing import List, Tuple, Union
import torch
from torch import nn
import torch.nn.functional as F
from mmdet3d.models.builder import FUSION_LAYERS


def _normalize_img_shape(
    img_shape: Union[
        Tuple[int, int],
        torch.Size,
        torch.Tensor,
        List[Tuple[int, int]],
        List[List[int]],
        Tuple[Tuple[int, int]],
        List[torch.Size]
    ],
    rots: torch.Tensor
):
    """
    统一各种 img_shape 到:
        img_H: [B, num_cam] (float, rots 同 device/dtype)
        img_W: [B, num_cam]
    """
    device, dtype = rots.device, rots.dtype
    B, num_cam = rots.shape[0], rots.shape[1]

    def _pair_to_hw(x):
        # 将 (H,W) 风格转成 float tensor 标量 (同 device/dtype)
        if isinstance(x, torch.Tensor):
            x = x.detach().to(device=device)
            if x.numel() == 2:
                H, W = x.reshape(-1)
                return H.to(dtype), W.to(dtype)
            if x.numel() == 1 and isinstance(x[0], (tuple, list, torch.Tensor)):
                return _pair_to_hw(x[0])
        if isinstance(x, (tuple, list)):
            if len(x) == 1 and isinstance(x[0], (tuple, list, torch.Tensor)):
                return _pair_to_hw(x[0])
            assert len(x) >= 2, f"invalid img_shape pair: {x}"
            H, W = float(x[0]), float(x[1])
            return torch.tensor(H, device=device, dtype=dtype), torch.tensor(W, device=device, dtype=dtype)
        if isinstance(x, torch.Size):
            assert len(x) >= 2, f"invalid torch.Size img_shape: {x}"
            H, W = float(x[0]), float(x[1])
            return torch.tensor(H, device=device, dtype=dtype), torch.tensor(W, device=device, dtype=dtype)
        raise TypeError(f"Unsupported img_shape element type: {type(x)}")

    # tensor 情况（优先处理含 cam 维和 B 维的）
    if isinstance(img_shape, torch.Tensor):
        t = img_shape.to(device=device)
        if t.ndim == 3 and t.size(-1) == 2:       # [B, num_cam, 2]
            assert t.shape[0] in (1, B) and t.shape[1] in (1, num_cam), f"img_shape shape mismatch: {t.shape}"
            if t.shape[0] != B:
                t = t.expand(B, t.shape[1], 2)
            if t.shape[1] != num_cam:
                t = t.expand(t.shape[0], num_cam, 2)
            return t[..., 0].to(dtype), t[..., 1].to(dtype)
        if t.ndim == 2 and t.size(-1) == 2:       # [num_cam, 2] -> broadcast B
            assert t.shape[0] in (1, num_cam), f"img_shape num_cam mismatch: {t.shape}"
            if t.shape[0] != num_cam:
                t = t.expand(num_cam, 2)
            t = t.unsqueeze(0).expand(B, num_cam, 2)
            return t[..., 0].to(dtype), t[..., 1].to(dtype)
        if t.numel() >= 2:                        # [H, W]
            H, W = _pair_to_hw(t)
            return H.repeat(B, num_cam), W.repeat(B, num_cam)

    # list/tuple/size 情况
    if isinstance(img_shape, (list, tuple, torch.Size)):
        if isinstance(img_shape, (list, tuple)) and len(img_shape) == rots.shape[1] \
           and all(isinstance(x, (list, tuple, torch.Size, torch.Tensor)) for x in img_shape):
            Hs, Ws = [], []
            for x in img_shape:
                h, w = _pair_to_hw(x)
                Hs.append(h); Ws.append(w)
            H_row = torch.stack(Hs, dim=0).to(device=device, dtype=dtype)   # [num_cam]
            W_row = torch.stack(Ws, dim=0).to(device=device, dtype=dtype)   # [num_cam]
            return H_row.unsqueeze(0).expand(B, -1), W_row.unsqueeze(0).expand(B, -1)
        H, W = _pair_to_hw(img_shape)  # 单一 (H,W)
        return H.repeat(B, num_cam), W.repeat(B, num_cam)

    # 兜底
    H, W = _pair_to_hw(img_shape)
    return H.repeat(B, num_cam), W.repeat(B, num_cam)


@FUSION_LAYERS.register_module()
class DeepFuser(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float, fuse_nonzero: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channel = out_channels
        self.learnedAlign = nn.MultiheadAttention(
            embed_dim=in_channels, num_heads=1, dropout=dropout,
            kdim=in_channels, vdim=in_channels, batch_first=True
        )
        self.fuse_nonzero = fuse_nonzero

    @torch.no_grad()
    def points_to_pixel(self, points: torch.Tensor, transforms: Tuple[torch.Tensor, ...]):
        """
        将点投影到多相机图像上，**全程保留 [B, num_cam] 维度**，避免展平。
        输入:
          points: [N, 3]
          transforms: (rots, trans, intrins, post_rots, post_trans, bda_mat, H_img, W_img)
            rots       [B, num_cam, 3, 3]
            trans      [B, num_cam, 3]
            intrins    [B, num_cam, 3, 3]
            post_rots  [B, num_cam, 3, 3]
            post_trans [B, num_cam, 3]
            bda_mat    [B, 3, 3]
            H_img/W_img[B, num_cam]
        返回:
          grid_per_cam: [num_cam, 1, N, 2]
          mask:         [num_cam, N] (布尔)
        """
        rots, trans, intrins, post_rots, post_trans, bda_mat, H_img, W_img = transforms
        device, dtype = rots.device, rots.dtype
        B, num_cam = rots.shape[0], rots.shape[1]
        N = points.shape[0]

        # 逆 BEV 增广
        inv_bda = bda_mat.inverse()                # [B, 3, 3]
        pts = points.to(device=device, dtype=dtype).view(N, 1, 1, 3)             # [N,1,1,3]
        pts = (inv_bda.unsqueeze(0).unsqueeze(2) @ pts.unsqueeze(-1)).squeeze(-1) # [N,B,1,3]
        pts = pts.expand(-1, B, num_cam, -1)                                      # [N,B,num_cam,3]

        # Lidar -> Camera
        pts = pts - trans.unsqueeze(0)                                            # [N,B,num_cam,3]
        inv_rots = rots.inverse().unsqueeze(0)                                    # [1,B,num_cam,3,3]
        pts_cam = (inv_rots @ pts.unsqueeze(-1)).squeeze(-1)                      # [N,B,num_cam,3]

        # 像素平面
        proj = (intrins.unsqueeze(0) @ pts_cam.unsqueeze(-1)).squeeze(-1)         # [N,B,num_cam,3]
        depth = proj[..., 2:3]                                                    # [N,B,num_cam,1]
        uv = proj[..., :2] / (depth + 1e-5)                                       # [N,B,num_cam,2]

        # 后处理
        uv = (post_rots[..., :2, :2].unsqueeze(0) @ uv.unsqueeze(-1)).squeeze(-1) # [N,B,num_cam,2]
        uv = uv + post_trans[..., :2].unsqueeze(0)                                 # [N,B,num_cam,2]

        # 归一化 [-1,1]
        W = W_img.unsqueeze(0).unsqueeze(-1)                                       # [1,B,num_cam,1]
        H = H_img.unsqueeze(0).unsqueeze(-1)
        uv_x = (uv[..., 0:1] / (W - 1).clamp(min=1) - 0.5) * 2                    # [N,B,num_cam,1]
        uv_y = (uv[..., 1:2] / (H - 1).clamp(min=1) - 0.5) * 2                    # [N,B,num_cam,1]
        uv = torch.cat([uv_x, uv_y], dim=-1)                                       # [N,B,num_cam,2]

        # 可见性
        mask = (depth[..., 0] > 1e-5) & (uv[..., 0] > -1) & (uv[..., 0] < 1) & (uv[..., 1] > -1) & (uv[..., 1] < 1)
        mask = torch.nan_to_num(mask)                                              # [N,B,num_cam]

        # 本模块在 forward 中按“单 batch”调用
        assert B == 1, f"points_to_pixel expects single-batch call, got B={B}"
        uv = uv[:, 0, ...]     # [N,num_cam,2]
        mask = mask[:, 0, ...] # [N,num_cam]

        # 每相机一个 grid
        grid = uv.permute(1, 0, 2).contiguous().unsqueeze(1)  # [num_cam, 1, N, 2]
        mask = mask.permute(1, 0).contiguous()                # [num_cam, N]
        return grid, mask

    def forward(self, img_feats, pts_feats, pts_metas, transforms):
        """
        img_feats:  [B, num_cam, C, H, W] 或 [B*num_cam, C, H, W] 或 FPN list
        pts_feats:  [B, C, PW, PH, D]
        transforms: (rots, trans, intrins, post_rots, post_trans, bda_mat, img_shape)
        """
        rots, trans, intrins, post_rots, post_trans, bda_mat, raw_img_shape = transforms
        img_H, img_W = _normalize_img_shape(raw_img_shape, rots)  # [B, num_cam]

        B, num_cam = rots.shape[:2]
        C = self.in_channels

        # 规范化 img_feats -> [B, num_cam, C, H, W]
        if isinstance(img_feats, (list, tuple)):
            img_feats = img_feats[0]
        assert img_feats.ndim in (4, 5), f"img_feats ndim should be 4/5, got {img_feats.shape}"
        if img_feats.ndim == 4:
            if img_feats.shape[0] == B * num_cam:  # [B*num_cam, C, H, W] -> reshape
                img_feats = img_feats.view(B, num_cam, img_feats.shape[1], img_feats.shape[2], img_feats.shape[3])
            else:  # [B, C, H, W] -> 单相机
                img_feats = img_feats.unsqueeze(1)

        decorated_pts_feat = torch.zeros_like(pts_feats)

        # 每个 batch 的 pillar 计数与边界
        batch_cnt = pts_feats.new_zeros(B).int()
        for b in range(B):
            batch_cnt[b] = (pts_metas['pillar_coors'][:, 0] == b).sum()
        batch_bound = batch_cnt.cumsum(dim=0)
        cur_start = 0

        if self.fuse_nonzero:
            batch_cnt_ref = pts_feats.new_zeros(B).int()
            for b in range(B):
                batch_cnt_ref[b] = (pts_metas['ref_coors'][:, 0] == b).sum()
            batch_bound_ref = batch_cnt_ref.cumsum(dim=0)
            cur_start_ref = 0

        for b in range(B):
            cur_end = batch_bound[b]
            voxel = pts_metas['pillars'][cur_start:cur_end]                # [N_vox, max_pts, p_dim]
            voxel_coor = pts_metas['pillar_coors'][cur_start:cur_end]      # [N_vox, 4](b,z,y,x)
            pillars_num_points = pts_metas['pillar_num_points'][cur_start:cur_end]
            num_voxels, max_points, p_dim = voxel.shape
            num_pts = num_voxels * max_points
            pts = voxel.view(num_pts, p_dim)[..., :3]                       # [num_pts, 3]

            # 切出单 batch 的变换与 H/W
            batch_rots        = rots[b:b+1]
            batch_trans       = trans[b:b+1]
            batch_intrins     = intrins[b:b+1]
            batch_post_rots   = post_rots[b:b+1]
            batch_post_trans  = post_trans[b:b+1]
            batch_bda_mat     = bda_mat[b:b+1]
            batch_img_H       = img_H[b:b+1]
            batch_img_W       = img_W[b:b+1]
            batch_transform = (
                batch_rots, batch_trans, batch_intrins,
                batch_post_rots, batch_post_trans, batch_bda_mat,
                batch_img_H, batch_img_W
            )

            # 投影到各相机：grid 与 mask
            grid_per_cam, mask = self.points_to_pixel(pts, batch_transform)       # [num_cam,1,N,2], [num_cam,N]

            # 该 batch 的图像特征: [num_cam, C, H, W]
            img_b = img_feats[b].contiguous()

            # 逐相机采样 -> [N, num_cam, C]
            sampled = []
            for cam_idx in range(img_b.shape[0]):
                feat_cam = img_b[cam_idx:cam_idx+1, ...]                          # [1,C,H,W]
                grid_cam = grid_per_cam[cam_idx:cam_idx+1, ...]                   # [1,1,N,2]
                feat_sampled = F.grid_sample(
                    feat_cam, grid_cam, mode='bilinear',
                    padding_mode='zeros', align_corners=True
                )                                                                  # [1,C,1,N]
                feat_sampled = feat_sampled.squeeze(2).squeeze(0).permute(1, 0)   # [N,C]
                sampled.append(feat_sampled)
            sampled_feat = torch.stack(sampled, dim=1)                             # [N,num_cam,C]

            # mask: [num_cam,N] -> [N,num_cam,1] (True=可见)
            mask = mask.transpose(0, 1).unsqueeze(-1).to(dtype=torch.bool)        # [N,num_cam,1]

            # 回组到 [num_vox, max_points, num_cam, C]
            sampled_feat = sampled_feat.view(num_voxels, max_points, num_cam, self.in_channels)
            mask = mask.view(num_voxels, max_points, num_cam, 1)

            # 结合每 voxel 的有效点数，去掉 padding
            mask_points = mask.new_zeros((mask.shape[0], mask.shape[1] + 1), dtype=torch.bool)
            idx_row = torch.arange(mask.shape[0], device=mask_points.device)
            mask_points[idx_row, pillars_num_points.long().clamp(min=0, max=mask.shape[1])] = True
            mask_points = mask_points.cumsum(dim=1)
            mask_points = ~mask_points                                            # True=有效点
            mask = mask_points[:, :-1].unsqueeze(-1).unsqueeze(-1) & mask         # [V,max_pts,num_cam,1]

            # 注意力输入
            sampled_feat = sampled_feat.reshape(num_voxels, max_points * num_cam, self.in_channels)  # [V,S,C]
            K = sampled_feat
            V = sampled_feat
            Q = pts_feats[b, :, voxel_coor[:, 3].long(), voxel_coor[:, 2].long(), voxel_coor[:, 1].long()].t().unsqueeze(1)  # [V,1,C]

            valid = mask[..., 0].reshape(num_voxels, -1).sum(dim=1) > 0           # [V]
            attn_output = pts_feats.new_zeros(num_voxels, 1, self.in_channels)

            # ⚠️ 关键修复：使用 key_padding_mask（形状 [N,S]，True=屏蔽），而非 attn_mask
            key_padding_mask = (~mask.reshape(num_voxels, -1)).to(dtype=torch.bool)   # [V,S]
            if valid.any():
                attn_output[valid] = self.learnedAlign(
                    Q[valid], K[valid], V[valid],
                    key_padding_mask=key_padding_mask[valid]
                )[0]

            # 写回体素位置
            decorated_pts_feat[b, :, voxel_coor[:, 3].long(), voxel_coor[:, 2].long(), voxel_coor[:, 1].long()] = \
                attn_output.squeeze(1).t()

            cur_start = cur_end

            # 可选：ref 融合
            if self.fuse_nonzero:
                cur_end_ref = batch_bound_ref[b]
                voxel = pts_metas['refs'][cur_start_ref:cur_end_ref]
                voxel_coor = pts_metas['ref_coors'][cur_start_ref:cur_end_ref]
                num_voxels, max_points, p_dim = voxel.shape
                num_pts = num_voxels * max_points
                pts = voxel.view(num_pts, p_dim)[..., :3]

                grid_per_cam, mask = self.points_to_pixel(pts, batch_transform)
                sampled = []
                for cam_idx in range(img_b.shape[0]):
                    feat_cam = img_b[cam_idx:cam_idx+1, ...]
                    grid_cam = grid_per_cam[cam_idx:cam_idx+1, ...]
                    feat_sampled = F.grid_sample(
                        feat_cam, grid_cam, mode='bilinear',
                        padding_mode='zeros', align_corners=True
                    )                                                              # [1,C,1,N]
                    feat_sampled = feat_sampled.squeeze(2).squeeze(0).permute(1, 0)  # [N,C]
                    sampled.append(feat_sampled)
                sampled_feat = torch.stack(sampled, dim=1)                          # [N,num_cam,C]

                mask = mask.transpose(0, 1).unsqueeze(-1).to(dtype=torch.bool)      # [N,num_cam,1]
                sampled_feat = sampled_feat.view(num_voxels, max_points, num_cam, self.in_channels)
                mask = mask.view(num_voxels, max_points, num_cam, 1)

                sampled_feat = sampled_feat.reshape(num_voxels, max_points * num_cam, self.in_channels)
                K = sampled_feat
                V = sampled_feat
                Q = pts_feats[b, :, voxel_coor[:, 3].long(), voxel_coor[:, 2].long(), voxel_coor[:, 1].long()].t().unsqueeze(1)
                valid = mask[..., 0].reshape(num_voxels, -1).sum(dim=1) > 0
                attn_output = pts_feats.new_zeros(num_voxels, 1, self.in_channels)
                key_padding_mask = (~mask.reshape(num_voxels, -1)).to(dtype=torch.bool)
                if valid.any():
                    attn_output[valid] = self.learnedAlign(
                        Q[valid], K[valid], V[valid],
                        key_padding_mask=key_padding_mask[valid]
                    )[0]
                decorated_pts_feat[b, :, voxel_coor[:, 3].long(), voxel_coor[:, 2].long(), voxel_coor[:, 1].long()] = \
                    attn_output.squeeze(1).t()
                cur_start_ref = cur_end_ref

        return decorated_pts_feat
