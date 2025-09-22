# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np
import torch
from mmcv.parallel import DataContainer as DC

from mmdet.datasets.builder import PIPELINES
from mmdet.datasets.pipelines import to_tensor
from mmdet3d.datasets.pipelines import DefaultFormatBundle3D
from mmdet3d.core.bbox import LiDARInstance3DBoxes


def _unwrap_dc(x):
    return x.data if isinstance(x, DC) or hasattr(x, 'data') else x


def _to_tensor_safe(x):
    x = _unwrap_dc(x)

    if isinstance(x, torch.Tensor):
        return x

    if isinstance(x, (memoryview, np.memmap)):
        return torch.as_tensor(np.asarray(x))

    try:
        return to_tensor(x)
    except Exception:
        return torch.as_tensor(np.asarray(x))


@PIPELINES.register_module()
class OccDefaultFormatBundle3D(DefaultFormatBundle3D):


    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def __call__(self, results):
 
        results = super(OccDefaultFormatBundle3D, self).__call__(results)


        if 'gt_occ' in results:
            occ = _unwrap_dc(results['gt_occ'])
            results['gt_occ'] = DC(_to_tensor_safe(occ), stack=True)

        if 'gt_vel' in results:
            vel = _unwrap_dc(results['gt_vel'])
            results['gt_vel'] = DC(_to_tensor_safe(vel), stack=False)

        if 'gt_bboxes_3d' in results:
            bboxes_3d = _unwrap_dc(results['gt_bboxes_3d'])
            if isinstance(bboxes_3d, LiDARInstance3DBoxes):
                results['gt_bboxes_3d'] = DC(bboxes_3d, cpu_only=True)
            else:
                results['gt_bboxes_3d'] = DC(_to_tensor_safe(bboxes_3d), stack=False)

        if 'gt_labels_3d' in results:
            labels_3d = _unwrap_dc(results['gt_labels_3d'])
            results['gt_labels_3d'] = DC(_to_tensor_safe(labels_3d), stack=True)

        if 'gt_bboxes_ignore' in results:
            bboxes_ignore = _unwrap_dc(results['gt_bboxes_ignore'])
            results['gt_bboxes_ignore'] = DC(_to_tensor_safe(bboxes_ignore), stack=False)

        if 'ann_info' in results:
            results.pop('ann_info', None)

        return results
