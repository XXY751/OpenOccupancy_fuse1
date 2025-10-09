# projects/occ_plugin/datasets/nuscenes_occ_dataset.py
# --- FULL REPLACEMENT CODE ---

import copy
import numpy as np
import torch
import mmcv
import tempfile
from os import path as osp
from mmdet.datasets import DATASETS
from mmdet3d.datasets import NuScenesDataset
from mmdet3d.core.bbox import Box3DMode, LiDARInstance3DBoxes, CameraInstance3DBoxes

from projects.occ_plugin.utils.formating import cm_to_ious, format_SC_results, format_SSC_results


@DATASETS.register_module()
class NuscOCCDataset(NuScenesDataset):
    def __init__(self,
                 data_root=None,
                 occ_root=None,
                 occ_size=[256, 256, 20],
                 pc_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0],
                 use_semantic=False,
                 classes=None,
                 **kwargs):
        super().__init__(data_root=data_root, classes=classes, **kwargs)
        self.occ_root = occ_root
        self.occ_size = occ_size
        self.pc_range = pc_range
        self.use_semantic = use_semantic

    def __getitem__(self, idx):
        return super().__getitem__(idx)

    def get_data_info(self, index):
        info = self.data_infos[index]
        return info
    
    def format_results(self, results, jsonfile_prefix=None):
        return super().format_results(results, jsonfile_prefix)
    
    def evaluate(self,
                 results,
                 metric='bbox',
                 logger=None,
                 jsonfile_prefix=None,
                 result_names=['pts_bbox'],
                 show=False,
                 out_dir=None,
                 pipeline=None):

        # ------------------ Nuscenes DETECTION EVALUATION------------------#
        if 'pts_bbox' in results[0]:
            
            self.cat_ids = [i for i, cla in enumerate(self.CLASSES)]
            
            # 1. convert to json format
            nusc_annos = {}
            nusc_results = self._det_Nuscenes_occ_dataset_results(results, nusc_annos)
            
            # 2. evaluate
            if not os.path.exists(jsonfile_prefix):
                os.makedirs(jsonfile_prefix)

            # for debugging only
            # json.dump(nusc_results, open(os.path.join(jsonfile_prefix, 'nusc_results.json'), 'w'))
            
            result_files, tmp_dir = self.format_results(nusc_results, jsonfile_prefix)
            
            results_dict = self._evaluate_single(result_files)
            
            # remove tmp dir
            if tmp_dir is not None:
                tmp_dir.cleanup()
                
            # 3. record the results
            for k, v in results_dict.items():
                if k == 'bbox_nusc_results':
                    for dk, dv in v.items():
                        # logger.info(f'bbox_{dk}: {dv}')
                        print(f'bbox_{dk}: {dv}')
                else:
                    # logger.info(f'{k}: {v}')
                    print(f'{k}: {v}')

        # ------------------ OCCUPANCY EVALUATION------------------#
        # evaluate results
        total_hist = np.zeros((17, 17))
        total_hist_occ = np.zeros((17, 17))
        for result in results:
            if 'SC_metric' in result:
                total_hist += result['SC_metric']
            if 'SSC_metric_occ' in result and result['SSC_metric_occ'] is not None:
                total_hist_occ += result['SSC_metric_occ']
        
        if 'SC_metric' in results[0]:
            print('\n-----------------SEGMENTATION-----------------')
            SC_results = format_SC_results(total_hist, self.use_semantic)
            results_dict = dict(mIoU_SC=SC_results['SC_mIoU'],
                                IoU_SC=SC_results['SC_IoU_per_class'])

        if 'SSC_metric_occ' in results[0] and results[0]['SSC_metric_occ'] is not None:
            print('\n-----------------COMPLETION-----------------')
            SSC_results = format_SSC_results(total_hist_occ, self.use_semantic)
            results_dict.update(dict(mIoU_SSC_occ=SSC_results['SSC_mIoU'],
                                     IoU_SSC_occ=SSC_results['SSC_IoU_per_class']))

        return results_dict

    def _det_Nuscenes_occ_dataset_results(self, results, nusc_annos):
        """
        this function is modified from `_format_bbox`
        """

        nusc_results = {}
        for det in results:
            
            # NOTE: filter empty boxes
            if det is None or 'pts_bbox' not in det:
                continue
            
            annos = []
            boxes = _custom_as_nusc_boxes(det['pts_bbox'])
            sample_token = det['sample_token']
            
            for i, box in enumerate(boxes):
                
                if 'pts_bbox' in det and 'name' in det['pts_bbox']:
                    name = det['pts_bbox']['name'][i]
                else:
                    name = self.CLASSES[int(det['pts_bbox']['labels_3d'][i])]
                
                if np.sqrt(box.velocity[0]**2 + box.velocity[1]**2) > 0.2:
                    if name in [
                            'car',
                            'truck',
                            'bus',
                            'trailer',
                            'motorcycle',
                            'bicycle',
                            'pedestrian',
                    ]:
                        attr = 'vehicle.moving'
                    else:
                        attr = None
                else:
                    if name in ['pedestrian']:
                        attr = 'pedestrian.standing'
                    elif name in ['motorcycle', 'bicycle']:
                        attr = 'cycle.with_rider'
                    else:
                        attr = None
                
                nusc_anno = dict(
                    sample_token=sample_token,
                    translation=box.center.tolist(),
                    size=box.wlh.tolist(),
                    rotation=box.orientation.elements.tolist(),
                    velocity=box.velocity[:2].tolist(),
                    detection_name=name,
                    detection_score=box.score,
                    attribute_name=attr if attr is not None else '')
                annos.append(nusc_anno)
            
            if sample_token in nusc_results:
                nusc_results[sample_token].extend(annos)
            else:
                nusc_results[sample_token] = annos
        
        return nusc_results


def _custom_as_nusc_boxes(result):
    
    from nuscenes.utils.data_classes import Box
    
    box_list = []
    
    # 1. load boxes and scores
    # if result is dict, it's from custom_multi_gpu_test
    if isinstance(result, dict):
        boxes_3d = result['boxes_3d']
        scores_3d = result['scores_3d']
        labels_3d = result['labels_3d']
        
        if isinstance(boxes_3d, LiDARInstance3DBoxes):
            # copy boxes
            boxes_3d = boxes_3d.tensor.clone()
        
    # if result is list, it's from custom_single_gpu_test
    elif isinstance(result, list):
        # NOTE: only support bs=1 now
        boxes_3d = result[0][0].tensor.clone()
        scores_3d = result[0][1].clone()
        labels_3d = result[0][2].clone()
    
    # do not use `len(boxes_3d)`
    # because it will invoke `__len__` of LiDARInstance3DBoxes
    num_boxes = boxes_3d.shape[0]
    
    # 2. convert to nusc box
    for i in range(num_boxes):
        
        quat = pyquaternion.Quaternion(axis=[0, 0, 1], radians=boxes_3d[i, 6])
        
        # velo is in the lidar frame
        if boxes_3d.shape[1] == 9:
            velo = (boxes_3d[i, 7], boxes_3d[i, 8], 0.0)
        else:
            velo = (0.0, 0.0, 0.0)
            
        box = Box(
            boxes_3d[i, :3],
            boxes_3d[i, 3:6],
            quat,
            label=labels_3d[i].item(),
            score=scores_3d[i].item(),
            velocity=velo,
        )
        box_list.append(box)
        
    return box_list


# ================== VERY IMPORTANT FIX ==================
# The original helper functions in some versions of mmdet3d assume a box_dim of 7.
# Our model correctly predicts 9 dims (with velocity). These new helpers
# are robust to the input tensor's dimension.

def _as_instance_boxes(x, box_type='LiDAR'):
    """Convert various inputs to a standardized Instance3DBoxes format."""
    
    tensor = None
    
    if x is None:
        tensor = torch.zeros((0, 9), dtype=torch.float32)
    elif isinstance(x, BaseInstance3DBoxes):
        return x
    elif isinstance(x, np.ndarray):
        tensor = torch.from_numpy(x).float()
    elif torch.is_tensor(x):
        tensor = x.float()
    else:
        # Fallback for unexpected types
        tensor = torch.zeros((0, 9), dtype=torch.float32)

    # Ensure 2D tensor
    if tensor.dim() == 1:
        tensor = tensor.unsqueeze(0)
    
    if tensor.numel() == 0:
        # Handle empty case, ensure it has a valid shape and box_dim
        # Defaulting to 9 for compatibility with velocity prediction
        return LiDARInstance3DBoxes(tensor.new_zeros((0, 9)), box_dim=9)

    # Infer box_dim from the tensor shape
    box_dim = tensor.shape[-1]
    
    if box_dim not in [7, 9]:
        # If dimension is incorrect, it's better to return an empty box
        # than to cause a crash. A warning could be added here.
        return LiDARInstance3DBoxes(tensor.new_zeros((0, 9)), box_dim=9)
    
    # Use the inferred box_dim
    if str(box_type).lower() == 'camera':
        return CameraInstance3DBoxes(tensor, box_dim=box_dim)
    else:
        return LiDARInstance3DBoxes(tensor, box_dim=box_dim)