from prettytable import PrettyTable
import numpy as np

def _safe_div(tp, union):
    if union <= 0:
        return None
    return float(tp) / float(union)

def cm_to_ious(cm):
    """
    输入：cm (C x C) 混淆矩阵
    返回：每类 IoU 列表（union==0 的类返回 None）
    """
    mean_ious = []
    cls_num = len(cm)
    for i in range(cls_num):
        tp = cm[i, i]
        p = cm[:, i].sum()  # predicted as i
        g = cm[i, :].sum()  # gt is i
        union = p + g - tp
        iou = _safe_div(tp, union)
        mean_ious.append(iou)
    return mean_ious

def _round_or_nan(x, ndigits=3):
    if x is None or (isinstance(x, float) and x != x):
        return 'nan'
    return round(float(x), ndigits)

def _mean_ignore_none(vals):
    valid = [v for v in vals if (v is not None and not (isinstance(v, float) and v != v))]
    if len(valid) == 0:
        return float('nan')
    return float(np.mean(valid))

def format_results(mean_ious, return_dic=False):
    class_map = {
        1: 'barrier',
        2: 'bicycle',
        3: 'bus',
        4: 'car',
        5: 'construction_vehicle',
        6: 'motorcycle',
        7: 'pedestrian',
        8: 'traffic_cone',
        9: 'trailer',
        10: 'truck',
        11: 'driveable_surface',
        12: 'other_flat',
        13: 'sidewalk',
        14: 'terrain',
        15: 'manmade',
        16: 'vegetation',
    }
    x = PrettyTable()
    x.field_names = ['class', 'IoU']
    class_names = list(class_map.values())

    # 截断/填充到长度16
    m = list(mean_ious)
    if len(m) < len(class_names):
        m = m + [None] * (len(class_names) - len(m))
    else:
        m = m[:len(class_names)]

    dic = {}
    for cls_name, cls_iou in zip(class_names, m):
        v = _round_or_nan(cls_iou)
        dic[cls_name] = v if v == 'nan' else float(v)
        x.add_row([cls_name, v])

    mean_val = _mean_ignore_none(m)
    vmean = _round_or_nan(mean_val)
    dic['mean'] = vmean if vmean == 'nan' else float(vmean)
    x.add_row(['mean', vmean])

    if return_dic:
        return x, dic
    else:
        return x

def format_SC_results(mean_ious, return_dic=False):
    class_map = {1: 'non-empty'}
    x = PrettyTable()
    x.field_names = ['class', 'IoU']

    # 只取第一个（non-empty）
    m = None
    if isinstance(mean_ious, (list, tuple)) and len(mean_ious) > 0:
        m = mean_ious[0]

    v = _round_or_nan(m)
    dic = {'non-empty': v if v == 'nan' else float(v)}
    x.add_row(['non-empty', v])

    if return_dic:
        return x, dic
    else:
        return x

def format_SSC_results(mean_ious, return_dic=False):
    class_map = {
        0: 'free',
        1: 'barrier',
        2: 'bicycle',
        3: 'bus',
        4: 'car',
        5: 'construction_vehicle',
        6: 'motorcycle',
        7: 'pedestrian',
        8: 'traffic_cone',
        9: 'trailer',
        10: 'truck',
        11: 'driveable_surface',
        12: 'other_flat',
        13: 'sidewalk',
        14: 'terrain',
        15: 'manmade',
        16: 'vegetation',
    }
    x = PrettyTable()
    x.field_names = ['class', 'IoU']

    class_names = list(class_map.values())

    # 截断/填充到长度17（含 free）
    m = list(mean_ious)
    if len(m) < len(class_names):
        m = m + [None] * (len(class_names) - len(m))
    else:
        m = m[:len(class_names)]

    dic = {}
    for cls_name, cls_iou in zip(class_names, m):
        v = _round_or_nan(cls_iou)
        dic[cls_name] = v if v == 'nan' else float(v)
        x.add_row([cls_name, v])

    # mean：按你原逻辑跳过 free，但也要忽略 None/nan
    non_free = m[1:]
    mean_val = _mean_ignore_none(non_free)
    vmean = _round_or_nan(mean_val)
    dic['mean'] = vmean if vmean == 'nan' else float(vmean)
    x.add_row(['mean', vmean])

    if return_dic:
        return x, dic
    else:
        return x

def format_vel_results(mean_epe, return_dic=False):
    class_map = {
        0: 'barrier',
        1: 'bicycle',
        2: 'bus',
        3: 'car',
        4: 'construction_vehicle',
        5: 'motorcycle',
        6: 'pedestrian',
        7: 'traffic_cone',
        8: 'trailer',
        9: 'truck',
    }
    x = PrettyTable()
    x.field_names = ['class', 'EPE']
    class_names = list(class_map.values())

    arr = np.asarray(mean_epe, dtype=np.float64).reshape(-1)
    if len(arr) < len(class_names):
        arr = np.concatenate([arr, np.full(len(class_names) - len(arr), np.nan)])
    else:
        arr = arr[:len(class_names)]

    dic = {}
    for cls_name, val in zip(class_names, arr):
        v = 'nan' if (val != val) else round(float(val), 3)
        dic[cls_name] = v if v == 'nan' else float(v)
        x.add_row([cls_name, v])

    valid = arr[~np.isnan(arr)]
    mean_all_epe = float(np.mean(valid)) if valid.size > 0 else float('nan')
    vmean = 'nan' if (mean_all_epe != mean_all_epe) else round(mean_all_epe, 3)
    dic['mean'] = vmean if vmean == 'nan' else float(vmean)
    x.add_row(['mean', vmean])

    if return_dic:
        return x, dic
    else:
        return x
