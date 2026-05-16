import numpy as np
import SimpleITK as sitk
from config import opt
import process
from pprint import pformat
import math

################################## for data ##################################
def get_list_img(img_path_list):
    img_list = []
    for img_path in img_path_list:
        tmp_img = sitk.GetArrayFromImage(sitk.ReadImage(img_path)).astype('float32')[np.newaxis]
        img_list.append(tmp_img)

    tmp_img = np.concatenate(img_list, axis=0)
    tmp_img = add_win(tmp_img)
    tmp_img = process.train_preprocess(tmp_img)[0]
    return tmp_img

################################## for Network ##################################
def lr_wd_annealing(optimizer, peak_lr, wd, wd_end, cur_it, wp_it, max_it):
    wp_it = round(wp_it)
    if cur_it < wp_it:
        cur_lr = 0.005 * peak_lr + 0.995 * peak_lr * cur_it / wp_it
    else:
        ratio = (cur_it - wp_it) / (max_it - 1 - wp_it)
        cur_lr = 0.001 * peak_lr + 0.999 * peak_lr * (0.5 + 0.5 * math.cos(math.pi * ratio))
    
    ratio = cur_it / (max_it - 1)
    cur_wd = wd_end + (wd - wd_end) * (0.5 + 0.5 * math.cos(math.pi * ratio))
    
    min_lr, max_lr = cur_lr, cur_lr
    min_wd, max_wd = cur_wd, cur_wd
    for param_group in optimizer.param_groups:
        scaled_lr = param_group['lr'] = cur_lr * param_group.get('lr_scale', 1)  # 'lr_scale' could be assigned
        min_lr, max_lr = min(min_lr, scaled_lr), max(max_lr, scaled_lr)
        scaled_wd = param_group['weight_decay'] = cur_wd * param_group.get('weight_decay_scale', 1)  # 'weight_decay_scale' could be assigned
        min_wd, max_wd = min(min_wd, scaled_wd), max(max_wd, scaled_wd)
    return min_lr, max_lr, min_wd, max_wd

def get_param_groups(model, nowd_keys=()):
    para_groups, para_groups_dbg = {}, {}
    
    for name, para in model.named_parameters():
        if not para.requires_grad:
            continue  # frozen weights
        if len(para.shape) == 1 or name.endswith('.bias') or any(k in name for k in nowd_keys):
            wd_scale, group_name = 0., 'no_decay'
        else:
            wd_scale, group_name = 1., 'decay'
        
        if group_name not in para_groups:
            para_groups[group_name] = {'params': [], 'weight_decay_scale': wd_scale, 'lr_scale': 1.}
            para_groups_dbg[group_name] = {'params': [], 'weight_decay_scale': wd_scale, 'lr_scale': 1.}
        para_groups[group_name]['params'].append(para)
        para_groups_dbg[group_name]['params'].append(name)
    
    for g in para_groups_dbg.values():
        g['params'] = pformat(', '.join(g['params']), width=200)
    
    return list(para_groups.values())

################################## for process ##################################
def add_win(img):
    if opt.win == 'white':
        img_mean = np.mean(img)
        img_std = np.std(img)
        img = (img - img_mean) / img_std
    elif opt.win == 'win':
        left_win = opt.win_v[0]
        right_win = opt.win_v[1]
        img = img.clip(left_win, right_win)
        img = (img - left_win) / (right_win - left_win)
    elif opt.win == 'un':
        left_win = img.min()
        right_win = img.max()
        img = (img - left_win) / (right_win - left_win)
    elif opt.win == 'ci':
        left_win = np.percentile(img, 2.5)
        right_win = np.percentile(img, 97.5)
        img = img.clip(left_win, right_win)
        img = (img - left_win) / (right_win - left_win)
    elif opt.win == 'ciw':
        left_win = np.percentile(img, 2.5)
        right_win = np.percentile(img, 97.5)
        img = img.clip(left_win, right_win)

        img_mean = np.mean(img)
        img_std = np.std(img)
        img = (img - img_mean) / img_std
    return img

################################## for dataset ##################################
def get_choose_slices(case_choose, pid_slice_dict):
    _, case_idx, _ = case_choose.split('_')
    case_idx = int(case_idx)

    case_choose_list = []

    case_s = case_idx - opt.dim // 2
    case_e = case_s + opt.dim

    for tmp_idx in range(case_s, case_e):
        tmp_idx = str(tmp_idx)
        if tmp_idx not in pid_slice_dict:
            case_file = case_choose
        else:
            case_file = pid_slice_dict[tmp_idx]
        case_choose_list.append(case_file)
    return case_choose_list
