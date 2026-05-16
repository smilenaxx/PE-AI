import numpy as np
from utils import in_model
from config import opt
import json
import warnings
warnings.filterwarnings("ignore")

class train_Dataset:
    def __init__(self, img_list, info_dict):
        self.img_path = opt.path_img
        self.img_list = img_list
        self.info_dict = info_dict

        with open('../config/RSPECT_slice_info.json', 'r') as f:
            self.pid_slice_dict = json.load(f)

        with open('../config/RSPECT_pid_slices.json', 'r') as f:
            self.pid_file_dict = json.load(f)
        return

    def __getitem__(self, idx_list):
        batch_img = []
        batch_label = []

        for idx in idx_list:
            path_name = self.img_list[idx]
            case_info = self.info_dict[path_name]
            case_cls = case_info['PE']

            if case_cls == 0:
                pos_flag = 0
            elif np.random.random() < 0.75:
                pos_flag = 1
            else:
                pos_flag = 0

            case_slice_list = self.pid_slice_dict[path_name][str(pos_flag)]

            case_choose_list = in_model.get_choose_slices(case_slice_list, self.pid_file_dict[path_name])
            case_choose_path_list = [self.img_path + path_name + '/' + each for each in case_choose_list]
            img = in_model.get_list_img(case_choose_path_list).astype('float32')
                
            batch_img.append(img)
            batch_label.append(pos_flag)

        img = np.array(batch_img)
        label = np.array(batch_label)

        return img, label

    def __len__(self):
        return len(self.img_list)

class val_Dataset:
    def __init__(self, img_list):
        self.img_path = opt.path_img
        self.img_list = img_list

        with open('../config/RSPECT_pid_slices.json', 'r') as f:
            self.pid_file_dict = json.load(f)
        return

    def __getitem__(self, idx):
        path_name = self.img_list[idx]

        pid = path_name.split('_')[0]
        slice_cls = int(path_name.split('.')[0].split('_')[-1])

        pid_slice_dict = self.pid_file_dict[pid]

        case_pid, case_idx, case_label = path_name.split('_')
        case_idx = int(case_idx)

        case_s = case_idx - opt.dim // 2
        case_e = case_s + opt.dim

        case_choose_list = []

        for tmp_idx in range(case_s, case_e):
            tmp_idx = str(tmp_idx)
            if tmp_idx not in pid_slice_dict:
                case_file = pid_slice_dict[str(case_idx)]
            else:
                case_file = pid_slice_dict[tmp_idx]
    
            case_choose_list.append(case_file)

        val_case_slice_list = []
        for case_file in case_choose_list:
            img = in_model.get_val_img(self.img_path + pid + '/' + case_file).astype('float32')
            val_case_slice_list.append(img)
        val_img = np.concatenate(val_case_slice_list, axis=1)
        label = int(slice_cls)

        return path_name, val_img, label

    def __len__(self):
        return len(self.img_list)
