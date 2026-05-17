import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import json
import random
import torch
import torch.nn.functional as F
import torch.utils.data as Data

from config import opt
from utils import non_model
from make_dataset import val_Dataset

import numpy as np
from sklearn.metrics import roc_auc_score

from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

import resource
rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (4000, rlimit[1]))

def test(**kwargs):
    kwargs, RSPECT_dict = non_model.read_kwargs(kwargs)
    opt.load_config('./param.txt')
    opt._spec(kwargs)

    save_model_folder = '../model/%s_%s/' % (opt.path_key, opt.target) + str(opt.net_idx) + '/'
    save_output_folder = '../test_IN/%s_%s/' % (opt.path_key, opt.target) + str(opt.net_idx) + '/'
    os.makedirs(save_output_folder, exist_ok=True)

    save_model_list = sorted(os.listdir(save_model_folder))
    init_model_path = save_model_folder + sorted(os.listdir(save_model_folder))[0]
    config_dict = non_model.update_kwargs(init_model_path, kwargs)
    opt._spec(config_dict)
    print('load config done')

    # region
    def set_seed(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)

    GLOBAL_WORKER_ID = None

    def worker_init_fn(worker_id):
        global GLOBAL_WORKER_ID
        GLOBAL_WORKER_ID = worker_id
        set_seed(GLOBAL_SEED + worker_id)

    GLOBAL_SEED = 2025
    random.seed(GLOBAL_SEED)
    np.random.seed(GLOBAL_SEED)
    torch.manual_seed(GLOBAL_SEED)
    torch.cuda.manual_seed(GLOBAL_SEED)
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # endregion

    data_gpu = opt.gpu_idx
    torch.cuda.set_device(data_gpu)

    # data info
    info_dict_path = '../config/RSPECT_info.json'
    with open(info_dict_path, 'r') as f:
        info_dict = json.load(f)

    # slice info
    slice_dict_path = '../config/RSPECT_slice_info.json'
    with open(slice_dict_path, 'r') as f:
        slice_dict = json.load(f)

    # val set
    test_pid_list = RSPECT_dict['Test']
    test_set = val_Dataset(test_pid_list, info_dict, slice_dict)
    test_data_num = len(test_set.img_list)
    test_batch = Data.DataLoader(dataset=test_set, batch_size=opt.val_bs, shuffle=False,
                                num_workers=opt.test_num_workers, worker_init_fn=worker_init_fn)
    print('load test data done, num =', test_data_num)

    save_model = sorted([each for each in save_model_list if each.endswith('pkl')])[-1]
    print(save_model)

    save_model_path = save_model_folder + save_model
    try:
        save_dict = torch.load(save_model_path, map_location=torch.device('cpu'), weights_only=False)
    except:
        save_dict = torch.load(save_model_path, map_location=torch.device('cpu'))

    config_dict = save_dict['config_dict']
    config_dict.pop('path_img')
    config_dict['mode'] = 'test'
    opt._spec(config_dict)
    net = save_dict['net']
    del save_dict

    net = net.cuda()
    net = net.eval()

    pid_result_dict = {
        'pid': [],
        'label': [],
        'pre': [],
    }
    
    slice_result_dict = {
        'pid': [],
        'ins': [],
        'pre': [],
        'label': []
    }
    
    with torch.no_grad():
        for return_list in tqdm(test_batch):
            case_name, x, y, z_list, slice_cls_list, slice_file_list = return_list
            case_name = case_name[0]

            x = x[0].type(torch.FloatTensor).cuda()
            z_list = list(z_list.squeeze().data.numpy())

            # pid level
            pid_result_dict['pid'].append(case_name)
            pid_result_dict['label'].append(int(y.data))
            pid_pre_list = []

            # slice level
            slice_cls_list = list(slice_cls_list.squeeze().data.numpy())
            slice_pre_list = np.zeros((len(slice_cls_list)))
            slice_num_list = np.zeros_like(slice_pre_list)
            slice_length = len(info_dict[case_name]['slices'])
            slice_gap_length = slice_length - len(slice_cls_list)

            # inference
            for pos_z in z_list:
                tmp_x = x[pos_z: pos_z + opt.seq_l]
                pre_window, pre_slice = net.forward_slice(tmp_x)

                # window
                pre_window_v = F.softmax(pre_window, dim=1).data.cpu().squeeze().numpy()[1]
                pid_pre_list.append(pre_window_v)

                # slice
                pre_slice_v = F.softmax(pre_slice, dim=1).data.cpu().squeeze().numpy()[:, 1]
                pre_slice_v_adj = pre_slice_v * pre_window_v

                slice_pre_list[pos_z: pos_z + opt.seq_l] += pre_slice_v_adj
                slice_num_list[pos_z: pos_z + opt.seq_l] += 1

            # pid level
            pid_result_dict['pre'].append(float(np.max(pid_pre_list)))

            # slice level
            slice_pre_list = slice_pre_list / slice_num_list

            for idx in range(len(slice_file_list)):
                slice_file = slice_file_list[idx][0]
                save_idx = int(slice_file.split('_')[1])

                slice_result_dict['pid'].append(case_name)
                slice_result_dict['ins'].append(save_idx)
                slice_result_dict['pre'].append(float(slice_pre_list[idx]))
                slice_result_dict['label'].append(int(slice_cls_list[idx]))
            
            slice_result_dict['pid'] += [case_name] * slice_gap_length
            slice_result_dict['ins'] += [-1] * slice_gap_length
            slice_result_dict['pre'] += [0] * slice_gap_length
            slice_result_dict['label'] += [0] * slice_gap_length

            del x, pre_window, pre_slice
            torch.cuda.empty_cache()

    label_array = np.array(pid_result_dict['label'])
    pre_array = np.array(pid_result_dict['pre'])
    auc = roc_auc_score(label_array, pre_array)
    print('Patient-level AUC: %.4f'%(auc))

    with open(save_output_folder + 'Result_Patient_%.4f.json'%auc, 'w') as f:
        json.dump(pid_result_dict, f, indent=2)
    
    with open(save_output_folder + 'Result_Slice.json', 'w') as f:
        json.dump(slice_result_dict, f, indent=2)

if __name__ == '__main__':
    import fire

    fire.Fire()
