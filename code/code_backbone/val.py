import resource
import os
import json
import random

import torch
from torch import nn
from torch.autograd import Variable
import torch.nn.functional as F
import torch.utils.data as Data
import timm

from config import opt
from utils import non_model
from make_dataset import val_Dataset
from sklearn.metrics import roc_auc_score

import numpy as np

from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (2000, rlimit[1]))
torch.multiprocessing.set_sharing_strategy('file_system')

class model_timm(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.model = timm.create_model(opt.model, pretrained=opt.pre_train, num_classes=n_classes)

    def forward(self, x):
        x_pre = self.model(x)
        return x_pre

def val(**kwargs):
    kwargs = non_model.read_kwargs(kwargs)
    opt.load_config('./param.txt')
    config_dict = opt._spec(kwargs)

    save_model_folder = '../model/%s_%s/' % (opt.path_key, opt.target) + str(opt.net_idx) + '/'
    save_output_folder = '../val/%s_%s/' % (opt.path_key, opt.target) + str(opt.net_idx) + '/'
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
        torch.cuda.manual_seed_all(seed)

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

    # val set
    with open('../config/RSPECT_dict.json', 'r') as f:
        RSPECT_dict = json.load(f)
    val_pid_list = sorted(RSPECT_dict['Val'])
    val_slice_list = []
    for pid in val_pid_list:
        pid_slice_list = sorted(os.listdir(opt.path_img + pid + '/'))
        val_slice_list += pid_slice_list

    val_set = val_Dataset(val_slice_list)
    val_data_num = len(val_set.img_list)
    val_batch = Data.DataLoader(dataset=val_set, batch_size=opt.val_bs, shuffle=False,
                                num_workers=opt.test_num_workers, worker_init_fn=worker_init_fn)
    print('load val data done, num =', val_data_num)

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
        'slice_ins': [],
        'label': [],
        'pre': []
    }
    
    with torch.no_grad():
        for return_list in tqdm(val_batch):
            case_name, x, y = return_list
            case_name = case_name[0]

            pid = case_name.split('_')[0]
            ins = int(case_name.split('_')[1])
            label_save = int(y.data)

            x = Variable(x[0].type(torch.FloatTensor).cuda())
            y_pre = net(x)
            y_pre_v = F.softmax(y_pre, dim=1).data.cpu().numpy()[0, 1]
            y_pre_v = float(y_pre_v)

            pid_result_dict['pid'].append(pid)
            pid_result_dict['slice_ins'].append(ins)
            pid_result_dict['label'].append(label_save)
            pid_result_dict['pre'].append(y_pre_v)
                
            torch.cuda.empty_cache()

    label_array = np.array(pid_result_dict['label'])
    pre_array = np.array(pid_result_dict['pre'])

    auc = roc_auc_score(label_array, pre_array)
    print('AUC: %.4f'%(auc))

    with open(save_output_folder + 'Result_%.4f.json'%auc, 'w') as f:
        json.dump(pid_result_dict, f, indent=2)

if __name__ == '__main__':
    import fire

    fire.Fire()
