import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import json
import random

from torchinfo import summary
import torch
from torch import nn
from torch.autograd import Variable
import torch.nn.functional as F
import torch.utils.data as Data
import timm

from config import opt
from utils import non_model, in_model
from make_dataset import train_Dataset, val_Dataset

import numpy as np
from sklearn.metrics import roc_auc_score

from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

import resource
rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (4000, rlimit[1]))

class model_timm(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.model = timm.create_model(opt.model, pretrained=opt.pre_train, num_classes=n_classes)

    def forward(self, x):
        x_pre = self.model(x)
        return x_pre

def train(**kwargs):
    # Setting
    kwargs = non_model.read_kwargs(kwargs)
    opt.load_config('./param.txt')
    config_dict = opt._spec(kwargs)
    
    if opt.target == 'CNP':
        opt.pre_train = False
    elif opt.target == 'CP':
        opt.pre_train = True
    
    # Path
    save_model_folder = '../model/%s_%s/' % (opt.path_key, opt.target) + str(opt.net_idx) + '/'
    save_info_folder = '../info/%s_%s/' % (opt.path_key, opt.target) + str(opt.net_idx) + '/'

    os.makedirs(save_model_folder, exist_ok=True)
    os.makedirs(save_info_folder, exist_ok=True)

    with open(save_info_folder + 'config.json', 'w', encoding='utf-8') as json_file:
        json.dump(config_dict, json_file, ensure_ascii=False, indent=4)

    # Random seed
    GLOBAL_SEED = 2025
    random.seed(GLOBAL_SEED)
    np.random.seed(GLOBAL_SEED)
    torch.manual_seed(GLOBAL_SEED)
    torch.cuda.manual_seed(GLOBAL_SEED)
    torch.cuda.manual_seed_all(GLOBAL_SEED)
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    # GPU
    data_gpu = opt.gpu_idx
    torch.cuda.set_device(data_gpu)

    print('=========== Model Loading ===========')
    net = model_timm(opt.label_length)
    net.cuda()
    print('=========== Model Load Done ===========')

    if opt.mode == 'param':
        summary(net, (1,3,opt.in_s,opt.in_s))
        return

    # Optimizer
    lr = opt.lr
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, net.parameters()), lr=lr, weight_decay=opt.wd)
    print('================== AdamW lr = %.8f ==================' % lr)

    # Loss
    train_criterion = nn.CrossEntropyLoss()

    # Dataloader Setting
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

    # data info
    with open('../config/RSPECT_dict.json', 'r') as f:
        RSPECT_dict = json.load(f)

    info_dict_path = '../config/RSPECT_info.json'
    with open(info_dict_path, 'r') as f:
        pid_info_dict = json.load(f)

    # train set
    train_pid_list = sorted(RSPECT_dict['Train']) * 25
    train_set = train_Dataset(train_pid_list, pid_info_dict)
    train_data_num = len(train_set.img_list)

    r_sampler = Data.RandomSampler(range(train_data_num))
    sampler = in_model.Balance_Batch_Sampler(r_sampler, train_set, opt.train_bs)
    train_batch = Data.DataLoader(dataset=train_set, sampler=sampler, \
                                num_workers=opt.num_workers, worker_init_fn=worker_init_fn)
    print('load train data done, num =', train_data_num)

    # val set
    val_pid_list = sorted(RSPECT_dict['Val'])
    val_slice_list = []
    for pid in val_pid_list:
        val_slice_list += sorted(os.listdir(opt.path_img + pid + '/'))
    val_set = val_Dataset(val_slice_list)
    val_data_num = len(val_set.img_list)
    val_batch = Data.DataLoader(dataset=val_set, batch_size=opt.val_bs, shuffle=False,
                                num_workers=opt.test_num_workers, worker_init_fn=worker_init_fn)
    print('load val data done, num =', val_data_num)

    ###### Task based metric ######
    best_metric = 0
    epoch_save = 0
    base_loss = opt.train_skip
    
    ###### Start Training ######
    for e in range(opt.epoch):
        tmp_epoch = e + opt.start_epoch
        if tmp_epoch > epoch_save + opt.gap_epoch:
            break
        
        net.train()
        train_loss = []

        for return_list in tqdm(train_batch):
            optimizer.zero_grad()
            x, y = return_list

            im = Variable(x.type(torch.FloatTensor).cuda()).squeeze()
            y = y.long().cuda().squeeze()

            if len(im.shape) == 3:
                continue

            # forward
            y_pre = net(im)
            loss = train_criterion(y_pre, y)
            loss.backward()
            optimizer.step()

            train_loss.append(loss.item())
            del y_pre, y, im, loss

        if len(train_loss) == 0:
            continue

        mean_train_loss = float(np.mean(train_loss))
        print('epoch %s, train_loss: %.4f'%(tmp_epoch, mean_train_loss))

        if tmp_epoch % opt.gap_val != 0:
            continue

        if mean_train_loss > base_loss:
            continue

        torch.cuda.empty_cache()

        net = net.eval()

        pre_list = []
        label_list = []
    
        with torch.no_grad():
            for return_list in tqdm(val_batch):
                case_name, x, y = return_list
                case_name = case_name[0]

                x = Variable(x[0].type(torch.FloatTensor).cuda())
                y_pre = net(x)
                y_pre_v = F.softmax(y_pre, dim=1).data.cpu().numpy()[0, 1]

                pre_list.append(y_pre_v)
                label_list.append(int(y.data))

                del x, y_pre
                torch.cuda.empty_cache()

        label_array = np.array(label_list)
        pre_array = np.array(pre_list)

        auc = roc_auc_score(label_array, pre_array)
        print('AUC: %.4f'%auc)

        if auc > best_metric:
            best_metric = max(auc, best_metric)
            epoch_save = tmp_epoch
            save_dict = {
                'net': net,
                'config_dict': config_dict
            }
            torch.save(save_dict, save_model_folder + '%s_Loss_%.4f_AUC_%.4f.pkl'%(str(epoch_save).rjust(3, '0'), mean_train_loss, best_metric))
            del save_dict

            print('====================== model save ========================')

        torch.cuda.empty_cache()

if __name__ == '__main__':
    import fire
    fire.Fire()
