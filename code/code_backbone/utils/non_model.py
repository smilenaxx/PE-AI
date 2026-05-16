# import json
import torch
import sys

################################## For config ##################################
def read_kwargs(kwargs):
    if 'path_key' not in kwargs:
        print('Error: no path key')
        sys.exit()

    if 'model' not in kwargs:
        print('Error: no model')
        sys.exit()

    if 'net_idx' not in kwargs:
        print('Error: no net idx')
        sys.exit()

    return kwargs

def update_kwargs(init_model_path, kwargs):
    try:
        save_dict = torch.load(init_model_path, map_location=torch.device('cpu'), weights_only=False)
    except:
        save_dict = torch.load(init_model_path, map_location=torch.device('cpu'))
    config_dict = save_dict['config_dict']
    del save_dict

    config_dict.pop('gpu_idx')
    config_dict['mode'] = 'test'

    if 'val_bs' in kwargs:
        config_dict['val_bs'] = kwargs['val_bs']

    return config_dict
