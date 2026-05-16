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
