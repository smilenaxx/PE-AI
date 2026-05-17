<img width="432" height="25" alt="image" src="https://github.com/user-attachments/assets/335ef272-47c8-4116-9880-b15184d2dbf3" /># AI-assisted CTPA interpretation for pulmonary embolism with large-scale multicohort validation and a multi-reader study
Pengxin Yu, et al.

## Stage 1 - Backbone selection
**Run the training and validation from the `code_backbone` directory**

### Training Command
```bash
python train.py train --path_key Backbone --target CNP --model convnext_tiny --net_idx CNT_BS128_S384
```
### Validation Command
```bash
python val.py val --path_key Backbone --target CNP --model convnext_tiny --net_idx CNT_BS128_S384
```
### Key Defaults
The default settings are defined in `param.txt`. Command-line arguments override the corresponding values in `param.txt`.
- target: **CNP** means no pretrain; **CP** means pretrain

## Stage 2 - Model Pre-training
**Run the training from the `code_pretrain` directory**
### Pre-training Command
```bash
python train.py train --path_key PT --target MAEsc --net_idx CNT_M60 --model convnext_tiny --mask 0.6
```
### Key Defaults
The default settings are defined in `param.txt`. Command-line arguments override the corresponding values in `param.txt`.
- mask: `0.2` / `0.4` / `0.6` / `0.8` means mask ratio

### Outputs
- Encoder checkpoint: `../model/PT_Encoder/<net_idx>/`

## Stage 3 - Model Fine-tuning
**Run PE-AI fine-tuning, validation, and testing from the `code_sequence` directory**

### Fine-tuning Command
```bash
python train.py train --path_key RSPECT --target MT --model M60 --net_idx CNT_M60
```

### Validation Command
```bash
python val.py val --path_key RSPECT --target MT --model M60 --net_idx CNT_M60
```

### Internal Test Command
```bash
python test.py test --path_key RSPECT --target MT --model M60 --net_idx CNT_M60
```

### External US Test Command
```bash
python test_EX_US.py test --path_key RSPECT --target MT --model M60 --net_idx CNT_M60
```

### Key Defaults
The default settings are defined in `param.txt`. Command-line arguments override the corresponding values in `param.txt`.
- Sequence length: `48`.
- Minimum positive slices for preferred positive window sampling: `2`.

### Outputs
- Training checkpoints: `../model/<path_key>_<target>/<net_idx>/`
- Validation results: `../val/<path_key>_<target>/<net_idx>/`
- Internal test results: `../test_IN/<path_key>_<target>/<net_idx>/`
- US external test results: `../test_EX/<path_key>_<target>/<net_idx>/US/`

## Notes
### RSPECT
- `../config/RSPECT_dict.json` is the complete train/validation/test split output for the included RSPECT cohort.
- Other `../config/RSPECT_*` files are examples. The information in these files can be obtained from the original RSPECT dataset.
- `../data/RSPECT/` contains example data files and matches the image data path used by the code.

### US-Public
- `../config/CLS_info_US.json` contains included RadFusion cases, with labels derived from the original RadFusion dataset.
- `../data/data_RadFusion/` contains example data files and matches the image data path used by the code.

## Reference
[**RSPECT**] Colak, E. et al. The RSNA pulmonary embolism CT dataset. Radiol. Artif. Intell. 3, e200254 (2021).  
[**RadFusion**] Zhou, Y. et al. RadFusion: benchmarking performance and fairness for multimodal pulmonary embolism detection from CT and EHR. Preprint at https://arxiv.org/abs/2111.11665 (2021).  
[**Backbone**] Liu, Z. et al. A ConvNet for the 2020s. In Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition 11976–11986 (2022).  
[**Pre-train**] Tian, K. et al. Designing BERT for convolutional networks: sparse and hierarchical masked modeling. In Proc. International Conference on Learning Representations (2023)  
[**implementation**] Wightman, R. PyTorch Image Models. GitHub https://github.com/rwightman/pytorch-image-models (2019).
