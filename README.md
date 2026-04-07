# DSInC

## Installation

The code was originally tested with Python 3.10.19, CUDA 12.1.
For RTX 5090 / Blackwell-class GPUs, use the 5090 setup script below instead of the older CUDA 12.1 PyTorch pin.

### Recommended 5090 Setup
```
chmod +x setup_env_5090.sh
./setup_env_5090.sh
```

### 0. Create Environment
```
conda create -n hb python=3.10
conda activate hb
cd ..
```

### 1. Installing Dependencies
- We use adjusted versions of [habitat-sim](https://github.com/facebookresearch/habitat-sim) and [habitat-lab](https://github.com/facebookresearch/habitat-lab) as specified below.

- Install habitat-sim:
```
git clone https://github.com/facebookresearch/habitat-sim.git
cd habitat-sim; git checkout tags/challenge-2022; 
pip install -r requirements.txt; 
python setup.py install --headless
cd ..
```

- Install habitat-lab:
```
git clone https://github.com/facebookresearch/habitat-lab.git
cd habitat-lab; git checkout tags/challenge-2022; 
pip install -e .
cd ..
```
<!-- 
- Downgrade numpy to 1.26.4
```
pip install numpy==1.26.4
``` -->

<!-- Back to the current repo, and replace the habitat folder in habitat-lab repo for the multi-robot setting: 

```
mv -r multi-robot-setting/habitat enter-your-path/habitat-lab
``` -->

- Install [pytorch](https://pytorch.org/) according to your system configuration. The code was previously tested on torch v2.5.1, torchvision 0.20.1, but that CUDA 12.1 stack is not suitable for an RTX 5090.
```
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
``` 

- Install [detectron2](https://github.com/facebookresearch/detectron2/) according to your system configuration.
```
python -m pip install 'git+https://github.com/facebookresearch/detectron2.git'
```

### 2. Download HM3D_v0.2 and MP3D datasets

#### Habitat Matterport
Download [HM3D_v0.2](https://aihabitat.org/datasets/hm3d/) and [MP3D](https://niessner.github.io/Matterport/) datasets using the download utility and [instructions](https://github.com/facebookresearch/habitat-sim/blob/main/DATASETS.md).

## Setup
Install other requirements:
```
cd DSInC/
pip install -r requirements.txt
conda install requests
conda install flask
conda install -c conda-forge hydra-core=1.3.2
conda install matplotlib
conda install numpy=1.26.4
```

### Setting up datasets
The code requires the datasets in a `data` folder in the following format (same as habitat-lab):
```
MCoCoNav/
  data/
    scene_datasets/
        hm3d_v0.2/
            val/
            hm3d_annotated_basis.scene_dataset_config.json
            hm3d_annotated_val_basis.scene_dataset_config.json
        mp3d/
    matterport_category_mappings.tsv
    object_norm_inv_perplexity.npy
    versioned_data
    objectgoal_hm3d_v2/
        train/
        val/
        val_mini/
```

## Evaluation
### Start the VLM server:
- In a new terminal 
```
cd ../chrono-vlfm/vlfm/
conda activate cr_vlfm
./scripts/launch_vlm_servers.sh 
```
Use the patched `chrono-vlfm` workspace you already updated for your 5090 setup rather than a fresh unmodified clone.
- In the current temrinal
### Eval 2-robot on HM3D_v0.2: 
```
python eval.py -d ./DSInC_EXP/multi_hm3d_2-robot/  --num_agents 2 --task_config tasks/multi_objectnav_hm3d_2agent.yaml
```
