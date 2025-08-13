# ARTEMIDE

This repository contains the `Python` code implementing `ARTEMIDE` (ARcs in clusTErs using Mask r-cnn IDEntifier), a `pytorch` Mask R-CNN (contained in the library `torchvision`, using `torch==2.0.1` and `torchvision==0.15.2`) for detecting bright gravitationally lensed arcs in galaxy clusters, developed in [this paper]() ([arXiv version]()).

- _Reference Paper_: []().

- _Corresponding Author_: Lorenzo Bazzanini, University of Ferrara ( `bzzlnz[at]unife[dot]it` )

- _Code Contributors_: L. Bazzanini, G. Angora, M. Fogliardi.

<p align="center">
<img src="artemide.png"  alt="" width = "750" />
</p>


## Table of Contents  
- [Description](#description)  
- [Installation](#installation)  
- [Usage](#usage)
- [Other](#other)


## Description

#TODO

## Installation

To run the code, it is advised to create a self-contained `conda` environment with all the required libraries installed. To create the aformentioned environment (which we called `torch2`) just run the following four lines of code (or follow the instructions in the file `./torch2_env.txt`, which contains also the version of _all_ the installed packages):
```bash
# 1. create the conda environment 
conda create -n torch2 python=3.9

# 2. activate the environment
conda activate torch2

# 3. install all the required libraries (with the required version)
pip install numpy==1.23 matplotlib==3.7 pandas==2.1 pip install seaborn==0.12 scipy==1.11 h5py==3.9 astropy==5.3 astroml==1.0 photutils==1.9 shapely==2.0 opencv-python==4.8 cloudpickle==2.2 pycocotools==2.0 pyregion==2.2 torchinfo==1.8 prettytable==3.9 tqdm scikit-image timm tensorboard ipywidgets # ipykernel
pip3 install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2

# 4. install some extra utilities for VSCode
conda install ipykernel --update-deps --force-reinstall
```


## Usage


```bash
# activate the conda env
conda activate torch2
# run the ...
python ...
```

## Other
If you have any question or you are interested in contributing do not hesitate to contact the authors.

Please cite the following associated paper if you use this code in your work:
```

```
