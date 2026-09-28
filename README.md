# ARTEMIDE

This repository contains the `Python` code implementing `ARTEMIDE` (ARcs in clusTErs using Mask r-cnn IDEntifier), a `pytorch` Mask R-CNN (contained in the library `torchvision`, using `torch==2.0.1` and `torchvision==0.15.2`) for detecting bright gravitationally lensed arcs in galaxy clusters, developed in [this paper](https://www.aanda.org/articles/aa/abs/2026/07/aa57590-25/aa57590-25.html) ([arXiv version](https://arxiv.org/abs/2511.03064)).

- _Reference Paper_: [Euclid Quick Data Release (Q1). Searching for giant gravitational arcs in galaxy clusters with mask region-based convolutional neural networks](https://www.aanda.org/articles/aa/abs/2026/07/aa57590-25/aa57590-25.html).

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

The notebook containing all the relevant code for training/inference/data analysis is `mask_rcnn_astro_T2_0_TV15_2.ipynb`. Everything there is well documented.

## Other
If you have any question or you are interested in contributing do not hesitate to contact the authors.

Please cite the following associated paper if you use this code in your work:
```
@ARTICLE{2026A&A...711A.156E,
       author = {{Euclid Collaboration} and {Bazzanini}, L. and {Angora}, G. and {Bergamini}, P. and {Meneghetti}, M. and {Rosati}, P. and {Acebron}, A. and {Grillo}, C. and {Lombardi}, M. and {Ratta}, R. and {Fogliardi}, M. and {Di Rosa}, G. and {Abriola}, D. and {D'Addona}, M. and {Granata}, G. and {Leuzzi}, L. and {Mercurio}, A. and {Palencia}, J.~M. and {Schuldt}, S. and {Vanzella}, E. and {Tortora}, C. and {Altieri}, B. and {Andreon}, S. and {Auricchio}, N. and {Baccigalupi}, C. and {Baldi}, M. and {Balestra}, A. and {Bardelli}, S. and {Battaglia}, P. and {Biviano}, A. and {Branchini}, E. and {Brescia}, M. and {Camera}, S. and {Ca{\~n}as-Herrera}, G. and {Capobianco}, V. and {Carbone}, C. and {Carretero}, J. and {Castellano}, M. and {Castignani}, G. and {Cavuoti}, S. and {Cimatti}, A. and {Colodro-Conde}, C. and {Congedo}, G. and {Conversi}, L. and {Copin}, Y. and {Costille}, A. and {Courbin}, F. and {Courtois}, H.~M. and {Cropper}, M. and {Da Silva}, A. and {Degaudenzi}, H. and {De Lucia}, G. and {Dole}, H. and {Dubath}, F. and {Duncan}, C.~A.~J. and {Dupac}, X. and {Dusini}, S. and {Escoffier}, S. and {Fabricius}, M. and {Farina}, M. and {Farinelli}, R. and {Faustini}, F. and {Ferriol}, S. and {Finelli}, F. and {Frailis}, M. and {Franceschi}, E. and {Fumana}, M. and {Galeotta}, S. and {George}, K. and {Gillard}, W. and {Gillis}, B. and {Giocoli}, C. and {Gracia-Carpio}, J. and {Grazian}, A. and {Grupp}, F. and {Guzzo}, L. and {Haugan}, S.~V.~H. and {Hoar}, J. and {Holmes}, W. and {Hook}, I.~M. and {Hormuth}, F. and {Hornstrup}, A. and {Jahnke}, K. and {Jhabvala}, M. and {Joachimi}, B. and {Keih{\"a}nen}, E. and {Kermiche}, S. and {Kiessling}, A. and {Kilbinger}, M. and {Kubik}, B. and {Kunz}, M. and {Kurki-Suonio}, H. and {Laureijs}, R. and {Le Brun}, A.~M.~C. and {Le Mignant}, D. and {Ligori}, S. and {Lilje}, P.~B. and {Lindholm}, V. and {Lloro}, I. and {Mainetti}, G. and {Maino}, D. and {Maiorano}, E. and {Mansutti}, O. and {Marggraf}, O. and {Martinelli}, M. and {Martinet}, N. and {Marulli}, F. and {Massey}, R.~J. and {Medinaceli}, E. and {Mei}, S. and {Melchior}, M. and {Mellier}, Y. and {Merlin}, E. and {Meylan}, G. and {Mora}, A. and {Moresco}, M. and {Moscardini}, L. and {Neissner}, C. and {Niemi}, S.-M. and {Padilla}, C. and {Paltani}, S. and {Pasian}, F. and {Pedersen}, K. and {Percival}, W.~J. and {Pettorino}, V. and {Pires}, S. and {Polenta}, G. and {Poncet}, M. and {Popa}, L.~A. and {Pozzetti}, L. and {Raison}, F. and {Renzi}, A. and {Rhodes}, J. and {Riccio}, G. and {Romelli}, E. and {Roncarelli}, M. and {Saglia}, R. and {Sakr}, Z. and {S{\'a}nchez}, A.~G. and {Sapone}, D. and {Sartoris}, B. and {Schneider}, P. and {Schrabback}, T. and {Secroun}, A. and {Seidel}, G. and {Serrano}, S. and {Simon}, P. and {Sirignano}, C. and {Sirri}, G. and {Stanco}, L. and {Steinwagner}, J. and {Tallada-Cresp{\'\i}}, P. and {Taylor}, A.~N. and {Tereno}, I. and {Tessore}, N. and {Toft}, S. and {Toledo-Moreo}, R. and {Torradeflot}, F. and {Tutusaus}, I. and {Valentijn}, E.~A. and {Valenziano}, L. and {Valiviita}, J. and {Vassallo}, T. and {Verdoes Kleijn}, G. and {Veropalumbo}, A. and {Wang}, Y. and {Weller}, J. and {Zacchei}, A. and {Zamorani}, G. and {Zucca}, E. and {Ballardini}, M. and {Bolzonella}, M. and {Bozzo}, E. and {Burigana}, C. and {Cabanac}, R. and {Calabrese}, M. and {Cappi}, A. and {Di Ferdinando}, D. and {Escartin Vigo}, J.~A. and {Hartley}, W.~G. and {Mart{\'\i}n-Fleitas}, J. and {Matthew}, S. and {Mauri}, N. and {Metcalf}, R.~B. and {Pezzotta}, A. and {P{\"o}ntinen}, M. and {Risso}, I. and {Scottez}, V. and {Sereno}, M. and {Tenti}, M. and {Viel}, M. and {Wiesmann}, M. and {Akrami}, Y. and {Andika}, I.~T. and {Anselmi}, S. and {Archidiacono}, M. and {Atrio-Barandela}, F. and {Aubourg}, E. and {Bertacca}, D. and {Bethermin}, M.},
        title = "{Euclid Quick Data Release (Q1): XXXVII. Searching for giant gravitational arcs in galaxy clusters with mask region-based convolutional neural networks}",
      journal = {\aap},
     keywords = {gravitational lensing: strong, techniques: image processing, galaxies: clusters: general, Cosmology and Nongalactic Astrophysics, Astrophysics of Galaxies, Instrumentation and Methods for Astrophysics},
         year = 2026,
        month = jul,
       volume = {711},
          eid = {A156},
        pages = {A156},
          doi = {10.1051/0004-6361/202557590},
archivePrefix = {arXiv},
       eprint = {2511.03064},
 primaryClass = {astro-ph.CO},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2026A&A...711A.156E},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
```
