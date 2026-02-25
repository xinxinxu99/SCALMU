This repository contains the SCALMU framework for HSI-MSI Data fusion, as introduced in our paper *“SCALMU: Synthetically-trained Coupling of Adaptive Learned Multiplicative Updates for Hyperspectral-Multispectral Fusion”* by X. Xu, Y. Gousseau, C. Kervazo, and S. Ladjal (Télécom Paris, Institut Polytechnique de Paris).  


## Requirements

The original implementation was developed with:
- Python 2.7  
- PyTorch 0.3.1  
- CUDA 9.0  

If you port the code to a more recent environment, make sure to update all dependencies consistently (PyTorch, CUDA, and any auxiliary libraries).


## Training

After generating the synthetic dataset, train the MCNet-DL super-resolution network with:

```
python ./SCALMU/Main_SCALMU.py
```

## Testing

To evaluate a trained model on the synthetic or real hyperspectral data, run:

```.
python ./SCALMU/Test.py
```



If you use this code in your research, please cite:  

```.

```
