MedSegLab-Keras


A classic experimental framework for medical image segmentation built on Keras/TensorFlow,
integrating mainstream U-Net variants, residual attention mechanisms, non-local modeling,
and hybrid volumetric learning architectures for medical visual analysis.

---
Overview
MedSegLab-Keras is a comprehensive research-oriented experimental framework for medical image segmentation. Differing from trivial U-Net replication projects, this repository systematically implements and integrates classic and mainstream advanced segmentation architectures, covering core and high-performance designs widely adopted in medical image analysis research.
The framework is primarily tailored for multi-modal MRI brain tumor segmentation (BraTS benchmark series) and general volumetric medical image segmentation tasks. It aggregates canonical technical paradigms in the field, including residual learning, global attention modeling, adaptive convolution feature fusion, and hybrid 2D/3D encoder-decoder structures, serving as a complete experimental platform for medical segmentation algorithm research and validation.

---
Key Features
- Standard multi-modal MRI segmentation pipeline (T1/T1ce/T2/FLAIR)
- Full-spectrum implementation of vanilla U-Net and advanced improved variants
- Residual encoder-decoder architecture with stable skip connection feature propagation
- Non-local self-attention module for long-range global spatial dependency modeling
- Spatial & channel dual attention mechanism for adaptive feature fusion
- Selective kernel convolution with dynamic adaptive receptive field aggregation
- Hybrid 2D/3D volumetric segmentation network for 3D medical data analysis
- Professional evaluation system based on Dice loss and Hausdorff distance
- Native support for NIfTI medical image reading, preprocessing and volume reconstruction
- One-stop pipeline for model training, validation, inference, visualization and result export

---
Repository Structure
.
├── train.py                     # End-to-end model training pipeline
├── test.py                      # Unified testing and quantitative evaluation
├── predict.py                   # 3D volumetric segmentation inference
├── predict_validation.py        # Validation set prediction & metric verification
├── networks.py                  # Core residual attention U-Net implementation
├── non_local.py                 # Non-local self-attention module
├── unetmodel.py                 # 3D volumetric U-Net segmentation network
├── model_unet.py                # Standard vanilla U-Net baseline
├── model_unet1.py               # Lightweight optimized U-Net variant
├── model_sresunet.py            # Structured residual enhanced U-Net
├── model_spacha.py              # Spatial attention guided segmentation network
├── model_ssh.py                 # Selective kernel + hybrid attention fusion architecture
├── resunset2.py                 # Residual decoder refinement segmentation model
├── show_different_color_segmentation.py  # Medical segmentation visualization tool
└── README.md


---
Implemented Architectures
This repository integrates multiple mainstream classic architectures that are still widely used in current medical image segmentation research, covering baseline models, residual optimization, attention enhancement, global modeling and 3D volumetric segmentation:
File
Description
model_unet.py
Standard vanilla U-Net baseline model
model_unet1.py
Lightweight simplified U-Net variant for fast verification
model_sresunet.py
Structured residual U-Net with deep feature residual propagation
model_spacha.py
Spatial attention-enhanced encoder-decoder segmentation network
model_ssh.py
Multi-scale selective kernel + hybrid attention fusion architecture
non_local.py
Non-local self-attention block for global context modeling
networks.py
Residual attention U-Net, core high-performance segmentation architecture
unetmodel.py
3D volumetric U-Net for brain tumor volumetric segmentation

---
Data & Preprocessing
The framework is specially optimized for BraTS-series multi-modal brain MRI segmentation tasks:
- Support four mainstream MRI modalities: T1, T1ce, T2, FLAIR
- Native compatibility with standard medical NIfTI formats: .nii / .nii.gz
- Built-in slice-wise intensity normalization and modal distribution calibration
- Multi-modal feature fusion and adaptive patch sampling strategy
- End-to-end 3D volume reconstruction from 2D slice predictions

---
Training Pipeline
Start model training with a single command:
python train.py

Integrated training configurations and strategies:
- Dice loss optimization, suitable for imbalanced medical segmentation tasks
- SGD optimizer with momentum for stable model convergence
- Online adaptive data augmentation for medical images
- Multi-modal patch-based training mechanism
- Automatic model checkpoint saving and optimal model retention
- TensorBoard real-time training log recording and visualization

---
Inference & Evaluation
Run batch inference and validation evaluation:
python predict.py
python predict_validation.py

Core inference and evaluation capabilities:
- Full brain volume automatic segmentation and prediction
- Accurate 3D volume reconstruction from 2D slice prediction results
- Quantitative evaluation: Dice Score & Hausdorff Distance
- Standard NIfTI format segmentation result export
- Validation set batch verification and result statistics

---
Visualization Tool
Visualize multi-modal MRI and segmentation results:
python show_different_color_segmentation.py

Visualization functions:
- Colorized overlay display of segmentation masks and original images
- Multi-modal MRI slice contrast visualization
- Fine-grained rendering of prediction boundaries and regions
- High-quality local export of slice-level segmentation results

---
Core Research Modules
Non-local Attention
Break the receptive field limitation of traditional local convolutions, capture long-range spatial dependencies of medical lesion regions, and enhance global feature modeling capability.
Selective Kernel Convolution
Adopt multi-branch convolution fusion mechanism, dynamically adjust receptive field size according to input features, and adaptively capture multi-scale lesion information.
Residual Attention U-Net
Combine residual learning to solve deep network degradation problems, and use attention mechanisms to screen effective features, suppress background noise, and improve lesion segmentation accuracy.
3D Volumetric Segmentation
Integrate 2D slice feature extraction and 3D spatial context modeling, adapt to the inherent volumetric characteristics of medical MRI data, and improve overall segmentation continuity.

---
Project positioning
This framework aggregates classic and universally applicable technical paradigms in the field of medical image segmentation. The involved network architectures and algorithm modules are still mainstream baseline and innovative reference schemes for current medical segmentation research. This project is suitable for academic research, algorithm innovation verification, and medical image analysis learning, providing a complete and reliable experimental baseline for related tasks.

---
Requirements
Install dependent environments with one click:
pip install tensorflow keras numpy SimpleITK scikit-image matplotlib

Recommended environment configuration:
- Python 3.7+
- TensorFlow 1.x / Early TensorFlow 2.x
- Keras (legacy version)
- SimpleITK (for NIfTI medical image processing)

---
Citation
If you use this framework for your research and experiments, please cite:
Author: Haijian Shao et al. Google Scholar: https://scholar.google.com/citations?user=d3mvChQAAAAJ&hl=en


---
License
This project is released under the MIT License.
