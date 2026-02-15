# Solar Magnetogram Prediction with Physics-Constrained Deep Learning

This repository contains the implementation of a deep learning model for short-term (12-hour) prediction of solar active region vector magnetic field evolution, combining dynamic active region masks with multi-parameter physics constraints.

## Overview

The model predicts the evolution of all three vector magnetic field components (Br, Bp, Bt) using:
- Dynamic active region masks for enhanced attention on strong-field cores
- Physics-inspired diagnostic features (unsigned flux, Lorentz force proxy, shear angle, field gradients)
- Spatiotemporal LSTM architecture with motion modeling

## Project Structure

```
magnetic_predict/
├── core/
│   ├── data_provider/
│   │   ├── solar_magnetogram.py    # Data loading and preprocessing for solar magnetograms
│   │   ├── datasets_factory.py     # Dataset factory
│   │   ├── flip_rotate.py          # Data augmentation
│   │   └── split_test_data_fits.py # Test data splitting utilities
│   ├── layers/
│   │   ├── MotionGRU.py                              # Motion modeling GRU layer
│   │   ├── RealtimePhysicsLayer.py                   # Physics-inspired feature computation
│   │   └── SpatioTemporalLSTMCell_Motion_Highway.py  # Spatiotemporal LSTM cell
│   ├── models/
│   │   ├── model_factory.py        # Model factory
│   │   └── MotionRNN_PredRNN.py    # Main prediction model
│   ├── utils/
│   │   ├── metrics.py              # Evaluation metrics
│   │   └── preprocess.py           # Data preprocessing utilities
│   └── trainer.py                  # Training and testing logic
├── run.py                          # Main entry point
├── train.sh                        # Training script
├── test.sh                         # Testing script
└── README.md                       # This file
```

## Requirements

- Python 3.7+
- PyTorch 1.8+
- NumPy
- OpenCV
- Astropy (for FITS file handling)
- PIL

## Data Format

The model expects SDO/HMI SHARP vector magnetogram data in FITS format with the following naming convention:
```
hmi.sharp_cea_720s.{AR_NUM}.{TIMESTAMP}_TAI.{COMPONENT}.fits
```

Where:
- `AR_NUM`: Active region number
- `TIMESTAMP`: Format YYYYMMDD_HHMMSS
- `COMPONENT`: Br (radial), Bp (poloidal), or Bt (toroidal)

## Usage

### Training

Edit `train.sh` to set your data paths and hyperparameters, then run:
```bash
bash train.sh
```

Key parameters:
- `--dataset_name`: Use `solar_magnetogram` for solar magnetogram data
- `--train_data_paths`: Path to training data directory
- `--valid_data_paths`: Path to validation data directory
- `--input_length`: Number of input frames (default: 12)
- `--total_length`: Total sequence length including prediction (default: 24)
- `--img_width`: Image width/height (default: 128)
- `--img_channel`: Number of channels (4: Br, Bp, Bt, mask)

### Testing

Edit `test.sh` to set your test data path and model checkpoint, then run:
```bash
bash test.sh
```

## Model Architecture

The model uses a spatiotemporal LSTM architecture with:
- 4 stacked SpatioTemporalLSTMCell layers (hidden dims: 128, 64, 64, 64)
- Motion modeling via MotionGRU modules between layers
- Physics-inspired feature conditioning via RealtimePhysicsLayer
- Dynamic mask supervision for active region cores

## Physics Constraints

The model incorporates five physics-inspired diagnostic features:
1. **Lorentz force proxy**: Magnetic pressure/energy density (Br² + Bp² + Bt²)
2. **Unsigned flux**: |Br|
3. **Shear angle proxy**: arccos(|Br| / (|Br| + √(Bp² + Bt²)))
4. **Radial gradient**: |∇Br|
5. **Horizontal gradient**: |∇Bh|

## Citation

If you use this code in your research, please cite:

```bibtex
@article{zhou2024physics,
  title={Physics-Constrained Deep Learning for Short-Term Prediction of Solar Active Region Vector Magnetic Field Evolution},
  author={Zhou, Yuqing and Liu, Hui and Jin, Zhenyu and Ji, Kaifan and Li, Yuyang and Zou, Sizhong and Lin, Jiaben and Shao, Mingfu and Huang, Zhuoheng},
  journal={Solar Physics},
  year={2024}
}
```

## License

MIT License

## Authors

- Zhou Yuqing (zhouyuqing@ynao.ac.cn)
- Liu Hui (liuhui@ynao.ac.cn) - Corresponding author
- Jin Zhenyu (jinzhenyu@ynao.ac.cn)
- Ji Kaifan (jkf@ynao.ac.cn)
- Li Yuyang
- Zou Sizhong
- Lin Jiaben
- Shao Mingfu
- Huang Zhuoheng

Yunnan Observatories, Chinese Academy of Sciences

## Acknowledgments

This research uses SHARP data from SDO/HMI. The model architecture is adapted from the MotionRNN/PredRNN framework.

