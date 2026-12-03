# tcm-l1-net

A neural-network approach to classifying **Traditional Chinese Medicine (TCM)** samples from multi-sensor feature data.

> ⚠️ **Work in progress.** This project is under active development and is **not yet complete**. 

---

## Status

- **Started:** 29 November 2026
- **Current stage:** Early development. Data pipeline and baseline training in place; tuning and evaluation ongoing.

## Overview

The dataset consists of **600 samples** across **12 TCM categories** (50 samples each), with **128 features per sample** derived from **8 features × 16 sensors**.

The goal is to train a neural network that classifies a sample into one of the 12 categories, and to explore regularised architectures (hence the "L1" in the name) that generalise well on this small dataset.

## Data Source

The data used in this project comes from:

> Xianghao Zhan; Xiaoqing Guan; Rumeng Wu, 2018, *"Discrimination of Traditional Chinese Medicines of Different Categories and From Different Locations Based on Electronic Nose"*, https://doi.org/10.18170/DVN/DI6T0M, Peking University Open Research Data Platform, V1.

**Project goal:** This repository is an independent effort to **enhance and explore new methodologies** on top of the original work e.g., alternative network architectures, regularization strategies, and evaluation protocols. It is **not** a reproduction of the original paper and does not claim to supersede it. Any results here should be read as exploratory extensions, not as corrections to the original study.

Please cite the original dataset and paper if you use this data:

```bibtex
@data{DVN/DI6T0M_2018,
  author    = {Zhan, Xianghao and Guan, Xiaoqing and Wu, Rumeng},
  title     = {Discrimination of Traditional Chinese Medicines of Different Categories and From Different Locations Based on Electronic Nose},
  publisher = {Peking University Open Research Data Platform},
  year      = {2018},
  version   = {V1},
  doi       = {10.18170/DVN/DI6T0M},
  url       = {https://doi.org/10.18170/DVN/DI6T0M}
}
