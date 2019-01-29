# Extending Pretrained Networks for Segmentation

Class-incremental learning for segmentation in a lifelong learning scenario. 

The code here implements the work proposed by Ozdemir et. al. on class-incremental learning for segmentation. 

Currently, the workflow is being refactored to benefit from TF 1.12 (mainly migration to tensorflow.keras). Please report any issues/bugs! 

# LwfSeg/AeiSeg
If you use this repository, please consider referring to the following paper:
```
@article{ozdemir2018extending,
  title={Extending Pretrained Segmentation Networks with Additional Anatomical Structures},
  author={Ozdemir, Firat and Goksel, Orcun},
  journal={arXiv preprint arXiv:1811.04634},
  year={2018}
}
```
# CoRiSeg
If you use this repository, please consider referring to the following paper:
```
@InProceedings{ozdemir2018learn,
author="Ozdemir, Firat
and Fuernstahl, Philipp
and Goksel, Orcun",
title="Learn the New, Keep the Old: Extending Pretrained Models with New Anatomy and Images",
booktitle="Medical Image Computing and Computer Assisted Intervention -- MICCAI 2018",
year="2018",
publisher="Springer International Publishing",
address="Cham",
pages="361--369",
isbn="978-3-030-00937-3"
}
```
The code is developed by Firat Ozdemir `ozdemirf@vision.ee.ethz.ch`, [Computer-assisted Applications in Medicine](http://www.caim.ee.ethz.ch/), Computer Vision Laboratory, ETH Zurich.
