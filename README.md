<h1 align="center">
  <a href="https://arxiv.org/abs/2610.15522"><img src="assets/arxiv.svg" alt="arXiv:2610.15522"></a>
  Gaussian Neural Field Transformer for Efficient Camera-based Occupancy Prediction
</h1>

<p align="center">
  Guangcheng Chen &nbsp;·&nbsp; Li He &nbsp;·&nbsp; Hong Zhang
</p>

<p align="center">
  Southern University of Science and Technology, Shenzhen, China<br>
  Shenzhen Key Laboratory of Robotics and Computer Vision
</p>

<p align="center">
  <img src="assets/intro.png" width="507" alt="GNFormer inputs, Gaussian neural fields, predicted voxels, and ground truth on nuScenes-SurroundOcc, SSCBench-KITTI-360, and Occ-ScanNet">
</p>

The code is currently being organized and reviewed.

The aggregation operations for GMM and GOF are implemented in [torch_gmm](https://github.com/GCChen97/torch_gmm).

## License

GNFormer is available under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE).
Section 2 excludes Anthropic and other parties defined there from the license grant.

## Citation

```bibtex
@misc{chen2026gnformer,
  title         = {{GNFormer}: Gaussian Neural Field Transformer for Efficient Camera-based Occupancy Prediction},
  author        = {Guangcheng Chen and Li He and Hong Zhang},
  year          = {2026},
  eprint        = {2610.15522},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2610.15522}
}
```
