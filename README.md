Datasets

We used a publicly available dataset, which is available for download below:  
* DUO:    https://github.com/chongweiliu/DUO
* UTDAC2020:     https://aistudio.baidu.com/datasetdetail/215376
* TrashCan:    https://conservancy.umn.edu/items/6dd6a960-c44a-4510-a679-efb8c82ebfb7

HDA channel-split wrapper (unofficial reconstruction)

The released DAttention.py is the plain deformable attention block, without the channel-split wrapper shown in Figure 4 of the paper. HDA.py is a reconstruction of that wrapper based on Figure 4: the input is split into two equal channel halves, and each half goes through a 3x3 Conv, its own DAttention block and another 3x3 Conv. The halves are concatenated and passed through a final 1x1 Conv. It is not the authors' original code. It omits the initial CBS block and the residual additions shown in the figure.

Like DAttention, HDA has to be added to the module file that defines DAttention and registered in ultralytics/nn/tasks.py.

Usage in a YOLOv8n config (replaces the last C2f; ESPPF replaces SPPF):

```yaml
  - [-1, 1, HDA, [256, [20, 20]]]   # use [40, 40] for 1280 px input
  - [-1, 1, ESPPF, [1024, 5]]
```

Results on UTDAC2020 (YOLOv8n, single runs, mAP50): 0.835 at 640 px (plain DAttention: 0.833); 0.855 at 1280 px / 100 epochs (baseline 0.853); 0.863 at 1280 px trained to convergence.
