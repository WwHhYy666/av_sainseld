# Environment

The runnable environment name is `av_sai_seld`.

It is registered at:

```text
/home/dcase_task3/miniconda3/envs/av_sai_seld
```

This environment is a named link to the original environment that produced the copied results:

```text
/home/yishuoyang/anaconda3/envs/audio_visual_seld_dcase2023
```

The direct conda clone was attempted first, but the environment copy became stuck in filesystem I/O. The current named environment link avoids changing package versions while still allowing:

```bash
conda activate av_sai_seld
```

A conda activation hook was added under `/home/dcase_task3/miniconda3/etc/conda/activate.d/` so that activating `av_sai_seld` prepends the environment `lib/` directory to `LD_LIBRARY_PATH`.

Verified key versions:

```text
Python      3.10.20
torch       2.11.0+cu128
torchvision 0.26.0+cu128
numpy       2.2.6
scipy       1.15.2
matplotlib  3.10.8
tqdm        4.65.2
Pillow      10.4.0
sklearn     1.7.2
soundfile   0.13.1
librosa     0.11.0
CUDA visible to torch: yes, verified on this machine
```

The wrapper scripts also prepend the environment `lib/` directory to `LD_LIBRARY_PATH`; keep that behavior for `cv2` and `matplotlib` binary extensions.
