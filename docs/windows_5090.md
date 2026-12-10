# 在 Windows + RTX 5090 上跑剩下的实验

这台机器负责跑 Colab 之外的实验：消融（不加类别权重）、32 帧 × 160 像素的大输入、两个额外的随机种子。
所有命令都在 **PowerShell** 里运行。全程不会用到测试集。

## 1. 安装（只需一次，约 20 分钟）

1. 把 **NVIDIA 驱动**更新到最新版（RTX 5090 需要 570 或更新的驱动）。在 PowerShell 里运行 `nvidia-smi`，能看到 5090 就说明驱动正常。
2. 安装 **Python 3.11**（https://www.python.org/downloads/ ）。安装时**勾选 "Add python.exe to PATH"**。
3. 安装 **Git**（https://git-scm.com/download/win ），全部用默认选项。
4. 下载代码，并建立独立的 Python 环境。**路径里不能有中文**，OpenCV 在 Windows 上读不了中文路径下的视频：

```powershell
cd D:\
git clone https://github.com/he257743/badminton-stroke-recognition badminton
cd D:\badminton
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

如果最后一行报"无法加载，因为在此系统上禁止运行脚本"，先运行 `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`，选 Y，再运行一次。

5. 安装 PyTorch。**必须用 CUDA 12.8 版本**，旧版本不支持 5090：

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install opencv-python numpy pandas matplotlib
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

最后一行应该输出类似 `2.x.x+cu128 True NVIDIA GeForce RTX 5090`。

## 2. 放数据（约 5 分钟）

1. 把 `VideoBadminton_Dataset.zip` 拷到 `D:\badminton\`，然后解压到 `data` 文件夹：

```powershell
Expand-Archive VideoBadminton_Dataset.zip -DestinationPath data
dir data\VideoBadminton_Dataset
```

应该能看到 18 个文件夹，从 `00_Short Serve` 到 `17_Short Flat Shot`。

2. 从 Google Drive 下载 `badminton_project/data/pose/players.npz`，放到 `D:\badminton\data\pose\players.npz`。没有 `pose` 文件夹就新建一个。这是 Colab 已经算好的球员和关键点检测结果，**不用重新检测**。

## 3. 开始跑

```powershell
cd D:\badminton
.\.venv\Scripts\Activate.ps1
python scripts\run_experiments.py --list
python scripts\run_experiments.py
```

`--list` 只显示计划，不运行；第二条命令按顺序运行所有还没完成的步骤：

| 顺序 | 步骤 | 内容 | 5090 上大约耗时 |
|---|---|---|---|
| 1 | prep | 生成两种尺寸的球员裁剪缓存（128 和 180 像素） | 10–15 分钟 |
| 2 | ablation | 不加类别权重，训练姿态模型和 RGB 模型，然后做融合 | 20 分钟 |
| 3 | bigger | 32 帧 × 160 像素的 R(2+1)D | 40–60 分钟 |
| 4 | seeds | 主设置换两个随机种子各训练一次 | 30 分钟 |

- 中途断了（关机、报错、按了 Ctrl+C）都没关系，重新运行 `python scripts\run_experiments.py`，已经完成的步骤会自动跳过。
- 如果报 `CUDA out of memory`，改用 `python scripts\run_experiments.py --bs 8`。
- 只想先跑某一组，可以用 `--only ablation`（或 `bigger`、`seeds`）。
- 每一步的输出都保存在 `runs\log_<步骤名>.txt`。

## 4. 跑完以后

把 `D:\badminton\runs` 文件夹整个压缩，发给何泓毅或者传到 Google Drive。里面的 `metrics_val.json`、`per_class_val.csv` 和 `confusion_val.png` 是写论文要用的结果。`best.pt` 是模型权重，以后要放到 GitHub Releases，也请保留。
