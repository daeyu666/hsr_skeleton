# HSR Skeleton (HSI-MSI Fusion Super-Resolution)

从 `comparison_experiments`（2026-08~12 最新版本）抽取并整合 `code_template` 通用损失后得到的**遥感高光谱-多光谱融合超分可复用骨架**，不含任何具体网络结构、对比方法、诊断/审校/形变扫描或论文出图脚本。

## 目录结构

```
hsr_skeleton/
├── config.py                # 训练/数据/退化/SRF 配置 dataclass 与 CLI 解析
├── data_loader.py           # 6 数据集冻结划分 + MATLAB v7.3/HDF5 安全读取 + DataLoader
├── srf_utils.py             # 传感器 SRF 读取、重叠波段积分宽度、PCHIP/linear 插值与协议
├── prepare_srf_weights.py   # 预计算并保存 SRF 投影权重矩阵（支持全部 7 组 band_set）
├── inspect_mat.py           # 仅读元数据的 .mat / HDF5 检查工具
├── degradations/            # 可切换空间退化算子（不含错位退化）
│   ├── base.py              # BaseDegradation 抽象接口
│   ├── common.py            # 高斯 PSF、area average、bicubic 等基础算子
│   ├── gaussian_bicubic.py  # 5x5 Gaussian + bicubic 退化
│   └── physical.py          # MTF@Nyquist -> PSF -> 像元面积积分退化
├── losses.py                # 通用光谱/数据一致性损失（改进 2*atan2 SAMLoss + 合并通用损失）
├── metrics.py               # 有参考指标 (PSNR/RMSE/SAM/ERGAS/SSIM/CC) + 通用无参考 HSI-MSI QNR
├── utils.py                 # 随机种子、设备、PyTorch 2.6 安全 checkpoint 存取、日志、CSVLogger
├── main.py                  # 最小入口骨架（串联 config / loader / loss / metrics）
├── models/                  # 放置你自己的模型实现
├── data/
│   ├── raw -> ../comparison_experiments/data/raw  # 软链接（49 GB，未拷贝）
│   ├── srf/                 # 6 套真实传感器 SRF CSV
│   ├── wavelengths/         # 各数据集波长文件
│   ├── splits/              # 6 数据集冻结划分 JSON
│   └── srf_weights/         # 预计算的 SRF 权重
├── tests/                   # 骨架核心单元测试
└── requirements.txt
```

## 与旧 `code_template` / `comparison_experiments` 的取舍

- **保留并采用最新版**：`data_loader.py`、`degradations/`（仅空间退化）、`srf_utils.py`、`config.py`、`metrics.py`（统一 `[0,1]` 评估域）、`utils.py`（PyTorch 2.6 兼容）、`inspect_mat.py`、`data/{srf,wavelengths,splits,srf_weights}`。
- **合并增强**：
  - `losses.py` 使用 `comparison_experiments` 改进后的数值稳定 `SAMLoss`（`2*atan2`），并合并回 `code_template` 的 `SpectralGradientLoss`、`SpectralDirectionLoss`、`NormalizedSpectralL1Loss`、`VisibleSAMLoss`、`SRFRegionSpectralLoss`、`DataConsistencyLoss`（已支持传入 `degradation_operator`）、`BaseHSRLoss`。
  - `metrics.py` 集成并泛化了来自 `augsburg2_wald_qnr.py` 的无参考 `calc_hsi_msi_qnr()`，不再写死 242 波段 / 4 通道 / x3，支持任意波段数、任意整数倍率以及 `numpy`/`torch` 输入。
- **未纳入**：
  - 错位退化（`degradations/misalignment.py`）
  - 方法专属损失（`VQCommitmentLoss`）
  - `comparison/` 下所有具体方法、实验启动器/协议脚本、诊断/形变扫描/论文可视化脚本、产物和原始大图数据拷贝。

## 快速使用

```bash
# 运行骨架核心单元测试
pytest -q

# 检查某个 .mat 文件结构（不读完整数组）
python inspect_mat.py data/raw/Chikusei.mat

# 测试骨架入口与配置解析
python main.py --dataset PaviaU --degradation_mode physical --msi_mode srf
```

> 说明：`data/raw` 目前是软链接指向 `/home/sk2/experiments/comparison_experiments/data/raw`；如果后续把本目录移到别的机器，只需重新指向数据目录或通过 `--data_root` 指定路径即可。
