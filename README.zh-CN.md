# MGM-Net：形态引导测量网络

英文全称为 **Morphology-Guided Measurement Network**。本仓库提供模型结构、完整损失函数、训练、评估、图片预测和通用数据准备代码。**数据及预训练权重不随仓库提供。** 权重是训练得到的模型参数，需要使用自己的数据训练后保存。

## 安装与合成演示

需要 Python 3.10 或更新版本、PyTorch 2.6 或更新版本，以及 NumPy、Pillow、PyYAML。PyTorch 是模型所用的计算库；已有兼容的 Conda 环境可以直接使用。没有 PyTorch 时，按 [官方安装说明](https://pytorch.org/get-started/locally/)选择与计算机匹配的版本。

在仓库根目录安装本项目和测试依赖：

```bash
python -m pip install -e ".[test]"
python scripts/generate_synthetic_data.py
python scripts/train.py --config configs/synthetic_cpu.yaml --smoke-test
python scripts/evaluate.py --config configs/synthetic_cpu.yaml --checkpoint runs/synthetic/checkpoints/best.pth --device cpu
python scripts/predict.py --config configs/synthetic_cpu.yaml --checkpoint runs/synthetic/checkpoints/best.pth --input generated/synthetic/images/example_000.png --output-dir runs/predictions --device cpu
```

CPU 指普通处理器。冒烟测试指用一个训练批次和一个验证批次检查流程，保存的参数仅来自合成图像。合成示例由简单几何形状直接生成，只用于检查软件是否能运行。演示配置将基础通道数降为4以减少计算；完整模型在 `configs/mgs_net.yaml` 中使用32个基础通道，分支结构和损失定义相同。

再次运行时请为已存在的生成目录、训练目录或预测结果选择新的输出位置。训练和生成数据入口不会自动删除已有内容。

## 使用自己的数据

按照 [数据格式说明](docs/data-format.md)准备灰度图片、外部 JSON 标注及训练、验证和测试清单，在完整配置中修改 `data.root`。清单文件及清单里的路径都相对于这个数据根目录。类别顺序固定为未焊透、未熔合、气孔、夹渣，背景编号为0。

```bash
python scripts/train.py --config configs/mgs_net.yaml
python scripts/evaluate.py --config configs/mgs_net.yaml --checkpoint runs/mgs_net/checkpoints/best.pth --device cpu --batch-size 1
python scripts/predict.py --config configs/mgs_net.yaml --checkpoint runs/mgs_net/checkpoints/best.pth --input data/user/images --output-dir runs/user_predictions --device cpu
```

显卡训练时，单卡设置 `train.device_ids: [0]`，双卡设置 `[0, 1]`。完整配置默认双卡。没有可用显卡时入口会使用普通处理器；可以显式指定 `--device cpu --batch-size 1` 降低内存需求。

数据加载时将灰度值除以255，不自动缩放图像。通常输入高128、宽256；高宽均需为16的倍数。图片预测入口只需要图片与自己训练的参数文件，输出类别编号图、彩色图和叠加图，不读取标注。

## 表 III 的像素级几何测量

按上文生成测试集预测图。每个模型使用一个目录，保存与原图同尺寸的类别编号图，例如原图 `weld.png` 对应 `weld.png.ids.png`。测试集的文件名须唯一，各模型使用相同的类别编号和命名规则。额外安装的 SciPy 是本流程用于区域匹配和距离计算的工具库。

```bash
python -m pip install "scipy>=1.10"
python scripts/evaluate_geometry.py --config configs/mgs_net.yaml --split test --pred MGM-Net=runs/user_predictions --pred U-Net=runs/unet_predictions --output runs/table3.csv
```

示例比较两个模型。按表 III 的方法比较十个模型时，请在**同一条命令**中写入全部十个 `--pred 模型名=目录` 参数。程序读取标注文件，根据原始几何信息确定形态。每幅图内按类别提取八邻域连通区域，即边或角相接的同类像素归为一个区域。预测与标注须有重叠，一对一匹配先使配对数量最多，再使交并比总和最大。程序仅对全部模型都匹配到的标注缺陷取平均，漏检和未匹配区域不计入几何误差。改变模型组合可能改变测量范围。终端会显示共同匹配数量，缺少样本的指标留空。

| 标注形态 | 指标一 | 指标二 | 指标三 |
|---|---|---|---|
| 点状 | 最大直径平均绝对误差 | 平均质心距离 | 投影面积平均绝对误差 |
| 线状 | 平均宽度平均绝对误差 | 主轴方向平均误差 | 投影面积平均绝对误差 |
| 面状 | 最大直径平均绝对误差 | 平均对称边界距离 | 投影面积平均绝对误差 |

结果按上表顺序写入 CSV 表格，九项误差均越小越好。面积为前景像素数，直径取像素方格角点间的最远距离。水平焊缝的平均宽度为面积除以有前景的列数。主轴方向误差取两轴间的较小夹角。平均对称边界距离（ASSD）使用上下左右四邻域提取内边界，分别求两个方向的最近距离均值后再取平均。长度、面积和角度分别用像素、平方像素和度表示。所有模型应使用相同的标注转像素方法和图像网格。

## 方法与检查

为兼容已有代码和参数文件，保留 `mgs_net` 包名、`MGSNet` 类名和原有配置路径。

- 点状、面状、线状三个分支分别提取不同形态的特征。
- 空间增强学习每个位置的增强程度，仅作用于点状和面状分支的初始输入。
- 门控融合学习每个位置三路特征各占多少权重，并将融合信息传回分支。
- 辅助监督在训练时约束各分支识别相应形态；辅助输出是三个独立的二分类结果。
- 损失函数衡量分类、区域重叠、边界和形态约束的误差，详见 [方法说明](docs/method.md)。

IoU（交并比）和 Dice（重叠系数）都衡量预测区域与标注区域的重合程度。评估先跨图片累计每类像素，再计算指标；均值排除背景及没有真实目标像素的类别。没有前景目标时均值为0。

```bash
python -m pytest -q
python scripts/check_release.py
```

所有测试仅使用人工合成内容。代码按 MIT 许可证提供，允许商用、修改和分发，需保留版权及许可声明。

