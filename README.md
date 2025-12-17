# Model Pipeline

本项目提供一个基于PyTorch、Lightning、MONAI、TorchMetrics、W&B的模型管线，用于支持常用的3D医学图像神经网络模型的数据预处理、数据增强、数据加载以及模型训练、验证、测试、预测。

![Model Pipeline](Reference/model_pipeline.png)

以下为各目录代码功能概述。

[TOC]

## 数据部分

### Preprocess

`[1级封装]` 数据预处理管线负责根据文件索引将数据文件载入内存，并在内存中执行各种确定性处理，例如值域规范化（Min-Max，Z-Score）、填充、中心裁剪等，将这些步骤衔接起来成为数据预处理管线。

数据预处理的主要目的是增加数据样本间的一致性，提高数据样本的可比性，控制数值范围以提高训练稳定性。

### Augmentation

`[1级封装]` 数据增强管线负责在内存中执行各种确定性和随机性增强处理，例如随机弹性变换、随机高斯噪声、随机对比度调整、随机掩蔽等，将这些步骤衔接起来成为数据增强管线。数据增强的主要目的是

数据增强的主要目的是①确定性数据增强主要是为了强化对解决问题有利的先验数据特征，以便提升拟合上限；②随机性数据增强主要是为了生成形态、干扰丰富多样的合成样本，以便提升泛化性能。

`复现性` 随机性Augmentation具有状态，它应当能够save & load状态，你需要在上级封装中维护此状态。

### Dataset

`[1级封装]` 数据集管线负责从文件系统读取清单文件，索引样本文件并应用任何可能的数据预处理和数据增强管线，将处理完毕的样本打包向外传递。

`[1级封装]` Dataset自身负责维护数据索引，并使用`[1级封装]` Preprocess和`[1级封装]` Augmentation作为其处理数据的工具。你可以在Dataset里定义`[1级封装]` Preprocess和`[1级封装]` Augmentation，也可以在外部定义它们并作为参数传入（推荐方式，将其与数据集解耦）。

根据清单文件的格式和用途不同，你可能需要定义多个数据集管线。

### DataModule

`[2级封装]` 数据模组（lightning.LightningDataModule）负责维护用于训练、验证、测试、预测的多个`[1级封装]` Dataset，能够为每个数据集完成所需DataLoader的配置并向外传递。因此，DataModule总是接收一个用途参数（训练、验证、测试、预测）和一系列可选的数据集目录、清单文件参数，然后根据目标用途准备恰当的`[1级封装]` Dataset以及任何必要的`[1级封装]` Preprocess和`[1级封装]` Augmentation。

`复现性` `[2级封装]`DataModule具有状态，可能包括随机采样器Sampler、数据加载器DataLoader和Augmentation的状态，它应当能够save & load状态，你需要在上级封装中维护此状态。推荐在`[2级封装]`DataModule中维护`[1级封装]` Augmentation状态。

## 网络部分

### Network

`[1级封装]` 神经网络（torch.nn.Module）在此处定义。

`复现性` `[1级封装]`Network具有状态，它应当能够save & load状态，你需要在上级封装中维护此状态。PyTorch提供了预设接口。

### Loss

`[1级封装]` 损失函数在此处定义，可以定义函数用于计算损失，也可以二次包装现有损失函数（torch.nn.Module）。常用损失函数例如CrossEntrophy（包装）、FocalLoss（需自行定义）。

损失函数决定了优化目标。

### Optimizer

`[1级封装]` 优化器在此处定义，可以二次包装现有优化器（torch.optim.Optimizer）。例如SGD、AdamW。你需要在优化器中配置**基准学习率**。

优化器决定了优化算法，可能影响收敛速率和稳定性。

`复现性` `[1级封装]`Optimizer具有状态，它应当能够save & load状态，你需要在上级封装中维护此状态。PyTorch提供了预设接口。

### Scheduler

`[1级封装]` 调度器在此处定义，可以二次包装现有优化器（torch.optim.lr_scheduler.LRScheduler）。例如LinearLR、CosineAnnealingLR、CosineAnnealingWarmRestarts、OneCycleLR、ReduceLROnPlateau等。

有些`[1级封装]` Scheduler基于`[1级封装]` Optimizer设置的**基准学习率**进行缩放，另一些则会用新配置覆盖`[1级封装]` Optimizer的**基准学习率**（此时基准学习率无效）。

- 基于**基准学习率**缩放的：LinearLR、CosineAnnealingLR、CosineAnnealingWarmRestarts、ReduceLROnPlateau（特别注意ReduceLROnPlateau调度器是非确定性的）
- 覆盖的：OneCycleLR

调度器根据训练进度动态调整学习率，可能影响收敛速率和稳定性。

`复现性` `[1级封装]`Scheduler具有状态，它应当能够save & load状态，你需要在上级封装中维护此状态。PyTorch提供了预设接口。

### Metric

`[1级封装]` 指标计算器在此处定义，可以定义函数用于计算指标，也可以二次包装来自TorchMetrics等包库的指标计算器。常用指标如Accuracy、AUROC、AveragePrecision、F1Score、Precision、Recall、Specificity、ConfusionMatrix、ROC、PrecisionRecallCurve等。`[1级封装]` Metric也可以封装为（torch.nn.Module）。

性能指标是实验反馈的重要参考依据，并且你通常需要在验证集上计算各项指标以筛选模型，尽量使用成熟的封装并充分测试以确保计算正确性。实验日志对`[1级封装]`Metric具有很高的依赖程度。

### Module

`[2级封装]` 主模组（lightning.LightningModule）负责维护大量子模块，包括`[1级封装]` Network、`[1级封装]` Loss、`[1级封装]` Optimizer、`[1级封装]` Scheduler、`[1级封装]` Metric，在主模组中定义训练、验证、测试和预测的**单步逻辑（step）**以便上级训练器循环调用，还应当挑选恰当时机打印日志（主要是step、epoch和各种Metric）。其中，`[1级封装]` Optimizer、`[1级封装]` Scheduler需使用单独的配置方法进行设置并向外传递。

主模组负责配置和维护神经网络相关的众多描述信息和优化工具，并定义每个训练优化、验证、测试、预测步骤的执行流程，还负责打印日志以便监控进度。

`复现性` `[2级封装]`Module具有状态，可能包括`[1级封装]` Network、`[1级封装]` Optimizer、`[1级封装]` Scheduler的状态，它应当能够save & load状态，你需要在上级封装中维护此状态（一般来讲只要接口定义完整，lightning.Trainer可以自动维护它们）。

## 监控部分

### Logger

`[1级封装]` 日志器用于记录实验日志，并将日志按指定的结构化方式保存为文件。常用的日志器包括CSVLogger、TensorboardLogger、WandbLogger。其中CSVLogger、TensorboardLogger几乎总是必选项，因为它们分别提供了本地文件式指标记录和动态可视化监控方案，Tensorboard功能十分强大，你可以在其中打印图像和Matplotlib绘图日志。WandbLogger提供了更方便的实验版本管理和动态可视化监控方案，虽不支持图像日志类型，但拥有比Tensorboard更方便易用的可视化工具和远程控制能力（推荐在W&B注册账号并熟练使用）。

### Callback

`[1级封装]` 回调是用于注入模型训练、验证、测试和预测全局流程的触发执行功能单元，由（lightning.pytorch.callbacks）定义了一系列方便实用的`Built-in`回调。包括：

- EarlyStopping：早停规则控制。
- LearningRateMonitor：方便地打印学习率日志。
- ModelCheckpoint：监控任意指标，并按照指标优劣保存检查点，支持`Top-k`保存和固定间隔保存模式。
- ModelSummary：方便地打印主模组各组成部分（尤其是`[1级封装]` Network）的参数情况，可以设定深度等级以便打印更加细节的Network子层级参数信息。
- RichProgressBar：定义你所喜欢的进度条显式方案，让控制台看起来更好看些。
- DeviceStatsMonitor：随时记录CPU、GPU设备状态。

### Trainer

`[2级封装]` 训练器（lightning.Trainer）是训练、验证、测试和预测全局流程的维护主体，将`[1级封装]` Logger、`[1级封装]` Callback注册到训练器，并配置以下重要参数：

- 加速器：使用CPU并指定线程数，或使用GPU加速并指定设备号。
- 并行模式：是否使用并行加速，以及配置并行加速方案。
- 控制参数：指定训练最大周期（epoch）或指定最大步数（step），运行验证的频率，复现性确定程度等级，梯度裁剪，是否启用正式运行前的快速检查等。

`[2级封装]` Trainer可指定fit、validate、test、predict运行模式，在指定`[2级封装]` DataModule（数据模组）和`[2级封装]` Module（主模组）后启动，按照配置参数自动运行管线、调用`[1级封装]` Logger打印日志和触发`[1级封装]` Callback执行各种自定义操作。

### Launcher

`[3级封装]` 启动器是用户交互终端，在此使用argparse或YAML等配置文件形式保存启动参数，并利用这些参数配置和实例化`[2级封装]` DataModule（数据模组）、`[2级封装]` Module（主模组）、`[2级封装]` Trainer（训练器）。

启动器需完全自定义代码，你需要在此读取、解析和维护配置信息（无论你打算使用命令行参数，还是YAML/JSON配置文件方式），送入各种`[2级封装]`完成配置并启动管线，并在管线运行完毕后接收管线返回的结果，将其转换为所需格式的文件进行保存。

## 如何确保可复现性

以下文档提供了参考：

[复现性 — PyTorch 文档 (https://docs.pytorch.ac.cn/docs/stable/notes/randomness.html#reproducibility)](https://docs.pytorch.ac.cn/docs/stable/notes/randomness.html#reproducibility)

[Trainer — PyTorch Lightning documentation (https://lightning.ai/docs/pytorch/stable/common/trainer.html#reproducibility)](https://lightning.ai/docs/pytorch/stable/common/trainer.html#reproducibility)

[模块 — MONAI 框架 (https://docs.monai.org.cn/en/stable/modules.html#determinism-and-reproducibility)](https://docs.monai.org.cn/en/stable/modules.html#determinism-and-reproducibility)

确保可复现性的主要思路包括：

- 总是设置random、numpy、torch的全局随机数种子为定值。但是使用这种方式会遭受全局性代码运行顺序干扰。
- 总是为支持自定义随机数生成器参数接口的对象配置本地随机数生成器，例如`numpy.random.RandomState`、`torch.Generator`。
- 通过 `torch.backends.cudnn.benchmark = False` 禁用基准测试功能使 cuDNN 确定性地选择算法。
- 配置 PyTorch 使用确定性算法而不是非确定性算法（如果可用），`torch.use_deterministic_algorithms(True)`。
- 使用CPU运行，避免使用在CUDA中没有确定性实现的非确定性算子。