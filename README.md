# Min-Marginal Power Indices for Multi-Objective Feature Selection

[论文及附录](paper/main.pdf) · [LaTeX 源码](paper/main.tex) · [实验指南](experiment/README.md) · [依赖清单](requirements.txt)

## 项目结构

| 路径 | 作用 |
| --- | --- |
| [experiment/](experiment/) | 实验入口、算法、数据处理、基线、仿真和测试 |
| [configs/](configs/) | 六个原始数据集的路径、目标列和 SHA-256 校验值 |
| [paper/](paper/) | 论文定稿、图表、参考文献和排版文件 |
| `data/` | 本地原始数据，不提交到 Git |
| `result/` | 本地评分表、决策记录、模拟结果及复算图表，不提交到 Git |

## 运行

在仓库根目录使用 Python 3.11 或更新版本。已有上级共享环境时，可直接使用其中的 Python。

```bash
python -m pip install -r requirements.txt
python -m experiment --help
python -m experiment smoke --workers 2
python -m pytest -q
```

冒烟测试采用 scikit-learn 内置数据，结果写入 `result/smoke/`。完整实验另需六个原始 CSV 和四个 statsmodels 数据集，具体路径见[实验指南](experiment/README.md)。

```bash
python -m experiment check
python -m experiment all --workers 8
```

`python -m experiment package` 将已有正式结果打包到 `result/experiment_results.zip`，排除冒烟测试。复算图表写入 `result/paper_assets/`，不会改动 `paper/` 内的定稿。

## 论文编译

在 `paper/` 目录运行 `latexmk -pdf main.tex`。正文和附录使用同一个入口，编译所需的表格和插图已随论文提供。
