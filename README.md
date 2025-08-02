# 图分类任务

**任务要求**
- 基于Pytorch_geometric框架实现图分类任务
- 使用TUDataset, ZINC数据集
- 分析不同的池化方法对图分类性能的影响(AvgPooling, MaxPooling, MinPooling)
- 测试GCN, GAT, GraphSAGE, GIN模型

## 图分类任务

图分类任务和节点分类任务比较类似，本质上是对图的标签进行预测。
具体来说，图分类任务就是要根据图现有的特征，比如拓扑信息等已知的信息，对未知标签的图进行类别预测

## 数据集

任务要求使用TUDataset, ZINC数据集。由于没有接触过，需要先行了解。

### TUDataset

TUDataset是一个用于图学习的基准数据集集合，包含了多种不同领域的图数据集，可用于训练和评估图分类模型。
数据格式包括：
- 稀疏邻接矩阵
- 图和节点的标签
- 节点属性
详细的标签和统计数据可见[官方网址](https://chrsmrrs.github.io/datasets/docs/datasets/)
运行read_data.py文件可以得到下载的数据集的统计信息这里展示MUTAG数据集的统计信息：

| Statistic                 | Value       |
|---------------------------|-------------|
| Total number of graphs    | 188         |
| Number of node features   | 7           |
| Number of edge features   | 4           |
| Number of classes         | 2           |
| Number of unique labels   | 2           |
| Label distribution        | 0: 63, 1: 125 |

---

#### Graph Statistics
| Statistic       | num_nodes | num_edges | label     |
|-----------------|-----------|-----------|-----------|
| count           | 188.00    | 188.00    | 188.00    |
| mean            | 17.93     | 39.59     | 0.665     |
| std             | 4.59      | 11.40     | 0.473     |
| min             | 10.00     | 20.00     | 0.00      |
| 25%             | 14.00     | 28.00     | 0.00      |
| 50%             | 17.50     | 38.00     | 1.00      |
| 75%             | 22.00     | 50.00     | 1.00      |
| max             | 28.00     | 66.00     | 1.00      |

---

#### Dataset Splits for TU_MUTAG

| Split         | Size | Percentage |
|---------------|------|------------|
| Train set     | 150  | 79.8%      |
| Validation    | 19   | 10.1%      |
| Test set      | 19   | 10.1%      |

---

#### Sample Graph

| Attribute               | Value                     |
|-------------------------|---------------------------|
| Number of nodes         | 25                        |
| Number of edges         | 56                        |
| Label                   | `tensor([1])`             |
| Node features shape     | `torch.Size([25, 7])`     |

### ZINC数据集

ZINC数据集是一个大规模的小分子结构数据库，广泛应用于药物发现、化学合成和分子模拟等领域。这个数据集下载的网址连接不通，不清楚是不是需要科学上网才能下载，因此只在TUDataset上进行实验。

## 模型训练

对TuDataset中的不同数据集进行测试。各种池化方式训练过程的损失函数曲线见pic文件夹。其中MUTAG的结果如下所示：
![不同池化方式效果对比图](pic/TU_MUTAG/model_pooling_comparison.png)
从图中可以看出，同一个模型中不同池化方式的差别很大，没有一种池化方式表现出显著的优势。因此后续在具体应用模型时还需要根据具体情况来使用合理的池化方式。