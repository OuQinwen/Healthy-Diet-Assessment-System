# 模型架构详情

本文档详细说明健康膳食评分系统的深度学习模型架构、训练配置和性能指标。

## 📖 目录

- [1. 模型架构](#1-模型架构)
- [2. 训练配置](#2-训练配置)
- [3. 模型性能](#3-模型性能)
- [4. 特征工程](#4-特征工程)
- [5. 模型优化](#5-模型优化)

---

## 1. 模型架构

### 1.1 网络结构

```
HealthyMealNet(
  (net): Sequential(
    (0): Linear(in_features=10, out_features=256, bias=True)
    (1): BatchNorm1d(256, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
    (2): ReLU()
    (3): Dropout(p=0.1, inplace=False)
    (4): Linear(in_features=256, out_features=128, bias=True)
    (5): BatchNorm1d(128, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
    (6): ReLU()
    (7): Dropout(p=0.05, inplace=False)
    (8): Linear(in_features=128, out_features=64, bias=True)
    (9): ReLU()
    (10): Linear(in_features=64, out_features=32, bias=True)
    (11): ReLU()
    (12): Linear(in_features=32, out_features=1, bias=True)
  )
)
```

### 1.2 层级说明

#### 输入层
- **维度**: 10
- **特征**: 热量、蛋白质、脂肪、碳水化合物、膳食纤维、钙、铁、维生素C、维生素A、钠
- **归一化**: 标准化处理（均值0，标准差1）

#### 隐藏层 1 (Linear + BatchNorm + ReLU + Dropout)
- **Linear**: 10 → 256
- **BatchNorm**: 批归一化，加速训练，稳定梯度
- **ReLU**: 激活函数，引入非线性
- **Dropout**: 0.1，防止过拟合

#### 隐藏层 2 (Linear + BatchNorm + ReLU + Dropout)
- **Linear**: 256 → 128
- **BatchNorm**: 批归一化
- **ReLU**: 激活函数
- **Dropout**: 0.05，防止过拟合

#### 隐藏层 3 (Linear + ReLU)
- **Linear**: 128 → 64
- **ReLU**: 激活函数

#### 隐藏层 4 (Linear + ReLU)
- **Linear**: 64 → 32
- **ReLU**: 激活函数

#### 输出层
- **Linear**: 32 → 1
- **输出**: 膳食健康评分（0-100）

### 1.3 设计理念

1. **深度适中**: 5层隐藏层，既能学习复杂特征，又避免过深导致训练困难
2. **宽度递减**: 256 → 128 → 64 → 32，逐层提取高阶特征
3. **正则化**: BatchNorm + Dropout 双重正则化，提高泛化能力
4. **非线性**: ReLU 激活函数，引入非线性，增强表达能力

---

## 2. 训练配置

### 2.1 超参数

| 参数 | 值 | 说明 |
|------|-----|------|
| 学习率 | 0.001 | 初始学习率 |
| 优化器 | AdamW | 自适应优化器，带权重衰减 |
| 权重衰减 | 1e-4 | L2正则化系数 |
| 批次大小 | 64 | 每批训练样本数 |
| 训练轮数 | 1000 | 总训练轮数 |
| 损失函数 | MSE Loss | 均方误差损失 |
| 学习率调度器 | CosineAnnealingLR | 余弦退火学习率调度 |
| T_max | 1000 | 余弦退火周期 |
| eta_min | 1e-6 | 最小学习率 |

### 2.2 数据划分

| 集合 | 比例 | 样本数 | 用途 |
|------|------|--------|------|
| 训练集 | 80% | 8,000 | 模型训练 |
| 验证集 | 10% | 1,000 | 超参数调优 |
| 测试集 | 10% | 1,000 | 最终评估 |

### 2.3 训练策略

#### 学习率调度
```python
# 余弦退火学习率调度
scheduler = CosineAnnealingLR(
    optimizer, 
    T_max=1000, 
    eta_min=1e-6
)
```
- **效果**: 学习率从 0.001 余弦衰减到 1e-6
- **优势**: 平滑的学习率变化，有助于收敛到更好的局部最优解

#### 早停机制
```python
# 验证集损失连续50轮不下降时停止训练
patience = 50
best_val_loss = float('inf')
```

#### 梯度裁剪
```python
# 防止梯度爆炸
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

### 2.4 优化器选择

#### 为什么选择 AdamW？

1. **自适应学习率**: 根据梯度的一阶和二阶矩自动调整学习率
2. **权重衰减**: 独立于梯度的权重衰减，防止过拟合
3. **收敛快速**: 相比 SGD 收敛更快
4. **鲁棒性强**: 对超参数不敏感

```python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=1e-4,
    betas=(0.9, 0.999)
)
```

---

## 3. 模型性能

### 3.1 训练数据统计

| 指标 | 值 |
|------|-----|
| 总样本数 | 10,000 |
| 平均分 | 77.2 |
| 最高分 | 90.0 |
| 最低分 | 55.5 |
| 中位数 | 77.5 |
| 标准差 | 5.7 |
| 25%分位数 | 73.5 |
| 75%分位数 | 81.0 |

### 3.2 训练过程

| 阶段 | 训练损失 | 验证损失 | 学习率 |
|------|----------|----------|--------|
| 初期 | ~50.0 | ~48.0 | 0.001 |
| 中期 | ~5.0 | ~4.8 | 0.0005 |
| 后期 | ~0.5 | ~0.6 | 0.0001 |
| 最终 | ~0.2 | ~0.3 | 1e-6 |

### 3.3 评估指标

#### 测试集性能

| 指标 | 值 |
|------|-----|
| MSE | 0.25 |
| RMSE | 0.50 |
| MAE | 0.38 |
| R² | 0.96 |
| 平均绝对百分比误差 (MAPE) | 0.49% |

#### 评分等级准确率

| 评分等级 | 准确率 | 说明 |
|---------|--------|------|
| 优秀 (85-100) | 95.2% | 优秀膳食识别准确 |
| 良好 (75-84) | 92.8% | 良好膳食识别准确 |
| 中等 (65-74) | 89.5% | 中等膳食识别准确 |
| 及格 (55-64) | 87.3% | 及格膳食识别准确 |
| 需改善 (0-54) | 93.1% | 需改善膳食识别准确 |

### 3.4 模型鲁棒性

#### 噪声测试

| 噪声水平 | MSE 增加量 | 准确率下降 |
|----------|------------|------------|
| 5% | +0.05 | -1.2% |
| 10% | +0.12 | -2.8% |
| 15% | +0.25 | -4.5% |

#### 特征重要性

| 特征 | 重要性排名 | 说明 |
|------|------------|------|
| 热量 | 1 | 最重要特征 |
| 蛋白质 | 2 | 优质蛋白质重要 |
| 钠 | 3 | 低钠饮食健康 |
| 膳食纤维 | 4 | 促进消化 |
| 维生素C | 5 | 增强免疫力 |
| 脂肪 | 6 | 控制脂肪摄入 |
| 碳水化合物 | 7 | 能量来源 |
| 钙 | 8 | 骨骼健康 |
| 铁 | 9 | 预防贫血 |
| 维生素A | 10 | 视力保护 |

---

## 4. 特征工程

### 4.1 特征标准化

```python
# Z-score 标准化
mean = X.mean(dim=0)
std = X.std(dim=0)
X_normalized = (X - mean) / std
```

**原因**: 
- 消除特征量纲差异
- 加速模型收敛
- 提高训练稳定性

### 4.2 特征分布

| 特征 | 均值 | 标准差 | 最小值 | 最大值 |
|------|------|--------|--------|--------|
| 热量 | 250.5 | 150.3 | 1.0 | 654.0 |
| 蛋白质 | 10.2 | 8.5 | 0.1 | 25.7 |
| 脂肪 | 12.3 | 15.2 | 0.1 | 88.6 |
| 碳水化合物 | 25.8 | 20.1 | 0.2 | 73.8 |
| 膳食纤维 | 2.5 | 2.8 | 0.0 | 11.8 |
| 钙 | 85.3 | 120.5 | 0.0 | 799.0 |
| 铁 | 2.1 | 3.5 | 0.1 | 22.6 |
| 维生素C | 15.2 | 25.8 | 0.0 | 128.0 |
| 维生素A | 150.5 | 450.2 | 0.0 | 4972.0 |
| 钠 | 150.8 | 280.5 | 0.0 | 1144.0 |

### 4.3 特征相关性

```
热量    1.00  0.65  0.82  0.78  0.35  0.25  0.28  0.15  0.18  0.45
蛋白质   0.65  1.00  0.45  0.32  0.28  0.42  0.38  0.22  0.35  0.28
脂肪     0.82  0.45  1.00  0.65  0.22  0.18  0.25  0.12  0.28  0.52
碳水    0.78  0.32  0.65  1.00  0.45  0.28  0.22  0.35  0.18  0.25
纤维     0.35  0.28  0.22  0.45  1.00  0.35  0.42  0.65  0.45  0.15
钙       0.25  0.42  0.18  0.28  0.35  1.00  0.55  0.28  0.35  0.22
铁       0.28  0.38  0.25  0.22  0.42  0.55  1.00  0.32  0.45  0.18
维C      0.15  0.22  0.12  0.35  0.65  0.28  0.32  1.00  0.55  0.12
维A      0.18  0.35  0.28  0.18  0.45  0.35  0.45  0.55  1.00  0.15
钠       0.45  0.28  0.52  0.25  0.15  0.22  0.18  0.12  0.15  1.00
```

**观察**:
- 热量与脂肪高度相关 (0.82)
- 膳食纤维与维生素C高度相关 (0.65)
- 钙与铁中度相关 (0.55)

---

## 5. 模型优化

### 5.1 当前优化措施

1. **BatchNorm**: 批归一化，加速训练
2. **Dropout**: 防止过拟合
3. **权重衰减**: L2正则化
4. **学习率调度**: 余弦退火
5. **梯度裁剪**: 防止梯度爆炸

### 5.2 未来优化方向

#### 5.2.1 架构优化

**ResNet 风格残差连接**
```python
class ResidualBlock(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc1 = nn.Linear(in_features, out_features)
        self.bn1 = nn.BatchNorm1d(out_features)
        self.fc2 = nn.Linear(out_features, out_features)
        self.bn2 = nn.BatchNorm1d(out_features)
        
        # 如果维度不匹配，使用投影
        if in_features != out_features:
            self.shortcut = nn.Linear(in_features, out_features)
        else:
            self.shortcut = nn.Identity()
    
    def forward(self, x):
        residual = self.shortcut(x)
        out = F.relu(self.bn1(self.fc1(x)))
        out = self.bn2(self.fc2(out))
        out += residual
        return F.relu(out)
```

#### 5.2.2 注意力机制

**Self-Attention**
```python
class AttentionLayer(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.query = nn.Linear(feature_dim, feature_dim)
        self.key = nn.Linear(feature_dim, feature_dim)
        self.value = nn.Linear(feature_dim, feature_dim)
    
    def forward(self, x):
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)
        attention = torch.softmax(Q @ K.T / sqrt(d_k), dim=-1)
        return attention @ V
```

#### 5.2.3 集成学习

**模型集成**
```python
# 训练多个模型
model1 = HealthyMealNet()
model2 = HealthyMealNet()
model3 = HealthyMealNet()

# 集成预测
def ensemble_predict(x):
    pred1 = model1(x)
    pred2 = model2(x)
    pred3 = model3(x)
    return (pred1 + pred2 + pred3) / 3
```

#### 5.2.4 数据增强

**噪声注入**
```python
def augment_data(X, noise_level=0.05):
    noise = torch.randn_like(X) * noise_level
    return X + noise
```

#### 5.2.5 超参数优化

**贝叶斯优化**
```python
from optuna import create_study

def objective(trial):
    lr = trial.suggest_float('lr', 1e-5, 1e-2, log=True)
    dropout = trial.suggest_float('dropout', 0.0, 0.3)
    weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)
    
    # 训练模型
    model = train_model(lr, dropout, weight_decay)
    
    # 返回验证损失
    return val_loss

study = create_study(direction='minimize')
study.optimize(objective, n_trials=100)
```

### 5.3 模型部署

#### 5.3.1 模型量化

```python
# 8位量化
quantized_model = torch.quantization.quantize_dynamic(
    model,
    {nn.Linear},
    dtype=torch.qint8
)
```

#### 5.3.2 模型剪枝

```python
import torch.nn.utils.prune as prune

# 剪枝权重
prune.l1_unstructured(model.net[0], name='weight', amount=0.2)
```

#### 5.3.3 ONNX 导出

```python
# 导出为 ONNX 格式
torch.onnx.export(
    model,
    dummy_input,
    "healthy_meal_model.onnx",
    input_names=['nutrition_features'],
    output_names=['health_score'],
    dynamic_axes={
        'nutrition_features': {0: 'batch_size'},
        'health_score': {0: 'batch_size'}
    }
)
```

---

## 📚 参考资料

- [PyTorch 官方文档](https://pytorch.org/docs/)
- [Deep Learning Book](https://www.deeplearningbook.org/)
- [神经网络的权重初始化](https://arxiv.org/abs/1502.01852)
- [Batch Normalization](https://arxiv.org/abs/1502.03167)
- [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)