# 开发指南

本文档提供健康膳食预测系统的开发指南，包括数据生成、模型训练和代码结构说明。

## 📖 目录

- [1. 开发环境配置](#1-开发环境配置)
- [2. 重新生成数据](#2-重新生成数据)
- [3. 重新训练模型](#3-重新训练模型)
- [4. 代码结构说明](#4-代码结构说明)
- [5. 常见问题](#5-常见问题)

---

## 1. 开发环境配置

### 1.1 系统要求

- **操作系统**: Windows 10/11, macOS, Linux
- **Python版本**: 3.13+
- **内存**: 至少 4GB RAM
- **存储**: 至少 2GB 可用空间

### 1.2 依赖安装

#### 基础依赖

```bash
# 创建虚拟环境（推荐）
python -m venv venv

# 激活虚拟环境
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# 安装依赖
pip install torch pandas numpy
```

#### 完整依赖（包含 Jupyter）

```bash
pip install torch pandas numpy jupyter matplotlib seaborn scikit-learn
```

#### 验证安装

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import pandas; print(f'Pandas: {pandas.__version__}')"
python -c "import numpy; print(f'NumPy: {numpy.__version__}')"
```

### 1.3 IDE 推荐配置

#### VS Code

推荐安装的扩展：
- Python
- Jupyter
- Pylance
- Python Test Explorer

#### PyCharm

- Community Edition 或 Professional Edition
- 配置 Python 解释器为虚拟环境

---

## 2. 重新生成数据

### 2.1 生成食物营养数据

#### 运行 Jupyter Notebook

```bash
jupyter notebook generate_food_nutrition_data.ipynb
```

#### 或直接运行 Python 脚本

```python
# generate_food_nutrition.py
import pandas as pd
import numpy as np

# 定义食物类别和营养范围
food_categories = {
    '主食类': {'count': 15, 'calories': (50, 500), 'protein': (1, 20)},
    '肉类': {'count': 20, 'calories': (50, 600), 'protein': (10, 30)},
    # ... 其他类别
}

# 生成食物数据
foods = []
for category, config in food_categories.items():
    for i in range(config['count']):
        food = {
            '食物名称': f'{category[:-1]}{i+1}',
            '类别': category,
            '热量': np.random.uniform(*config['calories']),
            '蛋白质': np.random.uniform(*config['protein']),
            # ... 其他营养素
        }
        foods.append(food)

# 保存为 CSV
df = pd.DataFrame(foods)
df.to_csv('./data/food_nutrition_100.csv', index=False)
```

#### 输出文件

- `./data/food_nutrition_100.csv` - 食物营养数据

### 2.2 生成训练数据

#### 运行 Jupyter Notebook

```bash
jupyter notebook generate_synthetic_data.ipynb
```

#### 数据生成流程

```python
# 生成训练数据
def generate_training_data(num_samples=10000):
    foods = pd.read_csv('./data/food_nutrition_100.csv')
    
    dataset = []
    for _ in range(num_samples):
        # 随机选择3-8种食物
        num_foods = np.random.randint(3, 9)
        selected_foods = foods.sample(num_foods)
        
        # 随机分配质量
        quantities = np.random.uniform(50, 300, num_foods)
        
        # 计算营养总值
        total_nutrition = calculate_total_nutrition(selected_foods, quantities)
        
        # 生成评分
        score = generate_score(total_nutrition)
        
        dataset.append({
            **total_nutrition,
            '健康评分': score
        })
    
    return pd.DataFrame(dataset)

# 保存数据
dataset = generate_training_data()
dataset.to_csv('./data/nutrition_dataset_10000.csv', index=False)
```

#### 输出文件

- `./data/nutrition_dataset_10000.csv` - 训练数据集

### 2.3 数据验证

```python
# 验证数据质量
import pandas as pd

# 检查缺失值
df = pd.read_csv('./data/nutrition_dataset_10000.csv')
print(f"缺失值: {df.isnull().sum().sum()}")

# 检查数值范围
print(df.describe())

# 检查评分分布
print(df['健康评分'].value_counts(bins=[0, 55, 65, 75, 85, 100]))
```

---

## 3. 重新训练模型

### 3.1 训练前准备

#### 3.1.1 数据准备

```python
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

# 加载数据
df = pd.read_csv('./data/nutrition_dataset_10000.csv')

# 定义特征和标签
features = ['热量', '蛋白质', '脂肪', '碳水化合物', '膳食纤维', 
            '钙', '铁', '维生素C', '维生素A', '钠']
target = '健康评分'

# 数据标准化
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X = scaler.fit_transform(df[features])
y = df[target].values

# 划分数据集
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 创建数据集类
class NutritionDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y).reshape(-1, 1)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# 创建数据加载器
train_dataset = NutritionDataset(X_train, y_train)
test_dataset = NutritionDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
```

#### 3.1.2 定义模型

```python
import torch.nn as nn

class HealthyMealNet(nn.Module):
    def __init__(self):
        super(HealthyMealNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(10, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(p=0.05),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
    
    def forward(self, x):
        return self.net(x)

# 初始化模型
model = HealthyMealNet()
```

### 3.2 训练模型

#### 3.2.1 训练配置

```python
import torch.optim as optim

# 定义损失函数和优化器
criterion = nn.MSELoss()
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)

# 学习率调度器
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=1000, eta_min=1e-6
)

# 训练参数
num_epochs = 1000
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
```

#### 3.2.2 训练循环

```python
def train_model(model, train_loader, test_loader, num_epochs):
    best_loss = float('inf')
    patience = 50
    no_improve = 0
    
    for epoch in range(num_epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # 验证阶段
        model.eval()
        test_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                test_loss += loss.item()
        
        test_loss /= len(test_loader)
        
        # 学习率调度
        scheduler.step()
        
        # 打印进度
        if (epoch + 1) % 100 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], '
                  f'Train Loss: {train_loss:.4f}, '
                  f'Test Loss: {test_loss:.4f}, '
                  f'LR: {scheduler.get_last_lr()[0]:.6f}')
        
        # 早停机制
        if test_loss < best_loss:
            best_loss = test_loss
            torch.save(model.state_dict(), './data/model_dict.pth')
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f'Early stopping at epoch {epoch+1}')
                break
    
    return model

# 开始训练
model = train_model(model, train_loader, test_loader, num_epochs)
```

### 3.3 评估模型

```python
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 评估模型
model.eval()
y_pred = []
y_true = []

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch = X_batch.to(device)
        outputs = model(X_batch)
        y_pred.extend(outputs.cpu().numpy().flatten())
        y_true.extend(y_batch.numpy().flatten())

# 计算指标
mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_true, y_pred)
r2 = r2_score(y_true, y_pred)

print(f'MSE: {mse:.4f}')
print(f'RMSE: {rmse:.4f}')
print(f'MAE: {mae:.4f}')
print(f'R²: {r2:.4f}')
```

### 3.4 保存模型

```python
# 保存完整模型
torch.save(model, './data/healthy_meal_model.pth')

# 仅保存模型权重（推荐）
torch.save(model.state_dict(), './data/model_dict.pth')

# 保存标准化器
import pickle
with open('./data/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
```

---

## 4. 代码结构说明

### 4.1 目录结构

```
健康膳食预测/
├── data/                              # 数据目录
│   ├── food_nutrition_100.csv        # 食物营养数据
│   ├── nutrition_dataset_10000.csv  # 训练数据
│   ├── model_dict.pth                # 模型权重
│   └── scaler.pkl                    # 标准化器
├── docs/                             # 文档目录
│   ├── UI_OPTIMIZATION.md           # 界面美化方案
│   ├── MODEL_DETAILS.md             # 模型详情
│   ├── DATASET_INFO.md              # 数据集信息
│   └── DEVELOPMENT_GUIDE.md         # 开发指南（本文件）
├── main.py                           # 主程序
├── data_transformer.py               # 数据转换工具
├── healthy_meal_model.ipynb         # 模型训练脚本
├── generate_synthetic_data.ipynb    # 生成训练数据
├── generate_food_nutrition_data.ipynb # 生成食物数据
├── data_description.txt              # 数据说明
└── README.md                         # 项目说明
```

### 4.2 核心模块说明

#### 4.2.1 main.py

**功能**: 主程序，提供 GUI 界面

**主要类**:
- `FoodSelectorApp`: 主应用程序类

**主要方法**:
- `__init__`: 初始化应用程序
- `load_food_data`: 加载食物数据
- `load_model`: 加载训练好的模型
- `create_widgets`: 创建界面组件
- `add_food`: 添加食物（含质量选择）
- `confirm_selection`: 确认选择并计算评分

#### 4.2.2 data_transformer.py

**功能**: 数据转换和营养计算

**主要函数**:
- `calculate_total_nutrition`: 计算营养总值
- `print_total_nutrition`: 打印营养信息

**使用示例**:
```python
from data_transformer import calculate_total_nutrition

# 计算营养总值（新格式）
selected_foods = [
    {'food_name': '米饭(蒸)', 'quantity': 200},
    {'food_name': '鸡胸肉', 'quantity': 150}
]
total = calculate_total_nutrition(selected_foods)
```

#### 4.2.3 模型训练脚本

**文件**: `healthy_meal_model.ipynb`

**内容**:
- 数据加载和预处理
- 模型定义
- 训练循环
- 模型评估
- 结果可视化

### 4.3 数据流程

```
食物营养数据 (CSV)
    ↓
生成训练数据 (随机组合食物)
    ↓
数据标准化
    ↓
模型训练
    ↓
模型评估
    ↓
保存模型
    ↓
加载模型到主程序
    ↓
用户输入食物和质量
    ↓
计算营养总值
    ↓
模型预测评分
    ↓
显示结果
```

---

## 5. 常见问题

### 5.1 环境配置问题

#### Q: PyTorch 安装失败怎么办？

A: 
1. 检查 Python 版本是否为 3.13+
2. 尝试使用 pip 安装特定版本
```bash
pip install torch==2.0.1+cpu -f https://download.pytorch.org/whl/torch_stable.html
```
3. 如果使用 GPU，确保安装了正确的 CUDA 版本

#### Q: 导入 tkinter 报错？

A: 
- Windows/Linux: tkinter 通常随 Python 一起安装
- macOS: 可能需要单独安装
```bash
brew install python-tk
```

### 5.2 数据问题

#### Q: 数据加载失败？

A: 
1. 检查文件路径是否正确
2. 确保文件格式为 UTF-8 编码
3. 检查文件是否损坏

#### Q: 如何添加新的食物？

A: 
1. 编辑 `food_nutrition_100.csv`
2. 添加新行，包含所有必需列
3. 重新运行程序

### 5.3 模型问题

#### Q: 模型预测评分不准确？

A: 
1. 检查输入数据是否正确标准化
2. 确保使用的是同一标准化器
3. 考虑重新训练模型

#### Q: 如何调整模型参数？

A: 
修改 `healthy_meal_model.ipynb` 中的参数：
```python
# 调整学习率
optimizer = optim.AdamW(model.parameters(), lr=0.001)

# 调整批次大小
train_loader = DataLoader(train_dataset, batch_size=128)

# 调整 Dropout 比例
nn.Dropout(p=0.15)
```

### 5.4 界面问题

#### Q: 界面显示异常？

A: 
1. 检查 tkinter 版本
2. 确保系统字体支持中文
3. 尝试在 Linux 上安装 `python3-tk`

#### Q: 如何修改界面主题？

A: 
修改 `main.py` 中的颜色配置：
```python
self.colors = {
    'primary': '#3498db',
    'secondary': '#2ecc71',
    # ... 其他颜色
}
```

### 5.5 性能问题

#### Q: 程序启动慢？

A: 
1. 检查模型文件大小
2. 考虑使用模型量化
3. 优化数据加载方式

#### Q: 预测速度慢？

A: 
1. 使用 GPU 加速（如果有）
2. 批量处理多个预测
3. 使用更小的模型

---

## 📚 参考资料

- [PyTorch 官方文档](https://pytorch.org/docs/)
- [Pandas 官方文档](https://pandas.pydata.org/docs/)
- [Tkinter 官方文档](https://docs.python.org/3/library/tkinter.html)
- [深度学习 - Goodfellow et al.](https://www.deeplearningbook.org/)
- [中国食物成分表](http://www.fooddata.org.cn/)

---

## 🤝 贡献指南

欢迎贡献代码！请遵循以下步骤：

1. Fork 项目
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启 Pull Request

### 代码规范

- 遵循 PEP 8 代码风格
- 添加适当的注释
- 编写单元测试
- 更新相关文档

---

## 📝 许可证

本项目采用 MIT 许可证。详见 LICENSE 文件。