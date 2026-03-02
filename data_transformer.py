import pandas as pd

# 读取食物营养数据
df = pd.read_csv('./data/food_nutrition_100.csv', index_col=0)

# 创建食物名称与营养值的字典
# 格式: {食物名称: {营养素名称: 营养值}}
food_nutrition_dict = {}
food_id_to_names = {}
for index, row in df.iterrows():
    food_name = row['食物名称']
    nutrition_values = {
        '类别': row['类别'],
        '热量(kcal)': row['热量(kcal)'],
        '蛋白质(g)': row['蛋白质(g)'],
        '脂肪(g)': row['脂肪(g)'],
        '碳水化合物(g)': row['碳水化合物(g)'],
        '膳食纤维(g)': row['膳食纤维(g)'],
        '钙(mg)': row['钙(mg)'],
        '铁(mg)': row['铁(mg)'],
        '维生素C(mg)': row['维生素C(mg)'],
        '维生素A(μg)': row['维生素A(μg)'],
        '钠(mg)': row['钠(mg)']
    }
    food_nutrition_dict[food_name] = nutrition_values
    food_id_to_names[index] = food_name

# # 打印前3个食物的信息作为示例
# print(f"总共有 {len(food_nutrition_dict)} 种食物\n")

# for i, (food_name, nutrition) in enumerate(food_nutrition_dict.items()):
#     if i >= 3:
#         break
#     print(f"食物: {food_name}")
#     print(f"  类别: {nutrition['类别']}")
#     print(f"  热量: {nutrition['热量(kcal)']} kcal")
#     print(f"  蛋白质: {nutrition['蛋白质(g)']} g")
#     print(f"  脂肪: {nutrition['脂肪(g)']} g")
#     print(f"  碳水化合物: {nutrition['碳水化合物(g)']} g")
#     print()

# 计算用户选择食物的营养总值
def calculate_total_nutrition(selected_food_items):
    """
    计算选择食物的营养总值（根据实际质量计算）
    
    参数:
        selected_food_items: 食物项列表，每项是字典格式：
            [{'food_name': '米饭(蒸)', 'quantity': 200}, ...]
            或者仅包含食物名称的列表（兼容旧格式）：
            ['米饭(蒸)', '鸡胸肉', '西兰花']
    
    返回:
        包含所有营养素总值的字典
    """
    # 初始化总营养值
    total_nutrition = {
        '热量(kcal)': 0.0,
        '蛋白质(g)': 0.0,
        '脂肪(g)': 0.0,
        '碳水化合物(g)': 0.0,
        '膳食纤维(g)': 0.0,
        '钙(mg)': 0.0,
        '铁(mg)': 0.0,
        '维生素C(mg)': 0.0,
        '维生素A(μg)': 0.0,
        '钠(mg)': 0.0,
        '食物列表': [],
        '食物数量': 0,
        '食物详情': []  # 新增：存储食物和质量的详细信息
    }
    
    # 遍历选择的食物，累加营养值
    for item in selected_food_items:
        # 兼容旧格式（仅食物名称）和新格式（字典）
        if isinstance(item, dict):
            food_name = item['food_name']
            quantity = item['quantity']
        else:
            food_name = item
            quantity = 100  # 默认100g/ml
        
        if food_name in food_nutrition_dict:
            nutrition = food_nutrition_dict[food_name]
            # 根据实际质量计算营养值（每100g/ml）
            ratio = quantity / 100.0
            
            total_nutrition['热量(kcal)'] += nutrition['热量(kcal)'] * ratio
            total_nutrition['蛋白质(g)'] += nutrition['蛋白质(g)'] * ratio
            total_nutrition['脂肪(g)'] += nutrition['脂肪(g)'] * ratio
            total_nutrition['碳水化合物(g)'] += nutrition['碳水化合物(g)'] * ratio
            total_nutrition['膳食纤维(g)'] += nutrition['膳食纤维(g)'] * ratio
            total_nutrition['钙(mg)'] += nutrition['钙(mg)'] * ratio
            total_nutrition['铁(mg)'] += nutrition['铁(mg)'] * ratio
            total_nutrition['维生素C(mg)'] += nutrition['维生素C(mg)'] * ratio
            total_nutrition['维生素A(μg)'] += nutrition['维生素A(μg)'] * ratio
            total_nutrition['钠(mg)'] += nutrition['钠(mg)'] * ratio
            
            total_nutrition['食物列表'].append(food_name)
            total_nutrition['食物数量'] += 1
            total_nutrition['食物详情'].append({
                'food_name': food_name,
                'quantity': quantity,
                'unit': 'g' if nutrition['类别'] not in ['饮料类', '蛋奶类'] or food_name in ['牛奶', '豆浆', '豆奶', '酸奶', '橙汁', '可乐', '茶', '咖啡', '啤酒'] else 'ml'
            })
        else:
            print(f"警告: 食物 '{food_name}' 不在数据库中")
    
    return total_nutrition

# 打印营养总值
def print_total_nutrition(total_nutrition):
    """
    格式化打印营养总值
    
    参数:
        total_nutrition: calculate_total_nutrition() 函数返回的字典
    """
    print("=" * 60)
    print(f"已选择 {total_nutrition['食物数量']} 种食物")
    print("=" * 60)
    print("\n食物列表:")
    for i, food in enumerate(total_nutrition['食物列表'], 1):
        print(f"  {i}. {food}")
    
    # 如果有详细信息，显示质量和单位
    if '食物详情' in total_nutrition:
        print("\n食物详情:")
        for i, detail in enumerate(total_nutrition['食物详情'], 1):
            print(f"  {i}. {detail['food_name']}: {detail['quantity']}{detail['unit']}")
    
    print("\n" + "=" * 60)
    print("营养总值")
    print("=" * 60)
    print(f"热量:           {total_nutrition['热量(kcal)']:.1f} kcal")
    print(f"蛋白质:         {total_nutrition['蛋白质(g)']:.1f} g")
    print(f"脂肪:           {total_nutrition['脂肪(g)']:.1f} g")
    print(f"碳水化合物:     {total_nutrition['碳水化合物(g)']:.1f} g")
    print(f"膳食纤维:       {total_nutrition['膳食纤维(g)']:.1f} g")
    print(f"钙:             {total_nutrition['钙(mg)']:.1f} mg")
    print(f"铁:             {total_nutrition['铁(mg)']:.1f} mg")
    print(f"维生素C:        {total_nutrition['维生素C(mg)']:.1f} mg")
    print(f"维生素A:        {total_nutrition['维生素A(μg)']:.1f} μg")
    print(f"钠:             {total_nutrition['钠(mg)']:.1f} mg")
    print("=" * 60)

# 示例使用
if __name__ == "__main__":
    # 示例：选择几种食物
    sample_foods = ['米饭(蒸)', '鸡胸肉', '西兰花']
    
    print(f"示例食物: {sample_foods}\n")
    
    # 计算营养总值
    total = calculate_total_nutrition(sample_foods)
    
    # 打印结果
    print_total_nutrition(total)