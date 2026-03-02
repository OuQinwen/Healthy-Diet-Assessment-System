import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import json
import sys
import torch
from torch import nn
sys.path.append('.')
from data_transformer import calculate_total_nutrition, print_total_nutrition

class FoodSelectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🥗 健康膳食评分系统")
        self.root.geometry("1200x800")
        self.root.minsize(1000, 700)
        
        # 设置窗口图标（如果有的话）
        try:
            self.root.iconbitmap('icon.ico')
        except:
            pass
        
        # 定义颜色主题
        self.colors = {
            'primary': '#3498db',      # 蓝色
            'secondary': '#2ecc71',    # 绿色
            'accent': '#e74c3c',       # 红色
            'warning': '#f39c12',      # 橙色
            'dark': '#2c3e50',         # 深灰
            'light': '#ecf0f1',        # 浅灰
            'white': '#ffffff',        # 白色
            'success': '#27ae60',      # 成功绿
            'info': '#3498db',         # 信息蓝
        }
        
        # 设置主题和样式
        self.setup_theme()
        
        # 读取食物营养数据
        self.load_food_data()
        
        # 加载模型
        self.load_model()
        
        # 存储已选择的食物
        self.selected_foods = []
        
        # 创建界面
        self.create_widgets()
    
    def setup_theme(self):
        """设置主题和样式"""
        style = ttk.Style()
        style.theme_use('clam')
        
        # 配置主窗口背景
        self.root.configure(bg=self.colors['light'])
        
        # 配置 LabelFrame 样式
        style.configure('Custom.TLabelframe',
                       background=self.colors['light'],
                       borderwidth=2,
                       relief='solid')
        style.configure('Custom.TLabelframe.Label',
                       background=self.colors['light'],
                       foreground=self.colors['dark'],
                       font=('Microsoft YaHei UI', 11, 'bold'))
        
        # 配置按钮样式
        style.configure('Primary.TButton',
                       background=self.colors['primary'],
                       foreground='white',
                       borderwidth=0,
                       focuscolor='none',
                       padding=10)
        style.map('Primary.TButton',
                 background=[('active', '#2980b9'),
                            ('pressed', '#21618c')])
        
        style.configure('Success.TButton',
                       background=self.colors['secondary'],
                       foreground='white',
                       borderwidth=0,
                       focuscolor='none',
                       padding=10)
        style.map('Success.TButton',
                 background=[('active', '#27ae60'),
                            ('pressed', '#229954')])
        
        style.configure('Danger.TButton',
                       background=self.colors['accent'],
                       foreground='white',
                       borderwidth=0,
                       focuscolor='none',
                       padding=10)
        style.map('Danger.TButton',
                 background=[('active', '#c0392b'),
                            ('pressed', '#a93226')])
        
        style.configure('Warning.TButton',
                       background=self.colors['warning'],
                       foreground='white',
                       borderwidth=0,
                       focuscolor='none',
                       padding=10)
        style.map('Warning.TButton',
                 background=[('active', '#d68910'),
                            ('pressed', '#ca6f1e')])
        
        # 配置标签样式
        style.configure('Header.TLabel',
                       background=self.colors['light'],
                       foreground=self.colors['dark'],
                       font=('Microsoft YaHei UI', 12, 'bold'))
        
        style.configure('Normal.TLabel',
                       background=self.colors['light'],
                       foreground=self.colors['dark'],
                       font=('Microsoft YaHei UI', 10))
        
        # 配置 Combobox 样式
        style.configure('Custom.TCombobox',
                       fieldbackground='white',
                       background='white',
                       borderwidth=1,
                       relief='solid',
                       font=('Microsoft YaHei UI', 10))
        
        # 配置 Entry 样式
        style.configure('Custom.TEntry',
                       fieldbackground='white',
                       background='white',
                       borderwidth=1,
                       relief='solid',
                       font=('Microsoft YaHei UI', 10))
    
    def load_food_data(self):
        """加载食物营养数据"""
        try:
            df = pd.read_csv('./data/food_nutrition_100.csv', index_col=0)
            self.foods = df.to_dict('records')
            
            # 按类别分组食物
            self.categories = {}
            for food in self.foods:
                category = food['类别']
                if category not in self.categories:
                    self.categories[category] = []
                self.categories[category].append(food)
                
        except Exception as e:
            messagebox.showerror("错误", f"加载数据失败: {e}")
            self.foods = []
            self.categories = {}
    
    def load_model(self):
        """加载训练好的健康膳食评分模型"""
        try:
            # 定义模型架构（必须与训练时相同）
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
            
            # 创建模型实例
            state_dict = torch.load('./data/model_dict.pth', weights_only=True)
            self.model = HealthyMealNet()
            
            # 加载模型权重
            self.model.load_state_dict(state_dict)
            self.model.eval()
            
            print("模型加载成功")
            return True
        except Exception as e:
            messagebox.showerror("错误", f"加载模型失败: {e}")
            print(f"模型加载失败: {e}")
            return False
    
    def predict_meal_score(self, total_nutrition):
        """
        使用模型预测膳食评分
        
        参数:
            total_nutrition: 包含营养总值的字典
            
        返回:
            预测的膳食评分 (0-100)
        """
        try:
            # 提取10个营养特征，按照训练时的顺序
            features = torch.tensor([[
                total_nutrition['热量(kcal)'],
                total_nutrition['蛋白质(g)'],
                total_nutrition['脂肪(g)'],
                total_nutrition['碳水化合物(g)'],
                total_nutrition['膳食纤维(g)'],
                total_nutrition['钙(mg)'],
                total_nutrition['铁(mg)'],
                total_nutrition['维生素C(mg)'],
                total_nutrition['维生素A(μg)'],
                total_nutrition['钠(mg)']
            ]], dtype=torch.float32)
            
            # 预测
            with torch.no_grad():
                prediction = self.model(features)
                score = prediction.item()
            
            # 确保评分在0-100范围内
            score = max(0, min(100, score))
            
            return score
        except Exception as e:
            print(f"预测失败: {e}")
            return None
    
    def create_widgets(self):
        """创建界面组件"""
        # 创建主框架
        main_frame = tk.Frame(self.root, bg=self.colors['light'])
        main_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)
        
        # 创建顶部标题栏
        self.create_header(main_frame)
        
        # 创建内容区域
        content_frame = tk.Frame(main_frame, bg=self.colors['light'])
        content_frame.pack(fill=tk.BOTH, expand=True, pady=(15, 0))
        
        # 配置网格权重
        content_frame.columnconfigure(0, weight=2)
        content_frame.columnconfigure(1, weight=1)
        content_frame.rowconfigure(0, weight=1)
        
        # 左侧：食物选择区域
        left_frame = ttk.LabelFrame(content_frame, text="🍽️ 选择食物", 
                                   style='Custom.TLabelframe', padding="15")
        left_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 10))
        left_frame.columnconfigure(0, weight=1)
        left_frame.rowconfigure(1, weight=1)
        
        # 创建筛选栏
        filter_frame = tk.Frame(left_frame, bg=self.colors['light'])
        filter_frame.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        filter_frame.columnconfigure(1, weight=1)
        filter_frame.columnconfigure(3, weight=1)
        
        # 类别选择
        ttk.Label(filter_frame, text="📂 类别:", style='Normal.TLabel').grid(
            row=0, column=0, sticky=tk.W, padx=(0, 5))
        
        category_values = ["全部"] + list(self.categories.keys())
        self.category_var = tk.StringVar(value="全部")
        self.category_combo = ttk.Combobox(filter_frame, textvariable=self.category_var, 
                                           values=category_values, state="readonly",
                                           style='Custom.TCombobox', width=18)
        self.category_combo.grid(row=0, column=1, sticky=tk.W, padx=(0, 20))
        self.category_combo.bind("<<ComboboxSelected>>", self.update_food_buttons)
        
        # 搜索框
        ttk.Label(filter_frame, text="🔍 搜索:", style='Normal.TLabel').grid(
            row=0, column=2, sticky=tk.W, padx=(0, 5))
        
        self.search_var = tk.StringVar()
        self.search_entry = ttk.Entry(filter_frame, textvariable=self.search_var, 
                                     style='Custom.TEntry', width=18)
        self.search_entry.grid(row=0, column=3, sticky=tk.W)
        self.search_entry.bind("<KeyRelease>", self.update_food_buttons)
        
        # 食物按钮区域（带滚动条）
        button_frame = tk.Frame(left_frame, bg=self.colors['light'], 
                               highlightbackground=self.colors['primary'],
                               highlightthickness=1)
        button_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=5)
        button_frame.columnconfigure(0, weight=1)
        button_frame.rowconfigure(0, weight=1)
        
        # 滚动条
        scrollbar = ttk.Scrollbar(button_frame)
        scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        
        # Canvas 和 Frame
        self.canvas = tk.Canvas(button_frame, yscrollcommand=scrollbar.set,
                              bg=self.colors['light'], highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        scrollbar.config(command=self.canvas.yview)
        
        self.food_buttons_frame = tk.Frame(self.canvas, bg=self.colors['light'])
        self.canvas_window = self.canvas.create_window(0, 0, anchor=tk.NW, 
                                                      window=self.food_buttons_frame)
        
        # 配置滚动
        self.food_buttons_frame.bind("<Configure>", 
                                   lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<MouseWheel>", self._on_mousewheel)
        
        # 右侧：已选择食物列表
        right_frame = ttk.LabelFrame(content_frame, text="📋 已选择的食物", 
                                    style='Custom.TLabelframe', padding="15")
        right_frame.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(10, 0))
        right_frame.columnconfigure(0, weight=1)
        right_frame.rowconfigure(0, weight=1)
        
        # 已选择食物列表（带滚动条）
        list_container = tk.Frame(right_frame, bg=self.colors['light'])
        list_container.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 15))
        list_container.columnconfigure(0, weight=1)
        list_container.rowconfigure(0, weight=1)
        
        list_scrollbar = ttk.Scrollbar(list_container)
        list_scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        
        self.selected_list = tk.Listbox(list_container, yscrollcommand=list_scrollbar.set, 
                                       height=20, bg='white', 
                                       font=('Microsoft YaHei UI', 10),
                                       selectbackground=self.colors['primary'],
                                       selectforeground='white',
                                       borderwidth=1, relief='solid')
        self.selected_list.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        list_scrollbar.config(command=self.selected_list.yview)
        
        # 按钮区域
        button_container = tk.Frame(right_frame, bg=self.colors['light'])
        button_container.grid(row=1, column=0, sticky=(tk.W, tk.E))
        
        # 删除按钮
        delete_btn = ttk.Button(button_container, text="🗑️ 删除选中", 
                              style='Warning.TButton', command=self.remove_selected_food)
        delete_btn.pack(fill=tk.X, pady=(0, 8))
        
        # 确认选择按钮
        confirm_btn = ttk.Button(button_container, text="✅ 确认选择", 
                                style='Success.TButton', command=self.confirm_selection)
        confirm_btn.pack(fill=tk.X, pady=(0, 8))
        
        # 清空按钮
        clear_btn = ttk.Button(button_container, text="🧹 清空全部", 
                             style='Danger.TButton', command=self.clear_all)
        clear_btn.pack(fill=tk.X)
        
        # 初始化食物按钮
        self.update_food_buttons()
    
    def create_header(self, parent):
        """创建顶部标题栏"""
        header_frame = tk.Frame(parent, bg=self.colors['primary'], height=80)
        header_frame.pack(fill=tk.X, pady=(0, 15))
        header_frame.pack_propagate(False)
        
        # 标题
        title_label = tk.Label(header_frame, text="🥗 健康膳食评分系统",
                             bg=self.colors['primary'], fg='white',
                             font=('Microsoft YaHei UI', 20, 'bold'))
        title_label.pack(side=tk.LEFT, padx=20, pady=20)
        
        # 副标题
        subtitle_label = tk.Label(header_frame, text="基于深度学习的智能膳食评估",
                                bg=self.colors['primary'], fg='#ecf0f1',
                                font=('Microsoft YaHei UI', 10))
        subtitle_label.pack(side=tk.LEFT, padx=10, pady=25)
        
        # 统计信息
        stats_frame = tk.Frame(header_frame, bg=self.colors['primary'])
        stats_frame.pack(side=tk.RIGHT, padx=20)
        
        self.food_count_label = tk.Label(stats_frame, text=f"📊 数据库: {len(self.foods)} 种食物",
                                       bg=self.colors['primary'], fg='white',
                                       font=('Microsoft YaHei UI', 10))
        self.food_count_label.pack()
    
    def _on_mousewheel(self, event):
        """处理鼠标滚轮事件"""
        self.canvas.yview_scroll(int(-1*(event.delta/120)), "units")
    
    def update_food_buttons(self, event=None):
        """根据选择的类别和搜索关键词更新食物按钮"""
        # 清空现有按钮
        for widget in self.food_buttons_frame.winfo_children():
            widget.destroy()
        
        # 获取选择的类别和搜索关键词
        category = self.category_var.get()
        search_text = self.search_var.get().lower()
        
        # 筛选食物
        filtered_foods = []
        if category == "全部":
            foods = self.foods
        else:
            foods = self.categories[category]
        
        for food in foods:
            if search_text in food['食物名称'].lower():
                filtered_foods.append(food)
        
        # 创建按钮（每个类别分区块显示）
        current_category = None
        row = 0
        col = 0
        max_cols = 4  # 每行4个按钮
        
        for food in filtered_foods:
            # 如果是新类别，显示类别标题
            if category == "全部" and food['类别'] != current_category:
                current_category = food['类别']
                col = 0
                row += 1
                
                # 类别标题背景
                category_bg = tk.Frame(self.food_buttons_frame, bg=self.colors['primary'])
                category_bg.grid(row=row, column=0, columnspan=max_cols, 
                               sticky=(tk.W, tk.E), pady=(15, 5))
                
                category_label = tk.Label(category_bg, text=f"  {current_category}  ", 
                                         bg=self.colors['primary'], fg='white',
                                         font=('Microsoft YaHei UI', 11, 'bold'),
                                         padx=10, pady=5)
                category_label.pack(anchor=tk.W)
                
                row += 1
                col = 0
            
            # 创建食物按钮容器
            btn_container = tk.Frame(self.food_buttons_frame, bg=self.colors['light'])
            btn_container.grid(row=row, column=col, padx=6, pady=6)
            
            # 创建食物按钮
            food_info = f"{food['食物名称']}\n🔥 {food['热量(kcal)']} kcal"
            btn = tk.Button(btn_container, text=food_info, 
                          command=lambda f=food: self.add_food(f),
                          wraplength=110, height=4, width=14,
                          bg='white', fg=self.colors['dark'],
                          relief=tk.FLAT, cursor='hand2',
                          font=('Microsoft YaHei UI', 9),
                          activebackground=self.colors['primary'],
                          activeforeground='white',
                          borderwidth=1,
                          highlightbackground=self.colors['primary'],
                          highlightthickness=1)
            btn.pack(fill=tk.BOTH, expand=True)
            
            # 添加悬停效果
            btn.bind('<Enter>', lambda e, b=btn: self.on_button_enter(b))
            btn.bind('<Leave>', lambda e, b=btn: self.on_button_leave(b))
            
            col += 1
            if col >= max_cols:
                col = 0
                row += 1
        
        # 更新滚动区域
        self.food_buttons_frame.update_idletasks()
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))
    
    def on_button_enter(self, button):
        """按钮悬停效果"""
        button.config(bg=self.colors['primary'], fg='white')
    
    def on_button_leave(self, button):
        """按钮离开效果"""
        button.config(bg='white', fg=self.colors['dark'])
    
    def add_food(self, food):
        """添加食物到已选择列表，弹出质量选择窗口"""
        # 创建质量选择弹窗
        quantity_window = tk.Toplevel(self.root)
        quantity_window.title(f"选择质量 - {food['食物名称']}")
        quantity_window.geometry("450x420")
        quantity_window.configure(bg=self.colors['light'])
        quantity_window.resizable(False, False)
        quantity_window.transient(self.root)
        quantity_window.grab_set()
        
        # 居中显示
        quantity_window.update_idletasks()
        x = (quantity_window.winfo_screenwidth() // 2) - (450 // 2)
        y = (quantity_window.winfo_screenheight() // 2) - (420 // 2)
        quantity_window.geometry(f"450x420+{x}+{y}")
        
        # 主容器
        main_frame = tk.Frame(quantity_window, bg=self.colors['light'])
        main_frame.pack(fill=tk.BOTH, expand=True, padx=25, pady=25)
        
        # 食物名称
        food_name_label = tk.Label(main_frame, text=f"🍽️ {food['食物名称']}",
                                   bg=self.colors['light'], fg=self.colors['dark'],
                                   font=('Microsoft YaHei UI', 14, 'bold'))
        food_name_label.pack(pady=(0, 12))
        
        # 类别和热量信息
        info_label = tk.Label(main_frame, 
                             text=f"类别: {food['类别']} | 热量: {food['热量(kcal)']} kcal/100{self.get_unit(food)}",
                             bg=self.colors['light'], fg=self.colors['dark'],
                             font=('Microsoft YaHei UI', 10))
        info_label.pack(pady=(0, 15))
        
        # 质量输入
        quantity_frame = tk.Frame(main_frame, bg=self.colors['light'])
        quantity_frame.pack(pady=(0, 15))
        
        tk.Label(quantity_frame, text="请输入质量:", 
                bg=self.colors['light'], fg=self.colors['dark'],
                font=('Microsoft YaHei UI', 11)).pack(anchor=tk.W)
        
        quantity_entry = ttk.Entry(quantity_frame, style='Custom.TEntry', width=22)
        quantity_entry.pack(pady=(5, 0))
        quantity_entry.focus()
        
        # 单位标签
        unit_label = tk.Label(quantity_frame, text=f"单位: {self.get_unit(food)}",
                             bg=self.colors['light'], fg=self.colors['dark'],
                             font=('Microsoft YaHei UI', 10))
        unit_label.pack(pady=(5, 0))
        
        # 常用质量选项
        common_frame = tk.Frame(main_frame, bg=self.colors['light'])
        common_frame.pack(pady=(0, 15))
        
        tk.Label(common_frame, text="常用质量（点击快速选择）:", 
                bg=self.colors['light'], fg=self.colors['dark'],
                font=('Microsoft YaHei UI', 10, 'bold')).pack(anchor=tk.W)
        
        common_quantities = self.get_common_quantities(food['类别'])
        
        # 创建两行按钮，每行2个
        for row in range(2):
            btn_row_frame = tk.Frame(common_frame, bg=self.colors['light'])
            btn_row_frame.pack(pady=(4 if row == 0 else 0, 0))
            
            for col in range(2):
                idx = row * 2 + col
                if idx < len(common_quantities):
                    qty = common_quantities[idx]
                    btn = tk.Button(btn_row_frame, text=f"{qty} {self.get_unit(food)}", 
                                   width=16, height=1,
                                   command=lambda q=qty, e=quantity_entry: (e.delete(0, tk.END), e.insert(0, str(q))),
                                   bg=self.colors['primary'], fg='white',
                                   relief=tk.FLAT, cursor='hand2',
                                   font=('Microsoft YaHei UI', 10, 'bold'),
                                   activebackground=self.colors['secondary'],
                                   activeforeground='white')
                    btn.pack(side=tk.LEFT, padx=5, pady=3)
        
        # 按钮区域
        btn_container = tk.Frame(main_frame, bg=self.colors['light'])
        btn_container.pack(fill=tk.X, pady=(10, 0))
        
        def confirm_quantity():
            try:
                quantity = float(quantity_entry.get())
                if quantity <= 0:
                    messagebox.showerror("错误", "质量必须大于0！")
                    return
                
                # 添加到已选择列表（包含质量信息）
                selected_item = {
                    'food_name': food['食物名称'],
                    'quantity': quantity,
                    'unit': self.get_unit(food),
                    'food_data': food
                }
                self.selected_foods.append(selected_item)
                self.update_selected_list()
                quantity_window.destroy()
                
            except ValueError:
                messagebox.showerror("错误", "请输入有效的数字！")
        
        def cancel():
            quantity_window.destroy()
        
        confirm_btn = tk.Button(btn_container, text="✅ 确认", 
                               command=confirm_quantity,
                               bg=self.colors['secondary'], fg='white',
                               font=('Microsoft YaHei UI', 11),
                               relief=tk.FLAT, cursor='hand2',
                               padx=25, pady=10)
        confirm_btn.pack(side=tk.LEFT, padx=(0, 10), expand=True, fill=tk.X)
        
        cancel_btn = tk.Button(btn_container, text="❌ 取消", 
                              command=cancel,
                              bg=self.colors['accent'], fg='white',
                              font=('Microsoft YaHei UI', 11),
                              relief=tk.FLAT, cursor='hand2',
                              padx=25, pady=10)
        cancel_btn.pack(side=tk.RIGHT, expand=True, fill=tk.X)
        
        # 绑定回车键
        quantity_entry.bind('<Return>', lambda e: confirm_quantity())
        quantity_window.bind('<Escape>', lambda e: cancel())
    
    def get_unit(self, food):
        """根据食物类别返回单位"""
        liquid_foods = ['牛奶', '豆浆', '豆奶', '酸奶', '橙汁', '可乐', '茶', '咖啡', '啤酒']
        if food['食物名称'] in liquid_foods:
            return 'ml'
        return 'g'
    
    def get_common_quantities(self, category):
        """根据类别返回常用质量选项"""
        common_map = {
            '主食类': [100, 150, 200, 300],
            '肉类': [50, 100, 150, 200],
            '蛋奶类': [50, 100, 150, 200],
            '蔬菜类': [100, 150, 200, 250],
            '水果类': [100, 150, 200, 250],
            '坚果类': [10, 20, 30, 50],
            '饮料类': [100, 200, 250, 500]
        }
        return common_map.get(category, [50, 100, 150, 200])
    
    def remove_selected_food(self):
        """删除选中的食物"""
        selection = self.selected_list.curselection()
        if selection:
            index = selection[0]
            food = self.selected_foods.pop(index)
            self.update_selected_list()
        else:
            messagebox.showinfo("提示", "请先选择要删除的食物")
    
    def clear_all(self):
        """清空所有已选择的食物"""
        if self.selected_foods:
            if messagebox.askyesno("确认", "确定要清空所有已选择的食物吗？"):
                self.selected_foods.clear()
                self.update_selected_list()
        else:
            messagebox.showinfo("提示", "列表已经是空的了")
    
    def confirm_selection(self):
        """确认选择，显示选中食物的详细信息"""
        if not self.selected_foods:
            messagebox.showinfo("提示", "请先选择一些食物！")
            return
        
        # 提取食物和质量信息列表
        selected_food_items = []
        for item in self.selected_foods:
            if isinstance(item, dict):
                # 新格式：包含质量信息
                selected_food_items.append({
                    'food_name': item['food_name'],
                    'quantity': item['quantity']
                })
            else:
                # 旧格式：仅食物对象
                selected_food_items.append({
                    'food_name': item['食物名称'],
                    'quantity': 100  # 默认100g
                })
        
        # 使用数据转化模块的函数计算营养总值（根据实际质量）
        total_nutrition = calculate_total_nutrition(selected_food_items)
        
        # 使用模型预测膳食评分
        meal_score = self.predict_meal_score(total_nutrition)
        
        # 创建确认窗口
        confirm_window = tk.Toplevel(self.root)
        confirm_window.title("🎯 膳食评分结果")
        confirm_window.geometry("1000x800")
        confirm_window.configure(bg=self.colors['light'])
        confirm_window.transient(self.root)
        confirm_window.grab_set()
        
        # 创建主容器
        main_container = tk.Frame(confirm_window, bg=self.colors['light'])
        main_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # 评分显示区域（顶部）
        score_frame = tk.Frame(main_container, bg='white', relief=tk.RAISED, 
                             borderwidth=1, highlightbackground=self.colors['primary'],
                             highlightthickness=2)
        score_frame.pack(fill=tk.X, pady=(0, 20), ipadx=20, ipady=20)
        
        if meal_score is not None:
            score_level = self.get_score_color(meal_score)
            score_color = self.get_score_color_rgb(meal_score)
            
            # 左侧：评分数字
            score_left = tk.Frame(score_frame, bg='white')
            score_left.pack(side=tk.LEFT, padx=30)
            
            score_number = tk.Label(score_left, text=f"{meal_score:.1f}", 
                                   font=('Microsoft YaHei UI', 72, 'bold'),
                                   fg=score_color, bg='white')
            score_number.pack()
            
            score_total = tk.Label(score_left, text="/ 100 分", 
                                  font=('Microsoft YaHei UI', 14),
                                  fg=self.colors['dark'], bg='white')
            score_total.pack(pady=(0, 10))
            
            # 右侧：评分等级和建议
            score_right = tk.Frame(score_frame, bg='white')
            score_right.pack(side=tk.LEFT, padx=30, fill=tk.BOTH, expand=True)
            
            level_label = tk.Label(score_right, text=score_level, 
                                  font=('Microsoft YaHei UI', 24, 'bold'),
                                  fg=score_color, bg='white')
            level_label.pack(pady=(0, 15))
            
            advice_text = self.get_score_advice(meal_score)
            advice_label = tk.Label(score_right, text=advice_text,
                                   font=('Microsoft YaHei UI', 11),
                                   fg=self.colors['dark'], bg='white',
                                   wraplength=400, justify=tk.LEFT)
            advice_label.pack()
        else:
            error_label = tk.Label(score_frame, text="⚠️ 评分计算失败", 
                                 font=('Microsoft YaHei UI', 20, 'bold'),
                                 fg=self.colors['accent'], bg='white')
            error_label.pack(pady=20)
        
        # 详细信息区域
        info_frame = tk.Frame(main_container, bg=self.colors['light'])
        info_frame.pack(fill=tk.BOTH, expand=True)
        info_frame.columnconfigure(0, weight=1)
        info_frame.columnconfigure(1, weight=1)
        info_frame.rowconfigure(0, weight=1)
        
        # 左侧：食物列表
        food_list_frame = ttk.LabelFrame(info_frame, text="📝 已选择食物", 
                                        style='Custom.TLabelframe', padding="15")
        food_list_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), 
                           padx=(0, 10))
        
        food_text = tk.Text(food_list_frame, wrap=tk.WORD, font=('Microsoft YaHei UI', 10),
                          bg='white', borderwidth=1, relief='solid')
        food_text.pack(fill=tk.BOTH, expand=True)
        
        food_text.insert(tk.END, f"共选择 {total_nutrition['食物数量']} 种食物\n\n")
        
        # 显示食物详情（包含质量）
        if '食物详情' in total_nutrition and total_nutrition['食物详情']:
            for i, detail in enumerate(total_nutrition['食物详情'], 1):
                food_text.insert(tk.END, 
                    f"{i}. {detail['food_name']}: {detail['quantity']}{detail['unit']}\n")
        else:
            # 兼容旧格式
            for i, food in enumerate(total_nutrition['食物列表'], 1):
                food_text.insert(tk.END, f"{i}. {food}\n")
        
        food_text.config(state=tk.DISABLED)
        
        # 右侧：营养总值
        nutrition_frame = ttk.LabelFrame(info_frame, text="💊 营养总值", 
                                        style='Custom.TLabelframe', padding="15")
        nutrition_frame.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), 
                           padx=(10, 0))
        
        nutrition_text = tk.Text(nutrition_frame, wrap=tk.WORD, 
                                font=('Microsoft YaHei UI', 10),
                                bg='white', borderwidth=1, relief='solid')
        nutrition_text.pack(fill=tk.BOTH, expand=True)
        
        nutrition_data = [
            ("🔥 热量", total_nutrition['热量(kcal)'], "kcal"),
            ("🥩 蛋白质", total_nutrition['蛋白质(g)'], "g"),
            ("🧈 脂肪", total_nutrition['脂肪(g)'], "g"),
            ("🍚 碳水化合物", total_nutrition['碳水化合物(g)'], "g"),
            ("🥦 膳食纤维", total_nutrition['膳食纤维(g)'], "g"),
            ("🦴 钙", total_nutrition['钙(mg)'], "mg"),
            ("🩸 铁", total_nutrition['铁(mg)'], "mg"),
            ("🍊 维生素C", total_nutrition['维生素C(mg)'], "mg"),
            ("👁️ 维生素A", total_nutrition['维生素A(μg)'], "μg"),
            ("🧂 钠", total_nutrition['钠(mg)'], "mg"),
        ]
        
        max_length = max(len(name) for name, _, _ in nutrition_data)
        for name, value, unit in nutrition_data:
            nutrition_text.insert(tk.END, f"{name.ljust(max_length)}: {value:>7.1f} {unit}\n")
        
        nutrition_text.config(state=tk.DISABLED)
        
        # 底部按钮
        btn_frame = tk.Frame(main_container, bg=self.colors['light'])
        btn_frame.pack(fill=tk.X, pady=(20, 0))
        
        close_btn = tk.Button(btn_frame, text="关闭窗口", 
                            command=confirm_window.destroy,
                            bg=self.colors['dark'], fg='white',
                            font=('Microsoft YaHei UI', 11),
                            relief=tk.FLAT, cursor='hand2',
                            padx=20, pady=8)
        close_btn.pack(side=tk.RIGHT)
    
    def get_score_advice(self, score):
        """根据评分获取建议"""
        if score >= 85:
            return "太棒了！您的膳食非常健康，营养均衡，请继续保持这种饮食习惯！"
        elif score >= 75:
            return "很不错！您的膳食健康程度良好，继续保持，适当增加蔬菜水果摄入会更完美。"
        elif score >= 65:
            return "膳食水平中等，建议增加蔬菜、水果和优质蛋白质的摄入，减少高热量食物。"
        elif score >= 55:
            return "膳食营养偏低，建议调整饮食结构，多吃蔬菜水果，少吃油炸和高糖食物。"
        else:
            return "⚠️ 膳食需要改善！建议立即调整饮食，咨询营养师，制定健康的饮食计划。"
    
    def get_score_color(self, score):
        """根据评分返回等级描述"""
        if score >= 85:
            return "优秀 ⭐⭐⭐⭐⭐"
        elif score >= 75:
            return "良好 ⭐⭐⭐⭐"
        elif score >= 65:
            return "中等 ⭐⭐⭐"
        elif score >= 55:
            return "及格 ⭐⭐"
        else:
            return "需改善 ⭐"
    
    def get_score_color_rgb(self, score):
        """根据评分返回颜色代码"""
        if score >= 85:
            return "#27AE60"  # 绿色 - 优秀
        elif score >= 75:
            return "#2ECC71"  # 浅绿色 - 良好
        elif score >= 65:
            return "#F39C12"  # 橙色 - 中等
        elif score >= 55:
            return "#E67E22"  # 深橙色 - 及格
        else:
            return "#E74C3C"  # 红色 - 需改善
    
    def save_selection(self, window, meal_score):
        """保存选择的食物列表、营养总值和膳食评分到文件"""
        try:
            import json
            
            # 提取食物和质量信息列表
            selected_food_items = []
            for item in self.selected_foods:
                if isinstance(item, dict):
                    # 新格式：包含质量信息
                    selected_food_items.append({
                        'food_name': item['food_name'],
                        'quantity': item['quantity']
                    })
                else:
                    # 旧格式：仅食物对象
                    selected_food_items.append({
                        'food_name': item['食物名称'],
                        'quantity': 100  # 默认100g
                    })
            
            # 使用数据转化模块的函数计算营养总值（根据实际质量）
            total_nutrition = calculate_total_nutrition(selected_food_items)
            
            # 准备保存的数据
            save_data = {
                '食物详情': total_nutrition.get('食物详情', []),
                '选择的食物': total_nutrition['食物列表'],
                '食物数量': total_nutrition['食物数量'],
                '膳食健康评分': round(meal_score, 2) if meal_score is not None else None,
                '评分等级': self.get_score_color(meal_score) if meal_score is not None else None,
                '营养总值': {
                    '热量(kcal)': round(total_nutrition['热量(kcal)'], 2),
                    '蛋白质(g)': round(total_nutrition['蛋白质(g)'], 2),
                    '脂肪(g)': round(total_nutrition['脂肪(g)'], 2),
                    '碳水化合物(g)': round(total_nutrition['碳水化合物(g)'], 2),
                    '膳食纤维(g)': round(total_nutrition['膳食纤维(g)'], 2),
                    '钙(mg)': round(total_nutrition['钙(mg)'], 2),
                    '铁(mg)': round(total_nutrition['铁(mg)'], 2),
                    '维生素C(mg)': round(total_nutrition['维生素C(mg)'], 2),
                    '维生素A(μg)': round(total_nutrition['维生素A(μg)'], 2),
                    '钠(mg)': round(total_nutrition['钠(mg)'], 2)
                }
            }
            
            with open('./data/selected_foods.json', 'w', encoding='utf-8') as f:
                json.dump(save_data, f, ensure_ascii=False, indent=2)
            
            messagebox.showinfo("成功", "选择的食物、营养总值和膳食评分已保存到 ./data/selected_foods.json")
        except Exception as e:
            messagebox.showerror("错误", f"保存失败: {e}")
    
    def update_selected_list(self):
        """更新已选择食物列表的显示"""
        self.selected_list.delete(0, tk.END)
        for i, item in enumerate(self.selected_foods):
            if isinstance(item, dict):
                # 新格式：包含质量信息
                food_name = item['food_name']
                quantity = item['quantity']
                unit = item['unit']
                food_data = item['food_data']
                self.selected_list.insert(tk.END, 
                    f"{i+1}. {food_name} - {quantity}{unit} ({food_data['类别']})")
            else:
                # 旧格式：仅食物对象
                self.selected_list.insert(tk.END, 
                    f"{i+1}. {item['食物名称']} - {item['类别']} ({item['热量(kcal)']} kcal)")

def main():
    root = tk.Tk()
    
    # 设置主题
    style = ttk.Style()
    style.theme_use('clam')
    
    app = FoodSelectorApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()