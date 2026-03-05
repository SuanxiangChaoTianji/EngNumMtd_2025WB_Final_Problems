import numpy as np
import matplotlib.pyplot as plt

def generate_mesh(a, n, element_type='Q4'):
    """
    生成1/4对称方板的均匀网格（区域 [0, a/2] x [0, a/2]）
    
    参数:
        a: 板边长
        n: 每边单元数
        element_type: 'Q4'、'Q8' 或 'Q9'
    
    返回:
        nodes: 节点坐标列表，每个元素为 (x, y)
        elements: 单元连接矩阵，每个单元为节点索引列表
    """
    # 网格点坐标（包括边界）
    x = np.linspace(0, a/2, n+1)
    y = np.linspace(0, a/2, n+1)
    
    if element_type == 'Q4':
        # 节点编号: 按行主序，先x后y
        nodes = []
        for j in range(n+1):
            for i in range(n+1):
                nodes.append((x[i], y[j]))
        # 单元连接: 每个单元四个角节点 (左下, 右下, 右上, 左上)
        elements = []
        for j in range(n):
            for i in range(n):
                n0 = j * (n+1) + i
                n1 = j * (n+1) + i + 1
                n2 = (j+1) * (n+1) + i + 1
                n3 = (j+1) * (n+1) + i
                elements.append([n0, n1, n2, n3])
    
    elif element_type == 'Q8':
        # Q8单元：4个角节点 + 4个边中点
        x_corner = x
        y_corner = y
        x_mid = (x[:-1] + x[1:]) / 2   # 每个单元边中点 x 坐标
        y_mid = (y[:-1] + y[1:]) / 2   # 每个单元边中点 y 坐标
        
        # 构建所有唯一点的字典
        node_dict = {}
        nodes = []
        
        # 添加角节点
        for j in range(n+1):
            for i in range(n+1):
                coord = (x[i], y[j])
                node_dict[coord] = len(nodes)
                nodes.append(coord)
        
        # 添加边中点（不包含单元中心）
        # 水平边中点
        for j in range(n):
            for i in range(n):
                # 下边中点
                coord = (x_mid[i], y[j])
                if coord not in node_dict:
                    node_dict[coord] = len(nodes)
                    nodes.append(coord)
                # 上边中点
                coord = (x_mid[i], y[j+1])
                if coord not in node_dict:
                    node_dict[coord] = len(nodes)
                    nodes.append(coord)
        
        # 垂直边中点
        for j in range(n):
            for i in range(n):
                # 左边中点
                coord = (x[i], y_mid[j])
                if coord not in node_dict:
                    node_dict[coord] = len(nodes)
                    nodes.append(coord)
                # 右边中点
                coord = (x[i+1], y_mid[j])
                if coord not in node_dict:
                    node_dict[coord] = len(nodes)
                    nodes.append(coord)
        
        # 构建单元连接 (Q8标准顺序: 1(左下),2(右下),3(右上),4(左上),5(下中),6(右中),7(上中),8(左中))
        elements = []
        for j in range(n):
            for i in range(n):
                n0 = node_dict[(x[i],       y[j])]       # 左下
                n1 = node_dict[(x[i+1],     y[j])]       # 右下
                n2 = node_dict[(x[i+1],     y[j+1])]     # 右上
                n3 = node_dict[(x[i],       y[j+1])]     # 左上
                n4 = node_dict[(x_mid[i],   y[j])]       # 下中
                n5 = node_dict[(x[i+1],     y_mid[j])]   # 右中
                n6 = node_dict[(x_mid[i],   y[j+1])]     # 上中
                n7 = node_dict[(x[i],       y_mid[j])]   # 左中
                elements.append([n0, n1, n2, n3, n4, n5, n6, n7])
                
    elif element_type == 'Q9':
        # 对于Q9，需要额外的节点：边中点和单元中心
        # 先定义角节点坐标（与Q4相同）
        x_corner = x
        y_corner = y
        # 边中点坐标（在x和y方向各增加一层）
        x_mid = (x[:-1] + x[1:]) / 2   # 每个单元边中点 x 坐标
        y_mid = (y[:-1] + y[1:]) / 2   # 每个单元边中点 y 坐标
        
        # 节点列表构建：先角节点，然后边中点，最后单元中心？
        # 更好的做法是逐单元生成节点，避免重复。但为简单，我们按位置生成所有唯一节点。
        # 角节点: 位置为 (x[i], y[j])
        # 边中点: 位置为 (x_mid[i], y[j]) 水平边中点，和 (x[i], y_mid[j]) 垂直边中点
        # 单元中心: 位置为 (x_mid[i], y_mid[j])
        
        # 构建所有唯一点的字典，键为坐标元组，值为节点编号
        node_dict = {}
        nodes = []
        
        # 添加角节点
        for j in range(n+1):
            for i in range(n+1):
                coord = (x[i], y[j])
                node_dict[coord] = len(nodes)
                nodes.append(coord)
        
        # 添加水平边中点（每个单元的下边和上边中点）
        # 注意：内部边中点会被两个单元共享，需要去重
        for j in range(n):      # 单元行
            for i in range(n):  # 单元列
                # 下边中点 (x_mid[i], y[j])
                coord = (x_mid[i], y[j])
                if coord not in node_dict:
                    node_dict[coord] = len(nodes)
                    nodes.append(coord)
                # 上边中点 (x_mid[i], y[j+1])
                coord = (x_mid[i], y[j+1])
                if coord not in node_dict:
                    node_dict[coord] = len(nodes)
                    nodes.append(coord)
        
        # 添加垂直边中点（每个单元的左边和右边中点）
        for j in range(n):
            for i in range(n):
                # 左边中点 (x[i], y_mid[j])
                coord = (x[i], y_mid[j])
                if coord not in node_dict:
                    node_dict[coord] = len(nodes)
                    nodes.append(coord)
                # 右边中点 (x[i+1], y_mid[j])
                coord = (x[i+1], y_mid[j])
                if coord not in node_dict:
                    node_dict[coord] = len(nodes)
                    nodes.append(coord)
        
        # 添加单元中心
        for j in range(n):
            for i in range(n):
                coord = (x_mid[i], y_mid[j])
                if coord not in node_dict:
                    node_dict[coord] = len(nodes)
                    nodes.append(coord)
        
        # 现在构建每个单元的节点连接（按标准Q9顺序）
        # 标准Q9节点顺序: 1(左下),2(右下),3(右上),4(左上),5(下中),6(右中),7(上中),8(左中),9(中心)
        elements = []
        for j in range(n):
            for i in range(n):
                # 角节点
                n0 = node_dict[(x[i],   y[j])]   # 左下
                n1 = node_dict[(x[i+1], y[j])]   # 右下
                n2 = node_dict[(x[i+1], y[j+1])] # 右上
                n3 = node_dict[(x[i],   y[j+1])] # 左上
                # 边中点
                n4 = node_dict[(x_mid[i], y[j])]     # 下中
                n5 = node_dict[(x[i+1], y_mid[j])]   # 右中
                n6 = node_dict[(x_mid[i], y[j+1])]   # 上中
                n7 = node_dict[(x[i], y_mid[j])]     # 左中
                # 中心
                n8 = node_dict[(x_mid[i], y_mid[j])] # 中心
                elements.append([n0, n1, n2, n3, n4, n5, n6, n7, n8])
    else:
        raise ValueError("element_type must be 'Q4', 'Q8', or 'Q9'")
    
    return np.array(nodes), elements

def plot_mesh(nodes, elements, element_type='Q4', show_nodes=True, title=None):
    """
    绘制有限元网格
    """
    plt.figure(figsize=(6,6))
    # 绘制单元边界
    for elem in elements:
        if element_type in ['Q4', 'Q8', 'Q9']:
            # 连接四个角节点形成闭合四边形
            corners = elem[:4] + [elem[0]]  # 回到起点
        else:
            raise ValueError(f"Unknown element_type: {element_type}")
        x_coords = nodes[corners, 0]
        y_coords = nodes[corners, 1]
        plt.plot(x_coords, y_coords, 'b-', linewidth=0.8)
    
    if show_nodes:
        plt.plot(nodes[:,0], nodes[:,1], 'ro', markersize=3)
    
    plt.xlabel('x')
    plt.ylabel('y')
    plt.axis('equal')
    plt.grid(True, linestyle='--', alpha=0.5)
    if title:
        plt.title(title)
    plt.show()

