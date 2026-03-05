import numpy as np

# -------------------- 材料属性计算 --------------------
def get_material_properties(E=None, nu=0.25, h=1.0, Ks=5.0/6.0):
    """
    计算板弯曲和剪切刚度
    参数:
        E : 弹性模量（若为None，则根据 D=1 反推）
        nu: 泊松比
        h : 板厚
        Ks: 剪切修正系数
    返回:
        包含所有材料常数的字典
    """
    if E is None:
        # 题目设定 D=1，据此计算 E
        D_bending = 1.0
        E = 12 * (1 - nu**2) * D_bending / h**3
    else:
        D_bending = E * h**3 / (12 * (1 - nu**2))
    
    G = E / (2 * (1 + nu))                 # 剪切模量
    A_shear = Ks * G * h                    # 剪切刚度 (Q = A_shear * gamma)
    
    return {
        'E': E,
        'nu': nu,
        'D_bending': D_bending,              # 弯曲刚度 D
        'G': G,
        'A_shear': A_shear,
        'Ks': Ks,
        'h': h
    }

# -------------------- 高斯积分点 --------------------
def get_gauss_points(rule, element_type):
    """
    根据积分规则和单元类型返回高斯点列表，每个元素为 (xi, eta, weight)
    参数:
        rule: 'full' 或 'reduced'
        element_type: 'Q4'、'Q8' 或 'Q9'
    """
    points = []
    if element_type == 'Q4':
        if rule == 'full':
            # 2×2 Gauss-Legendre 点
            gp = 1.0 / np.sqrt(3)
            w = 1.0
            pts = [(-gp, -gp), (gp, -gp), (gp, gp), (-gp, gp)]
            for (xi, eta) in pts:
                points.append((xi, eta, w))
        elif rule == 'reduced':
            # 1×1 中心点
            points.append((0.0, 0.0, 4.0))
        else:
            raise ValueError("rule must be 'full' or 'reduced' for Q4")
    
    elif element_type == 'Q8':
        if rule == 'full':
            # 3×3 Gauss-Legendre 点（与Q9相同）
            sqrt35 = np.sqrt(3.0/5.0)
            xi_vals = [-sqrt35, 0.0, sqrt35]
            w_vals = [5.0/9.0, 8.0/9.0, 5.0/9.0]
            for i, xi in enumerate(xi_vals):
                for j, eta in enumerate(xi_vals):
                    w = w_vals[i] * w_vals[j]
                    points.append((xi, eta, w))
        elif rule == 'reduced':
            # 2×2 Gauss-Legendre 点
            gp = 1.0 / np.sqrt(3)
            w = 1.0
            pts = [(-gp, -gp), (gp, -gp), (gp, gp), (-gp, gp)]
            for (xi, eta) in pts:
                points.append((xi, eta, w))
        else:
            raise ValueError("rule must be 'full' or 'reduced' for Q8")
    
    elif element_type == 'Q9':
        if rule == 'full':
            # 3×3 Gauss-Legendre 点
            sqrt35 = np.sqrt(3.0/5.0)
            xi_vals = [-sqrt35, 0.0, sqrt35]
            w_vals = [5.0/9.0, 8.0/9.0, 5.0/9.0]
            for i, xi in enumerate(xi_vals):
                for j, eta in enumerate(xi_vals):
                    w = w_vals[i] * w_vals[j]
                    points.append((xi, eta, w))
        elif rule == 'reduced':
            # 2×2 Gauss-Legendre 点（同 Q4 full）
            gp = 1.0 / np.sqrt(3)
            w = 1.0
            pts = [(-gp, -gp), (gp, -gp), (gp, gp), (-gp, gp)]
            for (xi, eta) in pts:
                points.append((xi, eta, w))
        else:
            raise ValueError("rule must be 'full' or 'reduced' for Q9")
    else:
        raise ValueError("element_type must be 'Q4', 'Q8', or 'Q9'")
    
    return points

# -------------------- 为每个单元赋予属性 --------------------
def assign_element_properties(nodes, elements, element_type, material_props, integration_rule='full', a=None, plate_theory='FSDT'):
    """
    为每个单元创建一个属性字典，包含节点坐标、全局节点索引、材料、积分点信息等
    参数:
        nodes: 全局节点坐标数组，形状 (n_nodes, 2)
        elements: 单元连接矩阵，每个元素为节点索引列表
        element_type: 'Q4' 或 'Q9'
        material_props: 材料属性字典（由 get_material_properties 返回）
        integration_rule: 'full', 'reduced', 或 'selective'
        a: 板的全长度（用于载荷计算）
        plate_theory: 'FSDT'（第一阶剪切变形板理论）或 'CPT'（经典板理论）
    返回:
        element_props_list: 列表，每个元素是一个单元属性字典
    """
    element_props_list = []
    
    for elem_nodes_idx in elements:
        # 该单元所有节点的全局坐标
        elem_coords = nodes[elem_nodes_idx]   # shape (n_nodes, 2)
        
        # 根据积分规则确定弯曲部分和剪切部分的高斯点
        if integration_rule == 'selective':
            # 选择性积分：弯曲用全积分，剪切用减缩积分
            bending_gauss = get_gauss_points('full', element_type)
            shear_gauss = get_gauss_points('reduced', element_type)
        else:
            # 全积分或减缩积分统一
            gauss_pts = get_gauss_points(integration_rule, element_type)
            bending_gauss = gauss_pts
            shear_gauss = gauss_pts   # 相同
        
        elem_props = {
            'coords': elem_coords,                     # 节点坐标
            'node_indices': elem_nodes_idx,            # 全局节点索引
            'type': element_type,                       # 单元类型
            'material': material_props,                  # 材料属性
            'integration': {
                'bending': bending_gauss,               # 弯曲积分点列表
                'shear': shear_gauss                    # 剪切积分点列表
            },
            'rule': integration_rule,                    # 积分规则标识
            'a': a,                                      # 板长度（用于载荷计算）
            'plate_theory': plate_theory                # 板理论: 'FSDT' 或 'CPT'
        }
        element_props_list.append(elem_props)
    
    return element_props_list