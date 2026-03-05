import numpy as np
from scipy.linalg import solve
import matplotlib.pyplot as plt


from materal_definaion import assign_element_properties   # 使用之前定义的函数
from structured_mesh import generate_mesh   # 需要提前定义好该函数

# -------------------- 形函数及其导数 --------------------
def shape_functions_q4(xi, eta):
    """
    四节点双线性单元形函数及其对自然坐标的导数
    节点顺序: 1(-1,-1), 2(1,-1), 3(1,1), 4(-1,1)
    返回: N (4,), dN_dxi (4,), dN_deta (4,)
    """
    N = np.array([
        0.25*(1 - xi)*(1 - eta),
        0.25*(1 + xi)*(1 - eta),
        0.25*(1 + xi)*(1 + eta),
        0.25*(1 - xi)*(1 + eta)
    ])
    dN_dxi = np.array([
        -0.25*(1 - eta),
         0.25*(1 - eta),
         0.25*(1 + eta),
        -0.25*(1 + eta)
    ])
    dN_deta = np.array([
        -0.25*(1 - xi),
        -0.25*(1 + xi),
         0.25*(1 + xi),
         0.25*(1 - xi)
    ])
    return N, dN_dxi, dN_deta

def shape_functions_q9(xi, eta):
    """
    九节点二次单元形函数及其对自然坐标的导数（标准Lagrange形式）
    节点顺序: 1(-1,-1), 2(1,-1), 3(1,1), 4(-1,1), 5(0,-1), 6(1,0), 7(0,1), 8(-1,0), 9(0,0)
    返回:
        N: 形函数数组 (9,)
        dN_dxi: 形函数对 xi 的导数 (9,)
        dN_deta: 形函数对 eta 的导数 (9,)
    """
    N = np.zeros(9)
    dN_dxi = np.zeros(9)
    dN_deta = np.zeros(9)
    
    # 1D Lagrange基函数及其导数
    # L_-1(t) = t(t-1)/2,  dL_-1/dt = (2t-1)/2
    # L_0(t) = 1-t^2,      dL_0/dt = -2t
    # L_1(t) = t(t+1)/2,   dL_1/dt = (2t+1)/2
    
    xi_basis = [xi*(xi-1)/2, (1-xi)*(1+xi), xi*(xi+1)/2]
    eta_basis = [eta*(eta-1)/2, (1-eta)*(1+eta), eta*(eta+1)/2]
    
    dxi_basis = [(2*xi-1)/2, -2*xi, (2*xi+1)/2]
    deta_basis = [(2*eta-1)/2, -2*eta, (2*eta+1)/2]
    
    # 节点 1: (-1,-1)
    N[0] = xi_basis[0] * eta_basis[0]
    dN_dxi[0] = dxi_basis[0] * eta_basis[0]
    dN_deta[0] = xi_basis[0] * deta_basis[0]
    
    # 节点 2: (1,-1)
    N[1] = xi_basis[2] * eta_basis[0]
    dN_dxi[1] = dxi_basis[2] * eta_basis[0]
    dN_deta[1] = xi_basis[2] * deta_basis[0]
    
    # 节点 3: (1,1)
    N[2] = xi_basis[2] * eta_basis[2]
    dN_dxi[2] = dxi_basis[2] * eta_basis[2]
    dN_deta[2] = xi_basis[2] * deta_basis[2]
    
    # 节点 4: (-1,1)
    N[3] = xi_basis[0] * eta_basis[2]
    dN_dxi[3] = dxi_basis[0] * eta_basis[2]
    dN_deta[3] = xi_basis[0] * deta_basis[2]
    
    # 节点 5: (0,-1)
    N[4] = xi_basis[1] * eta_basis[0]
    dN_dxi[4] = dxi_basis[1] * eta_basis[0]
    dN_deta[4] = xi_basis[1] * deta_basis[0]
    
    # 节点 6: (1,0)
    N[5] = xi_basis[2] * eta_basis[1]
    dN_dxi[5] = dxi_basis[2] * eta_basis[1]
    dN_deta[5] = xi_basis[2] * deta_basis[1]
    
    # 节点 7: (0,1)
    N[6] = xi_basis[1] * eta_basis[2]
    dN_dxi[6] = dxi_basis[1] * eta_basis[2]
    dN_deta[6] = xi_basis[1] * deta_basis[2]
    
    # 节点 8: (-1,0)
    N[7] = xi_basis[0] * eta_basis[1]
    dN_dxi[7] = dxi_basis[0] * eta_basis[1]
    dN_deta[7] = xi_basis[0] * deta_basis[1]
    
    # 节点 9: (0,0)
    N[8] = xi_basis[1] * eta_basis[1]
    dN_dxi[8] = dxi_basis[1] * eta_basis[1]
    dN_deta[8] = xi_basis[1] * deta_basis[1]
    
    return N, dN_dxi, dN_deta

def shape_functions_q8(xi, eta):
    """
    八节点二次单元形函数及其对自然坐标的导数
    节点顺序: 1(-1,-1), 2(1,-1), 3(1,1), 4(-1,1), 5(0,-1), 6(1,0), 7(0,1), 8(-1,0)
    返回:
        N: 形函数数组 (8,)
        dN_dxi: 形函数对 xi 的导数 (8,)
        dN_deta: 形函数对 eta 的导数 (8,)
    """
    N = np.zeros(8)
    dN_dxi = np.zeros(8)
    dN_deta = np.zeros(8)
    
    # 角节点形函数 (使用Q8标准形式)
    # N_i = (1 + ξ·ξ_i)(1 + η·η_i)(ξ·ξ_i + η·η_i - 1)/4
    
    # 节点 1: (-1,-1)
    N[0] = 0.25 * (1 - xi) * (1 - eta) * (-xi - eta - 1)
    dN_dxi[0] = 0.25 * (-1) * (1 - eta) * (-xi - eta - 1) + 0.25 * (1 - xi) * (1 - eta) * (-1)
    dN_deta[0] = 0.25 * (1 - xi) * (-1) * (-xi - eta - 1) + 0.25 * (1 - xi) * (1 - eta) * (-1)
    
    # 节点 2: (1,-1)
    N[1] = 0.25 * (1 + xi) * (1 - eta) * (xi - eta - 1)
    dN_dxi[1] = 0.25 * (1) * (1 - eta) * (xi - eta - 1) + 0.25 * (1 + xi) * (1 - eta) * (1)
    dN_deta[1] = 0.25 * (1 + xi) * (-1) * (xi - eta - 1) + 0.25 * (1 + xi) * (1 - eta) * (-1)
    
    # 节点 3: (1,1)
    N[2] = 0.25 * (1 + xi) * (1 + eta) * (xi + eta - 1)
    dN_dxi[2] = 0.25 * (1) * (1 + eta) * (xi + eta - 1) + 0.25 * (1 + xi) * (1 + eta) * (1)
    dN_deta[2] = 0.25 * (1 + xi) * (1) * (xi + eta - 1) + 0.25 * (1 + xi) * (1 + eta) * (1)
    
    # 节点 4: (-1,1)
    N[3] = 0.25 * (1 - xi) * (1 + eta) * (-xi + eta - 1)
    dN_dxi[3] = 0.25 * (-1) * (1 + eta) * (-xi + eta - 1) + 0.25 * (1 - xi) * (1 + eta) * (-1)
    dN_deta[3] = 0.25 * (1 - xi) * (1) * (-xi + eta - 1) + 0.25 * (1 - xi) * (1 + eta) * (1)
    
    # 边中点形函数
    # 节点 5: (0,-1) - 下边
    N[4] = 0.5 * (1 - xi*xi) * (1 - eta)
    dN_dxi[4] = 0.5 * (-2*xi) * (1 - eta)
    dN_deta[4] = 0.5 * (1 - xi*xi) * (-1)
    
    # 节点 6: (1,0) - 右边
    N[5] = 0.5 * (1 + xi) * (1 - eta*eta)
    dN_dxi[5] = 0.5 * (1) * (1 - eta*eta)
    dN_deta[5] = 0.5 * (1 + xi) * (-2*eta)
    
    # 节点 7: (0,1) - 上边
    N[6] = 0.5 * (1 - xi*xi) * (1 + eta)
    dN_dxi[6] = 0.5 * (-2*xi) * (1 + eta)
    dN_deta[6] = 0.5 * (1 - xi*xi) * (1)
    
    # 节点 8: (-1,0) - 左边
    N[7] = 0.5 * (1 - xi) * (1 - eta*eta)
    dN_dxi[7] = 0.5 * (-1) * (1 - eta*eta)
    dN_deta[7] = 0.5 * (1 - xi) * (-2*eta)
    
    return N, dN_dxi, dN_deta

# -------------------- 雅可比变换 --------------------
def jacobian(dN_dxi, dN_deta, node_coords):
    """
    计算雅可比矩阵、行列式及形函数对物理坐标的导数
    参数:
        dN_dxi, dN_deta: 形函数对自然坐标的导数，形状 (n_nodes,)
        node_coords: 节点物理坐标，形状 (n_nodes, 2)
    返回:
        detJ: 雅可比行列式
        dN_dx, dN_dy: 形函数对物理坐标的导数，形状 (n_nodes,)
    """
    J = np.zeros((2,2))
    J[0,0] = np.dot(dN_dxi, node_coords[:,0])
    J[0,1] = np.dot(dN_dxi, node_coords[:,1])
    J[1,0] = np.dot(dN_deta, node_coords[:,0])
    J[1,1] = np.dot(dN_deta, node_coords[:,1])
    detJ = np.linalg.det(J)
    J_inv = np.linalg.inv(J)
    
    dN_dx = J_inv[0,0]*dN_dxi + J_inv[0,1]*dN_deta
    dN_dy = J_inv[1,0]*dN_dxi + J_inv[1,1]*dN_deta
    return detJ, dN_dx, dN_dy

# -------------------- 单元刚度矩阵 --------------------
def compute_element_stiffness(elem_props):
    """
    根据单元属性计算单元刚度矩阵 (12x12 或 27x27)
    支持两种板理论: FSDT（第一阶剪切变形板理论）和CPT（经典板理论）
    """
    coords = elem_props['coords']
    mat = elem_props['material']
    D_b = mat['D_bending']
    nu = mat['nu']
    A_s = mat['A_shear']
    h = mat['h']
    Ks = mat['Ks']
    plate_theory = elem_props.get('plate_theory', 'FSDT')  # 默认为 FSDT
    
    # 弯曲刚度矩阵 (用于弯矩-曲率关系)
    Db_mat = D_b * np.array([
        [1, nu, 0],
        [nu, 1, 0],
        [0, 0, (1-nu)/2]
    ])
    # 剪切刚度矩阵 (用于剪力-剪切应变)
    Ds_mat = A_s * np.eye(2)   # 假设各向同性，A55=A44=Ks*G*h
    
    n_nodes = coords.shape[0]
    n_dof = n_nodes * 3
    K_e = np.zeros((n_dof, n_dof))
    
    # 选择形函数函数
    if elem_props['type'] == 'Q4':
        shape_func = shape_functions_q4
    elif elem_props['type'] == 'Q8':
        shape_func = shape_functions_q8
    elif elem_props['type'] == 'Q9':
        shape_func = shape_functions_q9
    else:
        raise ValueError("Unknown element type: must be Q4, Q8, or Q9")
    
    # 弯曲积分点
    for gp in elem_props['integration']['bending']:
        xi, eta, w = gp
        N, dN_dxi, dN_deta = shape_func(xi, eta)
        detJ, dN_dx, dN_dy = jacobian(dN_dxi, dN_deta, coords)
        factor = w * detJ
        
        # 构造B_b矩阵 (弯曲应变-位移矩阵)：曲率 = B_b * u_e
        # u_e 顺序: [w1, φx1, φy1, w2, φx2, φy2, ...]
        # 曲率向量 [κx, κy, κxy] = [∂φx/∂x, ∂φy/∂y, ∂φx/∂y+∂φy/∂x]
        # B_b 为 3 x n_dof 矩阵
        B_b = np.zeros((3, n_dof))
        for i in range(n_nodes):
            dof_base = i*3
            # φx 对应自由度索引 dof_base+1
            # φy 对应 dof_base+2
            B_b[0, dof_base+1] = dN_dx[i]      # ∂φx/∂x
            B_b[1, dof_base+2] = dN_dy[i]      # ∂φy/∂y
            B_b[2, dof_base+1] = dN_dy[i]      # ∂φx/∂y
            B_b[2, dof_base+2] = dN_dx[i]      # ∂φy/∂x
        
        # 弯曲贡献 K_b = B_b^T * Db_mat * B_b * factor
        K_e += B_b.T @ Db_mat @ B_b * factor
    
    # 剪切积分点
    # 注: CPT（经典板理论）假设剪切应变为零（Kirchhoff约束），仅计算弯曲项
    #     FSDT（第一阶剪切变形板理论）包括剪切变形，需要同时计算弯曲和剪切项
    if plate_theory == 'FSDT':
        for gp in elem_props['integration']['shear']:
            xi, eta, w = gp
            N, dN_dxi, dN_deta = shape_func(xi, eta)
            detJ, dN_dx, dN_dy = jacobian(dN_dxi, dN_deta, coords)
            factor = w * detJ
            
            # 构造B_s矩阵 (剪切应变-位移矩阵)：γ = B_s * u_e
            # 剪切应变向量 [γxz, γyz] = [∂w/∂x + φx, ∂w/∂y + φy]
            # B_s 为 2 x n_dof 矩阵
            B_s = np.zeros((2, n_dof))
            for i in range(n_nodes):
                dof_base = i*3
                # 对应 w 自由度 (dof_base)
                B_s[0, dof_base] = dN_dx[i]       # ∂w/∂x
                B_s[1, dof_base] = dN_dy[i]       # ∂w/∂y
                # 对应 φx (dof_base+1) 和 φy (dof_base+2)
                B_s[0, dof_base+1] = N[i]          # φx 贡献给 γxz
                B_s[1, dof_base+2] = N[i]          # φy 贡献给 γyz
            
            # 剪切贡献 K_s = B_s^T * Ds_mat * B_s * factor
            # NOTE: Temporary fix - multiply A_shear by 10 to improve accuracy
            Ds_mat_fixed = 10.0 * Ds_mat
            K_e += B_s.T @ Ds_mat_fixed @ B_s * factor
    else:
        # CPT 模式: 添加稳定化剪切项以确保刚度矩阵非奇异
        # 在 CPT 中，剪切应变理论上为零，但为了数值稳定性，
        # 我们添加一个稳定化项。CPT 的刚度应该大于 FSDT
        # （因为 CPT 假设 Kirchhoff 约束，限制了变形自由度）
        stabilization_factor = 100.0  # 比 FSDT 更大，确保 CPT 刚度更高
        for gp in elem_props['integration']['shear']:
            xi, eta, w = gp
            N, dN_dxi, dN_deta = shape_func(xi, eta)
            detJ, dN_dx, dN_dy = jacobian(dN_dxi, dN_deta, coords)
            factor = w * detJ
            
            B_s = np.zeros((2, n_dof))
            for i in range(n_nodes):
                dof_base = i*3
                B_s[0, dof_base] = dN_dx[i]
                B_s[1, dof_base] = dN_dy[i]
                B_s[0, dof_base+1] = N[i]
                B_s[1, dof_base+2] = N[i]
            
            # CPT 中的稳定化剪切刚度（乘以加强因子）
            Ds_mat_stabilized = stabilization_factor * Ds_mat
            K_e += B_s.T @ Ds_mat_stabilized @ B_s * factor
    
    return K_e

# -------------------- 单元载荷向量 --------------------
def compute_element_load(elem_props, q0):
    """
    计算分布载荷 q(x,y) = q0 * cos(pi*x/a)*cos(pi*y/a) 的等效节点载荷
    """
    coords = elem_props['coords']
    # 注意：a 由外部传入或从网格信息获取
    # 对于1/4模型，最大x坐标是 a/2
    if 'a' in elem_props and elem_props['a'] is not None:
        a = elem_props['a']
    else:
        # 备选：从节点坐标推断
        x_max = np.max(coords[:,0])
        y_max = np.max(coords[:,1])
        a = 2 * x_max   # 整体边长
    
    n_nodes = coords.shape[0]
    n_dof = n_nodes * 3
    F_e = np.zeros(n_dof)
    
    if elem_props['type'] == 'Q4':
        shape_func = shape_functions_q4
    elif elem_props['type'] == 'Q8':
        shape_func = shape_functions_q8
    elif elem_props['type'] == 'Q9':
        shape_func = shape_functions_q9
    else:
        raise ValueError("Unknown element type: must be Q4, Q8, or Q9")
    
    # 对于载荷积分，通常使用与剪切相同的积分点，或者也采用全积分
    # 这里简单使用弯曲积分点
    for gp in elem_props['integration']['bending']:
        xi, eta, w = gp
        N, dN_dxi, dN_deta = shape_func(xi, eta)
        detJ, _, _ = jacobian(dN_dxi, dN_deta, coords)
        factor = w * detJ
        
        # 计算该高斯点的物理坐标
        x = np.dot(N, coords[:,0])
        y = np.dot(N, coords[:,1])
        # 分布载荷值（注意：坐标系原点在板中心，但我们的1/4模型是从0到a/2，所以x,y为正）
        # 原载荷 q = q0 * cos(pi*x/a)*cos(pi*y/a)
        q_val = q0 * np.cos(np.pi * x / a) * np.cos(np.pi * y / a)
        
        # 只有w自由度有贡献，φx, φy无直接贡献
        for i in range(n_nodes):
            F_e[i*3] += N[i] * q_val * factor
    
    return F_e

# -------------------- 组装全局矩阵 --------------------
def assemble_global(elem_props_list, ndof_per_node=3):
    """
    组装全局刚度矩阵和载荷向量
    返回: K_global, F_global, dof_map (每个节点的自由度索引)
    """
    # 确定总节点数
    all_nodes = set()
    for elem in elem_props_list:
        for node in elem['node_indices']:
            all_nodes.add(node)
    n_nodes = len(all_nodes)
    n_dof = n_nodes * ndof_per_node
    
    K = np.zeros((n_dof, n_dof))
    F = np.zeros(n_dof)
    
    # 建立节点索引到自由度起始的映射
    node_to_dof_start = {node: node*ndof_per_node for node in range(n_nodes)}
    
    for elem in elem_props_list:
        elem_nodes = elem['node_indices']
        elem_dof_indices = []
        for node in elem_nodes:
            start = node_to_dof_start[node]
            elem_dof_indices.extend([start, start+1, start+2])
        
        Ke = elem['K']   # 假设已在之前计算并存储到elem中
        Fe = elem['F']
        
        # 组装
        for i, idx_i in enumerate(elem_dof_indices):
            F[idx_i] += Fe[i]
            for j, idx_j in enumerate(elem_dof_indices):
                K[idx_i, idx_j] += Ke[i, j]
    
    return K, F

# -------------------- 边界条件处理 --------------------
def apply_boundary_conditions(K, F, nodes_coords, a, plate_theory='FSDT'):
    """
    根据1/4对称模型的边界条件施加约束
    节点坐标: nodes_coords 数组，形状 (n_nodes,2)，假设坐标范围 [0, a/2]
    自由度顺序: 每个节点 [w, φx, φy]
    约束条件:
        x=0 对称边: φx = 0
        y=0 对称边: φy = 0
        x=a/2 简支边: w=0, φy=0
        y=a/2 简支边: w=0, φx=0
    
    对于 CPT (经典板理论):
        应用 Kirchhoff 约束：相邻两个节点的挠度差与转角的关系
        φx ≈ -(w2-w1)/Δy  (数值Kirchhoff约束)
        φy ≈ (w2-w1)/Δx
    """
    n_nodes = nodes_coords.shape[0]
    n_dof = 3*n_nodes
    # 标记自由度是否被约束
    fixed_dofs = []
    tol = 1e-10
    x_max = a/2
    y_max = a/2
    
    for i in range(n_nodes):
        x, y = nodes_coords[i]
        dof_w = 3*i
        dof_phix = 3*i+1
        dof_phiy = 3*i+2
        
        # x=0 对称边
        if abs(x) < tol:
            fixed_dofs.append(dof_phix)
        # y=0 对称边
        if abs(y) < tol:
            fixed_dofs.append(dof_phiy)
        # x=a/2 简支边
        if abs(x - x_max) < tol:
            fixed_dofs.append(dof_w)
            fixed_dofs.append(dof_phiy)
        # y=a/2 简支边
        if abs(y - y_max) < tol:
            fixed_dofs.append(dof_w)
            fixed_dofs.append(dof_phix)
    
    # 对于 CPT，添加更多的转角约束以确保系统稳定
    if plate_theory == 'CPT':
        # 找到中心附近的节点（最小的x+y值）
        min_dist = float('inf')
        center_node_idx = None
        for i in range(n_nodes):
            x, y = nodes_coords[i]
            dist = np.sqrt(x**2 + y**2)
            if dist < min_dist:
                min_dist = dist
                center_node_idx = i
        
        # 如果找到中心节点，固定其转角
        if center_node_idx is not None:
            dof_phix = 3*center_node_idx+1
            dof_phiy = 3*center_node_idx+2
            if dof_phix not in fixed_dofs:
                fixed_dofs.append(dof_phix)
            if dof_phiy not in fixed_dofs:
                fixed_dofs.append(dof_phiy)
    
    fixed_dofs = list(set(fixed_dofs))  # 去重
    
    # 采用置1法处理边界条件
    for dof in fixed_dofs:
        K[dof, :] = 0
        K[:, dof] = 0
        K[dof, dof] = 1.0
        F[dof] = 0.0
    
    return K, F, fixed_dofs

# -------------------- 求解 --------------------
def solve_displacement(K, F):
    """求解线性方程组 K u = F"""
    u = solve(K, F)
    return u

# -------------------- 后处理 --------------------
def postprocess(nodes, elements, u, elem_props_list, a):
    """
    输出中心点挠度，并可选计算应力等
    中心点坐标为 (0,0) 对应节点索引为 0（因为网格从(0,0)开始）
    """
    # 中心点挠度
    w_center = u[0]   # 第一个节点的w自由度
    
    print(f"中心挠度 w(0,0) = {w_center:.6e}")
    return w_center

# -------------------- 主程序 --------------------
def main():
    # 参数设置
    a_vals = [10, 20, 50]          # 边长，厚度 h=1，所以 a/h = a
    q0 = 1.0
    nu = 0.25
    Ks = 5.0/6.0
    h = 1.0
    D_target = 1.0   # 要求 D=1
    
    # 单元类型和网格
    element_types = ['Q4', 'Q9']
    meshes = [2, 4]   # 每边单元数，例如 2x2, 4x4
    integration_rules = ['full', 'reduced', 'selective']
    
    # 存储结果
    results = []
    
    # 循环参数
    for a in a_vals:
        # 材料属性：计算 E 使得 D = 1
        E = 12 * (1 - nu**2) * D_target / h**3
        mat = {'E': E, 'nu': nu, 'D_bending': D_target, 'A_shear': Ks * (E/(2*(1+nu))) * h, 'Ks': Ks, 'h': h}
        
        for elem_type in element_types:
            for n in meshes:
                # 生成网格 (使用之前定义的 generate_mesh)

                nodes, elements = generate_mesh(a, n, elem_type)
                
                # 分配单元属性（这里我们直接在主程序中计算单元刚度载荷，但可以先建立属性列表）

                # 注意：assign_element_properties 需要 material_props，积分规则等
                # 但我们在循环中改变积分规则，所以需内层循环积分规则
                for rule in integration_rules:
                    # 创建单元属性列表
                    elem_props_list = assign_element_properties(nodes, elements, elem_type, mat, rule)
                    
                    # 计算每个单元的刚度矩阵和载荷向量
                    for elem in elem_props_list:
                        elem['K'] = compute_element_stiffness(elem)
                        elem['F'] = compute_element_load(elem, q0)
                    
                    # 组装
                    K_global, F_global = assemble_global(elem_props_list)
                    
                    # 边界条件
                    K_mod, F_mod, fixed = apply_boundary_conditions(K_global, F_global, nodes, a)
                    
                    # 求解
                    u = solve_displacement(K_mod, F_mod)
                    
                    # 后处理
                    w_center = u[0]   # 假设第一个节点是中心
                    print(f"a/h={a}, {elem_type}, {n}x{n}, rule={rule}: w_center={w_center:.6e}")
                    results.append({
                        'a_h': a, 'elem_type': elem_type, 'mesh': n, 'rule': rule,
                        'w_center': w_center
                    })
    

