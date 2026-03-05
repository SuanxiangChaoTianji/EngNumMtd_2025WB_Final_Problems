import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
import os
import matplotlib

# 设置中文字体
matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['font.size'] = 20
matplotlib.rcParams['axes.unicode_minus'] = False
# -------------------- 形函数及其导数（与主程序一致） --------------------
def shape_functions_q4(xi, eta):
    """四节点双线性单元形函数及其导数"""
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
    
    # 角节点形函数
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
    # 节点 5: (0,-1)
    N[4] = 0.5 * (1 - xi*xi) * (1 - eta)
    dN_dxi[4] = 0.5 * (-2*xi) * (1 - eta)
    dN_deta[4] = 0.5 * (1 - xi*xi) * (-1)
    
    # 节点 6: (1,0)
    N[5] = 0.5 * (1 + xi) * (1 - eta*eta)
    dN_dxi[5] = 0.5 * (1) * (1 - eta*eta)
    dN_deta[5] = 0.5 * (1 + xi) * (-2*eta)
    
    # 节点 7: (0,1)
    N[6] = 0.5 * (1 - xi*xi) * (1 + eta)
    dN_dxi[6] = 0.5 * (-2*xi) * (1 + eta)
    dN_deta[6] = 0.5 * (1 - xi*xi) * (1)
    
    # 节点 8: (-1,0)
    N[7] = 0.5 * (1 - xi) * (1 - eta*eta)
    dN_dxi[7] = 0.5 * (-1) * (1 - eta*eta)
    dN_deta[7] = 0.5 * (1 - xi) * (-2*eta)
    
    return N, dN_dxi, dN_deta

def jacobian(dN_dxi, dN_deta, node_coords):
    """计算雅可比矩阵、行列式及形函数对物理坐标的导数"""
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

# -------------------- 计算节点上的应力（平均） --------------------
def compute_nodal_stresses(u, nodes, elem_props_list, material):
    """
    计算每个节点的 σxx 和 σyy（通过单元角节点贡献平均）
    参数:
        u: 整体位移向量，自由度顺序 [w1, φx1, φy1, w2, ...]
        nodes: 节点坐标 (n_nodes, 2)
        elem_props_list: 单元属性列表（每个元素包含 'type', 'node_indices'）
        material: 材料属性字典（包含 D_bending, nu, h）
    返回:
        nodal_sxx: 节点 σxx 数组
        nodal_syy: 节点 σyy 数组
    """
    n_nodes = nodes.shape[0]
    nodal_sxx = np.zeros(n_nodes)
    nodal_syy = np.zeros(n_nodes)
    nodal_sxy = np.zeros(n_nodes)
    nodal_xz = np.zeros(n_nodes)
    nodal_yz = np.zeros(n_nodes)
    nodal_count = np.zeros(n_nodes, dtype=int)

    D_b = material['D_bending']
    nu = material['nu']
    h = material['h']
    I_factor = 12.0 / h**3  # 应力 = M * z * I_factor，取 z = h/2（上表面）

    # 剪切参数
    E = material.get('E', None)
    if E is None:
        # 估算E使得D_bending一致
        E = 12 * (1 - nu**2) * D_b / h**3
    G = E / (2.0 * (1.0 + nu))
    Ks = material.get('Ks', 5.0/6.0)

    for elem in elem_props_list:
        elem_type = elem['type']
        elem_nodes = elem['node_indices']
        elem_coords = nodes[elem_nodes]

        # 提取单元节点位移
        elem_dof = []
        for node in elem_nodes:
            elem_dof.extend([node*3, node*3+1, node*3+2])
        u_elem = u[elem_dof]

        # 角节点对应的自然坐标
        if elem_type == 'Q4':
            corner_xi_eta = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
            shape_func = shape_functions_q4
        elif elem_type == 'Q8':
            corner_xi_eta = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
            shape_func = shape_functions_q8
        elif elem_type == 'Q9':
            corner_xi_eta = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
            shape_func = shape_functions_q9
        else:
            continue

        for local_idx, (xi, eta) in enumerate(corner_xi_eta):
            global_node = elem_nodes[local_idx]
            N, dN_dxi, dN_deta = shape_func(xi, eta)
            detJ, dN_dx, dN_dy = jacobian(dN_dxi, dN_deta, elem_coords)

            # 曲率（弯曲相关）
            kappa_x = np.dot(dN_dx, u_elem[1::3])   # ∂φx/∂x
            kappa_y = np.dot(dN_dy, u_elem[2::3])   # ∂φy/∂y
            kappa_xy = np.dot(dN_dy, u_elem[1::3]) + np.dot(dN_dx, u_elem[2::3])

            # 弯矩与表面弯曲应力
            Mxx = D_b * (kappa_x + nu * kappa_y)
            Myy = D_b * (kappa_y + nu * kappa_x)
            Mxy = D_b * ((1.0 - nu) / 2.0) * kappa_xy
            sxx = Mxx * (h/2.0) * I_factor
            syy = Myy * (h/2.0) * I_factor
            sxy = Mxy * (h/2.0) * I_factor

            # 剪切应力（近似基于Mindlin假设）
            # 计算 w 的梯度
            w_vals = u_elem[0::3]
            w_x = np.dot(dN_dx, w_vals)
            w_y = np.dot(dN_dy, w_vals)
            # 计算 phi 在该点（用 N 加权）
            phi_x_point = np.dot(N, u_elem[1::3])
            phi_y_point = np.dot(N, u_elem[2::3])
            gamma_x = phi_x_point + w_x
            gamma_y = phi_y_point + w_y
            tau_xz = Ks * G * gamma_x
            tau_yz = Ks * G * gamma_y

            nodal_sxx[global_node] += sxx
            nodal_syy[global_node] += syy
            nodal_sxy[global_node] += sxy
            nodal_xz[global_node] += tau_xz
            nodal_yz[global_node] += tau_yz
            nodal_count[global_node] += 1

    # 平均
    for i in range(n_nodes):
        if nodal_count[i] > 0:
            nodal_sxx[i] /= nodal_count[i]
            nodal_syy[i] /= nodal_count[i]
            nodal_sxy[i] /= nodal_count[i]
            nodal_xz[i] /= nodal_count[i]
            nodal_yz[i] /= nodal_count[i]
        else:
            nodal_sxx[i] = np.nan
            nodal_syy[i] = np.nan
            nodal_sxy[i] = np.nan
            nodal_xz[i] = np.nan
            nodal_yz[i] = np.nan

    return nodal_sxx, nodal_syy, nodal_sxy, nodal_xz, nodal_yz

# -------------------- 绘制云图（通用） --------------------
def plot_contour(nodes, elements, nodal_values, title='', filename=None, cmap='viridis', colorbar_label='Value'):
    """
    绘制节点值的填充云图（基于三角形剖分）
    参数:
        nodes: 节点坐标 (n_nodes, 2)
        elements: 单元连接列表（每个元素为节点索引列表，用于生成三角形）
        nodal_values: 节点上的数值数组
        title: 图标题
        filename: 若提供，保存图片到该路径
        cmap: 颜色映射
        colorbar_label: 颜色条标签
    """
    # 将每个四边形拆分为两个三角形
    triangles = []
    for elem in elements:
        # 取前四个角节点（对于 Q9 也适用）
        n0, n1, n2, n3 = elem[:4]
        triangles.append([n0, n1, n2])
        triangles.append([n0, n2, n3])
    tri = Triangulation(nodes[:,0], nodes[:,1], triangles)

    plt.figure(figsize=(7, 7))
    tcf = plt.tripcolor(tri, nodal_values, shading='gouraud', cmap=cmap)
    cbar = plt.colorbar(tcf, label=colorbar_label, pad=0.02)
    cbar.set_label(colorbar_label, fontsize=22)
    cbar.ax.tick_params(labelsize=26)
    plt.title(title, fontsize=32, pad=20)
    plt.xlabel('x', fontsize=26)
    plt.ylabel('y', fontsize=26)
    plt.axis('equal')
    plt.grid(True, linestyle='--', alpha=0.4, linewidth=0.8)
    plt.tight_layout(pad=1.5)

    if filename:
        # 将图片保存到 figures 文件夹
        figures_dir = os.path.join(os.path.dirname(__file__), 'figures')
        os.makedirs(figures_dir, exist_ok=True)
        full_path = os.path.join(figures_dir, filename)
        plt.savefig(full_path, dpi=200, bbox_inches='tight')
    plt.close()

# -------------------- 快捷函数：同时绘制 w, σxx, σyy 云图 --------------------
def plot_all_contours(u, nodes, elements, elem_props_list, material, prefix='', plate_side=None):
    """
    绘制挠度、σxx、σyy 的云图（并保存）
    参数:
        u: 整体位移向量
        nodes, elements, elem_props_list, material: 同前
        prefix: 文件名前缀
        plate_side: 正方形板边长（用于无量纲化，如None则不进行无量纲化）
    """
    # 有量纲挠度
    w_nodes = u[0::3]
    
    # 无量纲化处理
    if plate_side is not None:
        w_nodes_dimensionless = w_nodes * 100.0 / (plate_side ** 4)
        plot_contour(nodes, elements, w_nodes_dimensionless, 
                     title=f'Normalized Deflection $\\bar{{w}}$ (a={plate_side})', 
                     filename=f'{prefix}_w_dimensionless.png',
                     cmap='coolwarm', colorbar_label='$\\bar{w}$')
    
    # 绘制有量纲挠度
    plot_contour(nodes, elements, w_nodes, 
                 title=f'Deflection w (a={plate_side})', 
                 filename=f'{prefix}_w.png',
                 cmap='coolwarm', colorbar_label='w')

    # 计算节点应力（返回包含剪切分量）
    nodal_sxx, nodal_syy, nodal_sxy, nodal_xz, nodal_yz = compute_nodal_stresses(u, nodes, elem_props_list, material)

    plot_contour(nodes, elements, nodal_sxx, title='σxx (top surface)', filename=f'{prefix}_sxx.png', cmap='coolwarm', colorbar_label='σxx')
    plot_contour(nodes, elements, nodal_syy, title='σyy (top surface)', filename=f'{prefix}_syy.png', cmap='coolwarm', colorbar_label='σyy')
    plot_contour(nodes, elements, nodal_sxy, title='σxy (top surface)', filename=f'{prefix}_sxy.png', cmap='coolwarm', colorbar_label='σxy')
    plot_contour(nodes, elements, nodal_xz, title='σxz (top surface)', filename=f'{prefix}_sxz.png', cmap='coolwarm', colorbar_label='σxz')
    plot_contour(nodes, elements, nodal_yz, title='σyz (top surface)', filename=f'{prefix}_syz.png', cmap='coolwarm', colorbar_label='σyz')

    # 计算并返回最大挠度与应力信息
    def compute_max_deflection(w_vals, nodes, plate_side=None):
        # 返回最大上凸与最大下凹以及对应坐标（包括无量纲值）
        w_max = np.nanmax(w_vals)
        w_min = np.nanmin(w_vals)
        idx_max = int(np.nanargmax(w_vals))
        idx_min = int(np.nanargmin(w_vals))
        coord_max = (float(nodes[idx_max,0]), float(nodes[idx_max,1]))
        coord_min = (float(nodes[idx_min,0]), float(nodes[idx_min,1]))
        
        result = {'w_max': float(w_max), 'w_max_node': idx_max, 'w_max_coord': coord_max,
                  'w_min': float(w_min), 'w_min_node': idx_min, 'w_min_coord': coord_min}
        
        # 添加无量纲值
        if plate_side is not None:
            result['w_bar_max'] = float(w_max * 100.0 / (plate_side ** 4))
            result['w_bar_min'] = float(w_min * 100.0 / (plate_side ** 4))
        
        return result

    def compute_max_stresses(sxx, syy, sxy, sxz, syz, nodes):
        # 返回多个应力分量的最大/最小值及位置
        res = {}
        def add_stat(prefix, arr):
            try:
                imax = int(np.nanargmax(arr))
                imin = int(np.nanargmin(arr))
                res[f'{prefix}_max'] = float(arr[imax])
                res[f'{prefix}_max_node'] = imax
                res[f'{prefix}_max_coord'] = (float(nodes[imax,0]), float(nodes[imax,1]))
                res[f'{prefix}_min'] = float(arr[imin])
                res[f'{prefix}_min_node'] = imin
                res[f'{prefix}_min_coord'] = (float(nodes[imin,0]), float(nodes[imin,1]))
            except ValueError:
                res[f'{prefix}_max'] = np.nan
                res[f'{prefix}_min'] = np.nan

        add_stat('sxx', sxx)
        add_stat('syy', syy)
        add_stat('sxy', sxy)
        add_stat('sxz', sxz)
        add_stat('syz', syz)
        return res

    max_deflection = compute_max_deflection(w_nodes, nodes, plate_side=plate_side)
    max_stresses = compute_max_stresses(nodal_sxx, nodal_syy, nodal_sxy, nodal_xz, nodal_yz, nodes)

    # 打印到控制台（包括无量纲值）
    if plate_side is not None and 'w_bar_max' in max_deflection:
        print(f"{prefix} Max deflection: w_max={max_deflection['w_max']:.6e} (w_bar={max_deflection['w_bar_max']:.6e}) at node {max_deflection['w_max_node']} {max_deflection['w_max_coord']}")
        print(f"{prefix} Min deflection: w_min={max_deflection['w_min']:.6e} (w_bar={max_deflection['w_bar_min']:.6e}) at node {max_deflection['w_min_node']} {max_deflection['w_min_coord']}")
    else:
        print(f"{prefix} Max deflection: w_max={max_deflection['w_max']:.6e} at node {max_deflection['w_max_node']} {max_deflection['w_max_coord']}")
        print(f"{prefix} Min deflection: w_min={max_deflection['w_min']:.6e} at node {max_deflection['w_min_node']} {max_deflection['w_min_coord']}")
    print(f"{prefix} σxx: max={max_stresses['sxx_max']:.6e} at node {max_stresses['sxx_max_node']}, min={max_stresses['sxx_min']:.6e} at node {max_stresses['sxx_min_node']}")
    print(f"{prefix} σyy: max={max_stresses['syy_max']:.6e} at node {max_stresses['syy_max_node']}, min={max_stresses['syy_min']:.6e} at node {max_stresses['syy_min_node']}")
    print(f"{prefix} σxy: max={max_stresses['sxy_max']:.6e} at node {max_stresses['sxy_max_node']}, min={max_stresses['sxy_min']:.6e} at node {max_stresses['sxy_min_node']}")
    print(f"{prefix} σxz: max={max_stresses['sxz_max']:.6e} at node {max_stresses['sxz_max_node']}, min={max_stresses['sxz_min']:.6e} at node {max_stresses['sxz_min_node']}")
    print(f"{prefix} σyz: max={max_stresses['syz_max']:.6e} at node {max_stresses['syz_max_node']}, min={max_stresses['syz_min']:.6e} at node {max_stresses['syz_min_node']}")

    # 返回结果字典，便于调用处保存或进一步处理
    # 同时返回无量纲挠度用于 CSV 记录
    result_dict = {'max_deflection': max_deflection, 'max_stresses': max_stresses}
    if plate_side is not None and 'w_bar_max' in max_deflection:
        result_dict['w_abs_max'] = max(abs(max_deflection['w_max']), abs(max_deflection['w_min']))
        result_dict['w_bar_max_abs'] = max(abs(max_deflection['w_bar_max']), abs(max_deflection['w_bar_min']))
    return result_dict
