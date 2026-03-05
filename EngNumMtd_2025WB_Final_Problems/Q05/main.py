import numpy as np
import matplotlib.pyplot as plt
from scipy.special import hankel1
from scipy.linalg import solve

plt.rcParams.update({'font.size': 20})
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman'] 
# ==================== 参数设置 ====================
k = 1.0                     # 波数 (omega = c = 1)
r_list = [0.4, 1.2, 2.0]    # 三种半径
N_elem = 64               # 边界单元数目
M_gauss = 8                # 高斯积分点数

# 高斯积分点与权重 (使用 Legendre 多项式零点)
def gauss_legendre(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return x, w

gauss_pts, gauss_w = gauss_legendre(M_gauss)

# ==================== 基本解函数 ====================
def U(r):
    """Helmholtz 基本解 (二维，出射波) : (i/4) * H0^{(1)}(k*r)"""
    return (1j/4) * hankel1(0, k * r)

def T(r, drdn):
    """法向导数: dU/dn = (i*k/4) * H1^{(1)}(k*r) * drdn
       其中 drdn = (y - x) · n(y) / r
    """
    return (1j*k/4) * hankel1(1, k * r) * drdn

# ==================== 几何离散 ====================
def discretize_circle(r, N):
    """将半径为 r 的圆划分为 N 个直线常数单元
       返回: 节点坐标 (N,2), 单元中点坐标 (N,2), 单元长度 (N,), 单元外法向 (N,2)
    """
    theta = np.linspace(0, 2*np.pi, N+1)          # 端点角度
    mid_theta = (theta[:-1] + theta[1:]) / 2       # 单元中点角度
    nodes = np.array([r * np.cos(mid_theta), r * np.sin(mid_theta)]).T   # 节点坐标 (N,2)
    
    # 单元端点坐标
    end1 = np.array([r * np.cos(theta[:-1]), r * np.sin(theta[:-1])]).T
    end2 = np.array([r * np.cos(theta[1:]), r * np.sin(theta[1:])]).T
    
    # 单元长度
    lengths = np.sqrt(np.sum((end2 - end1)**2, axis=1))
    
    # 外法向 (从圆心指向外) = 单位化节点坐标 (因为圆心在原点)
    normals = nodes / r
    
    return nodes, end1, end2, lengths, normals

# ==================== 组装矩阵 H 和 G ====================
def assemble_matrices(nodes, end1, end2, lengths, normals):
    N = len(nodes)
    H = np.zeros((N, N), dtype=complex)
    G = np.zeros((N, N), dtype=complex)
    
    for i in range(N):          # 观察点 x_i (节点 i)
        xi = nodes[i]
        for j in range(N):      # 源单元 j
            # 单元 j 的参数
            y1, y2 = end1[j], end2[j]
            L = lengths[j]
            nj = normals[j]
            
            # 高斯积分计算 (仅当 i != j 时可直接用，i=j 时也可用，但需注意奇点)
            integral_U = 0.0 + 0.0j
            integral_T = 0.0 + 0.0j
            for p, w in zip(gauss_pts, gauss_w):
                # 局部坐标映射到全局坐标
                xi_local = p
                y = (1 - xi_local)/2 * y1 + (1 + xi_local)/2 * y2
                r_vec = y - xi
                r = np.linalg.norm(r_vec)
                # 防止除零 (对于 i==j 且 p 恰好使 y==xi 的情况不会发生，因为高斯点不包括端点)
                if r < 1e-12:
                    # 此时应在对角元处理，但这里作为安全，跳过或设为零
                    continue
                drdn = np.dot(r_vec, nj) / r   # (y-x)·n / r
                J = L / 2                       # 雅可比
                integral_U += w * U(r) * J
                integral_T += w * T(r, drdn) * J
            
            if i != j:
                G[i, j] = integral_U
                H[i, j] = integral_T
            else:
                # 对角元: Hii = 1/2 (常数单元，节点在中点，且法向与矢径垂直 => 积分奇异部分为零)
                H[i, i] = 0.5
                # Gii 可用更高阶的高斯积分，或者解析近似；这里仍用上述积分（注意 r 可能很小，但高斯点避开奇点）
                # 为提高精度，可将单元分成两半分别积分，但简化起见，我们直接采用较多高斯点 (如 M_gauss=16)
                # 或者用局部解析公式，这里先用同样的积分，但提醒必要时增加点数
                G[i, i] = integral_U   # 由于单元内 r 可接近零，可能需特殊处理，见下文说明
    return H, G

# ==================== 求解边界未知量 ====================
def solve_bem(H, G, nodes, r):
    """给定矩阵 H, G 和节点坐标，求解 t (法向导数) """
    N = len(nodes)
    # 入射波: u_inc = exp(i * k * x1)
    u_inc = np.exp(1j * k * nodes[:, 0])   # x1 坐标
    # 边界条件: u_sca = -u_inc
    u_sca = -u_inc
    
    # 组装线性系统: G * t = H * u_sca
    rhs = H @ u_sca
    # 求解 t (注意 G 可能接近奇异，使用一般求解器)
    t_sca = solve(G, rhs)
    return t_sca

# ==================== 计算内部点散射场 ====================
def compute_interior_field(points, nodes, end1, end2, lengths, normals, t_sca):
    """计算给定内部点列表上的散射场 u_sca """
    u_sca_pts = np.zeros(len(points), dtype=complex)
    for idx, x in enumerate(points):
        integral = 0.0 + 0.0j
        for j in range(len(nodes)):
            y1, y2 = end1[j], end2[j]
            L = lengths[j]
            nj = normals[j]
            # 高斯积分
            for p, w in zip(gauss_pts, gauss_w):
                xi_local = p
                y = (1 - xi_local)/2 * y1 + (1 + xi_local)/2 * y2
                r_vec = y - x
                r = np.linalg.norm(r_vec)
                drdn = np.dot(r_vec, nj) / r
                J = L / 2
                # 边界上的 u 和 t
                u_j = -np.exp(1j * k * nodes[j, 0])   # u_sca at node j
                t_j = t_sca[j]
                integral += w * (U(r) * t_j - T(r, drdn) * u_j) * J
        u_sca_pts[idx] = integral
    return u_sca_pts

# ==================== 主程序 ====================
if __name__ == "__main__":
    # 对每个半径进行计算
    for r in r_list:
        print(f"\n========== 半径 r = {r} ==========")
        # 离散边界
        nodes, end1, end2, lengths, normals = discretize_circle(r, N_elem)
        
        # 组装矩阵
        H, G = assemble_matrices(nodes, end1, end2, lengths, normals)
        
        # 求解边界未知量 t_sca
        t_sca = solve_bem(H, G, nodes, r)
        
        #输出边界上的 t_sca 的模
        print("边界法向导数 (t_sca) 模的均方根:", np.sqrt(np.mean(np.abs(t_sca)**2)))
        
        # 计算内部点上的散射场
        # 生成一个网格 (例如在 [-10r,10r]x[-10r,10r] 内)
        n_grid = 128
        x_lin = np.linspace(-10*r, 10*r, n_grid)
        y_lin = np.linspace(-10*r, 10*r, n_grid)
        X, Y = np.meshgrid(x_lin, y_lin)
        points = np.array([X.ravel(), Y.ravel()]).T
        
        u_sca_grid = compute_interior_field(points, nodes, end1, end2, lengths, normals, t_sca)
        u_sca_grid = u_sca_grid.reshape(X.shape)
        
        # 绘制实部或模
        plt.figure(figsize=(6,5))
        plt.contourf(X, Y, np.real(u_sca_grid), levels=50, cmap='RdBu')
        plt.colorbar(label='Re(u_sca)')
        plt.title(f'Scattered field (real part), r = {r}', fontsize=20)
        plt.xlabel('x1', fontsize=20)
        plt.ylabel('x2', fontsize=20)
        plt.axis('equal')
        # 画出圆形边界
        theta = np.linspace(0, 2*np.pi, 200)
        plt.plot(r*np.cos(theta), r*np.sin(theta), 'k--', linewidth=2)
        plt.tight_layout()
        plt.show()