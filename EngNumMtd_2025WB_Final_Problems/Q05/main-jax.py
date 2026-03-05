import os
import jax
jax.config.update("jax_enable_x64", True)   # 方法二：配置更新（二者选一即可）

import jax.numpy as jnp
from jax import jit, vmap, pure_callback
import numpy as np
import matplotlib.pyplot as plt
import scipy.special

# ==================== 参数设置 ====================
k = 1.0
r_list = [0.4, 1.2, 2.0]
N_elem = 64
M_gauss = 8

gauss_pts_np, gauss_w_np = np.polynomial.legendre.leggauss(M_gauss)
gauss_pts = jnp.array(gauss_pts_np, dtype=jnp.float64)
gauss_w   = jnp.array(gauss_w_np,   dtype=jnp.float64)

# ==================== 用 pure_callback 封装 SciPy 汉克尔函数 ====================
def hankel1_0(z):
    """向量化的第一类零阶汉克尔函数，通过 pure_callback 调用 SciPy"""
    return pure_callback(
        lambda z_arr: scipy.special.hankel1(0, z_arr),
        jax.ShapeDtypeStruct(z.shape, jnp.complex128),
        z,
        vmap_method="expand_dims"
    )

def hankel1_1(z):
    """向量化的第一类一阶汉克尔函数，通过 pure_callback 调用 SciPy"""
    return pure_callback(
        lambda z_arr: scipy.special.hankel1(1, z_arr),
        jax.ShapeDtypeStruct(z.shape, jnp.complex128),
        z,
        vmap_method="expand_dims"
    )

def U(r):
    return (1j/4) * hankel1_0(k * r)

def T(r, drdn):
    return (1j * k / 4) * hankel1_1(k * r) * drdn

# ==================== 离散化圆边界 ====================
def discretize_circle(r, N):
    theta = np.linspace(0, 2*np.pi, N+1)
    mid_theta = (theta[:-1] + theta[1:]) / 2
    nodes = np.array([r * np.cos(mid_theta), r * np.sin(mid_theta)]).T
    end1 = np.array([r * np.cos(theta[:-1]), r * np.sin(theta[:-1])]).T
    end2 = np.array([r * np.cos(theta[1:]),  r * np.sin(theta[1:])]).T
    lengths = np.sqrt(np.sum((end2 - end1)**2, axis=1))
    normals = nodes / r
    return (jnp.array(nodes, dtype=jnp.float64),
            jnp.array(end1, dtype=jnp.float64),
            jnp.array(end2, dtype=jnp.float64),
            jnp.array(lengths, dtype=jnp.float64),
            jnp.array(normals, dtype=jnp.float64))

# ==================== 组装矩阵 H 和 G (JIT 编译) ====================
@jit
def assemble_matrices(nodes, end1, end2, lengths, normals):
    N = nodes.shape[0]
    H = jnp.zeros((N, N), dtype=jnp.complex128)
    G = jnp.zeros((N, N), dtype=jnp.complex128)

    for i in range(N):
        xi = nodes[i]
        for j in range(N):
            y1 = end1[j]; y2 = end2[j]
            L = lengths[j]
            n_j = normals[j]

            def element_integral(p, w):
                y = (1 - p)/2 * y1 + (1 + p)/2 * y2
                r_vec = y - xi
                r = jnp.linalg.norm(r_vec)
                drdn = jnp.dot(r_vec, n_j) / r
                J = L / 2
                return w * U(r) * J, w * T(r, drdn) * J

            int_U = 0.0j
            int_T = 0.0j
            for m in range(M_gauss):
                p = gauss_pts[m]
                w = gauss_w[m]
                dU, dT = element_integral(p, w)
                int_U += dU
                int_T += dT

            if i != j:
                G = G.at[i, j].set(int_U)
                H = H.at[i, j].set(int_T)
            else:
                H = H.at[i, i].set(0.5)
                G = G.at[i, i].set(int_U)   # 仍用数值积分，可后续改进为解析式
    return H, G

# ==================== 求解边界未知量 t_sca ====================
@jit
def solve_bem(H, G, nodes):
    u_inc = jnp.exp(1j * k * nodes[:, 0])
    u_sca = -u_inc
    rhs = H @ u_sca
    t_sca = jnp.linalg.solve(G, rhs)
    return t_sca

# ==================== 计算单个内部点的散射场 ====================
def compute_point_field(x, nodes, end1, end2, lengths, normals, t_sca):
    N = nodes.shape[0]
    total = 0.0j
    for j in range(N):
        y1 = end1[j]; y2 = end2[j]
        L = lengths[j]
        n_j = normals[j]
        u_j = -jnp.exp(1j * k * nodes[j, 0])
        t_j = t_sca[j]

        for m in range(M_gauss):
            p = gauss_pts[m]
            w = gauss_w[m]
            y = (1 - p)/2 * y1 + (1 + p)/2 * y2
            r_vec = y - x
            r = jnp.linalg.norm(r_vec)
            drdn = jnp.dot(r_vec, n_j) / r
            J = L / 2
            total += w * (U(r) * t_j - T(r, drdn) * u_j) * J
    return total

# 向量化内部点计算
compute_all_fields = vmap(compute_point_field, in_axes=(0, None, None, None, None, None, None))

# ==================== 主程序 ====================
if __name__ == "__main__":
    for r in r_list:
        print(f"\n========== 半径 r = {r} ==========")
        nodes, end1, end2, lengths, normals = discretize_circle(r, N_elem)

        # 组装矩阵（第一次调用会触发编译，稍慢）
        H, G = assemble_matrices(nodes, end1, end2, lengths, normals)

        # 求解边界未知量
        t_sca = solve_bem(H, G, nodes)
        print("边界法向导数模的均方根:", float(jnp.sqrt(jnp.mean(jnp.abs(t_sca)**2))))

        # 生成内部点网格
        n_grid = 128
        x_lin = np.linspace(-2.5*r, 2.5*r, n_grid)
        y_lin = np.linspace(-2.5*r, 2.5*r, n_grid)
        X, Y = np.meshgrid(x_lin, y_lin)
        points = jnp.array(np.stack([X.ravel(), Y.ravel()], axis=1), dtype=jnp.float64)

        # 计算所有内部点的散射场（自动并行，第一次调用可能较慢）
        u_sca_flat = compute_all_fields(points, nodes, end1, end2, lengths, normals, t_sca)
        u_sca_grid = u_sca_flat.reshape(X.shape)

        # 转换为 numpy 数组用于绘图
        u_sca_plot = np.array(u_sca_grid)

        plt.figure(figsize=(6,5))
        plt.contourf(X, Y, np.real(u_sca_plot), levels=50, cmap='RdBu')
        plt.colorbar(label='Re(u_sca)')
        plt.title(f'Scattered field (real part), r = {r}')
        plt.xlabel('x1')
        plt.ylabel('x2')
        plt.axis('equal')
        theta = np.linspace(0, 2*np.pi, 200)
        plt.plot(r*np.cos(theta), r*np.sin(theta), 'k--', linewidth=2)
        plt.tight_layout()
        plt.show()