import numpy as np
import matplotlib.pyplot as plt
from scipy.special import hankel1, jv
from scipy.linalg import solve
import time

class Parameters:
    # ==================== 物性参数 ====================
    def __init__(self):
        self.omega = 1.0  # 角频率
        self.c = 1.0  # 波速
        self.k = self.omega / self.c  # 波数

        # 不同半径的空腔
        self.radii = [0.4, 1.2, 2.0]

        # 边界元数量（每个波长约10个单元）
        self.N = 200

        # 高斯积分点数
        self.gauss_points = 4

        # 介质内观测点
        self.observation_points_x = np.linspace(2.5, 5, 51)  # x方向观测点
        self.observation_points_y = 0.0  # y方向（设为0，沿x轴）

        # 可视化参数
        self.x_range = [-3, 3]
        self.y_range = [-3, 3]
        self.grid_points = 100

    # ==================== 入射波函数 ====================
    def incident_wave(points, k):
        """
        计算入射波场
        points: (N, 2) 数组，点的坐标 [x, y]
        k: 波数
        返回: 复数数组，表示入射波场
        """
        # 平面波沿x1方向传播: u^inc = exp(i*k*x1)
        return np.exp(1j * k * points[:, 0])

    # ==================== 格林函数及其导数 ====================
    def green_function_2d(p, q, k):
        """
        二维亥姆霍兹方程的格林函数
        G(p,q) = (i/4) * H0^(1)(k * |p-q|)
        p: 场点坐标 [x, y]
        q: 源点坐标 [x, y]
        k: 波数
        返回: 复数
        """
        r = np.sqrt((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2)
        if r < 1e-10:  # 避免奇点
            return 0
        return (1j / 4) * hankel1(0, k * r)

    def green_function_derivative(p, q, n_q, k):
        """
        格林函数在源点处的法向导数
        ∂G(p,q)/∂n_q = (i/4) * k * H1^(1)(k|p-q|) * ∂|p-q|/∂n_q
        n_q: 源点处的单位法向量 [nx, ny]
        返回: 复数
        """
        r_vec = np.array([q[0] - p[0], q[1] - p[1]])
        r = np.sqrt(r_vec[0] ** 2 + r_vec[1] ** 2)

        if r < 1e-10:  # 避免奇点
            return 0

        # 计算 ∂|p-q|/∂n_q = (q-p)·n_q / |p-q|
        dr_dn = (r_vec[0] * n_q[0] + r_vec[1] * n_q[1]) / r

        # 一阶Hankel函数
        return (1j / 4) * k * hankel1(1, k * r) * dr_dn