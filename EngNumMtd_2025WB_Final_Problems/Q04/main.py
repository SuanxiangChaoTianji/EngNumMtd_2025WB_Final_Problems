import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigh

class RitzBeamSolver:
    def __init__(self, L, E, rho, A, I, k):
        self.L = L
        self.E = E
        self.rho = rho
        self.A = A
        self.I = I
        self.k = k

    def basis_function(self, i, x):
        """定义基函数"""
        return np.sin(i * np.pi * x / self.L)


    def compute_matrices(self, n_terms):
        """计算刚度矩阵和质量矩阵"""
        K = np.zeros((n_terms, n_terms))
        M = np.zeros((n_terms, n_terms))

        # 数值积分
        for i in range(n_terms):
            for j in range(n_terms):
                # 刚度矩阵元素
                def integrand_K(x):
                    phi_i = np.sin((i + 1) * np.pi * x / self.L)
                    phi_j = np.sin((j + 1) * np.pi * x / self.L)
                    phi_i_dd = -((i + 1) * np.pi / self.L) ** 2 * phi_i
                    phi_j_dd = -((j + 1) * np.pi / self.L) ** 2 * phi_j
                    return self.E * self.I * phi_i_dd * phi_j_dd + self.k * phi_i * phi_j

                # 质量矩阵元素
                def integrand_M(x):
                    phi_i = self.basis_function(i + 1, x)
                    phi_j = self.basis_function(j + 1, x)
                    return self.rho * self.A * phi_i * phi_j

                K[i, j] = quad(integrand_K, 0, self.L)[0]
                M[i, j] = quad(integrand_M, 0, self.L)[0]

        return K, M

    def solve(self, n_terms=5):
        """求解特征值问题"""
        K, M = self.compute_matrices(n_terms)

        # 求解广义特征值问题
        eigenvalues, eigenvectors = eigh(K, M)

        # 计算频率 (Hz)
        frequencies = np.sqrt(np.abs(eigenvalues)) / (2 * np.pi)

        # 排序
        idx = np.argsort(frequencies)
        frequencies = frequencies[idx]
        eigenvectors = eigenvectors[:, idx]

        return frequencies, eigenvectors, K, M

    def convergence_study(self, max_terms=8):
        """收敛性研究"""
        frequencies_list = []

        for n in range(1, max_terms + 1):
            freqs, _, _, _ = self.solve(n)
            frequencies_list.append(freqs[0])  # 基频

        return frequencies_list



if __name__ == "__main__":
    # 创建求解器实例
    solver = RitzBeamSolver(
        L=1.0,  # 长度 [m]
        E=2.1e11,  # 杨氏模量 [Pa]
        rho=7800,  # 密度 [kg/m³]
        A=0.01,  # 截面积 [m²]
        I=8.33e-10,  # 惯性矩 [m⁴]
        k=1e6  # 地基刚度 [N/m²]
    )

    print("=" * 60)
    print("梁在弹性地基上的固有频率计算")
    print("=" * 60)


    convergence = solver.convergence_study(max_terms=8)
    for i, freq in enumerate(convergence, 1):
        print(f"n={i}: 基频 = {freq:.4f} Hz")

