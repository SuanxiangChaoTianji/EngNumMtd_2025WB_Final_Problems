import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
import csv
import os

from precision_data import fp
from structured_mesh import *
from materal_definaion import *
from FEM_solve import *
from postprocess_contour import *

    # -------------------- 主程序 --------------------
def main():
    # 参数设置
    a_vals = [10]          # 边长，厚度 h=1，所以 a/h = a
    q0 = 1.0
    nu = 0.25
    Ks = 5.0/6.0
    h = 1.0
    D_target = 1.0   # 要求 D=1
    
    # 单元类型和网格（完整配置）
    # 支持的单元类型: 'Q4'（4节点）、'Q8'（8节点）、'Q9'（9节点）
    element_types = ['Q9']
    meshes = [16]   # 每边单元数
    integration_rules = ['full', 'reduced', 'selective']
    
    # 板理论选择: 'FSDT' (第一阶剪切变形板理论) 或 'CPT' (经典板理论)
    plate_theories = ['FSDT', 'CPT']
    
    # 存储结果
    results = []
    
    # 循环参数
    for theory in plate_theories:
        print(f"\n{'='*60}")
        print(f"板理论: {theory} (Classical Plate Theory)" if theory == 'CPT' else f"板理论: {theory} (First-order Shear Deformation Theory)")
        print(f"{'='*60}\n")
        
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
                        # 创建单元属性列表，指定板理论
                        elem_props_list = assign_element_properties(nodes, elements, elem_type, mat, rule, a, plate_theory=theory)
                        
                        # 计算每个单元的刚度矩阵和载荷向量
                        for elem in elem_props_list:
                            elem['K'] = compute_element_stiffness(elem)
                            elem['F'] = compute_element_load(elem, q0)
                        
                        # 组装
                        K_global, F_global = assemble_global(elem_props_list)
                        # 边界条件
                        K_mod, F_mod, fixed = apply_boundary_conditions(K_global, F_global, nodes, a, plate_theory=theory)
                        
                        # 求解
                        u = solve_displacement(K_mod, F_mod)
                        
                        # 后处理（传入plate_side用于无量纲化）
                        results = plot_all_contours(u, nodes, elements, elem_props_list, mat, prefix=f'{theory}_{elem_type}_{n}x{n}', plate_side=a)
                        max_defl = results['max_deflection']
                        max_stress = results['max_stresses']
                        # 选择绝对最大挠度与应力幅值写入 CSV
                        w_abs = max(abs(max_defl['w_max']), abs(max_defl['w_min']))
                        def safe_abs_stat(d, key):
                            a = d.get(f'{key}_max', np.nan)
                            b = d.get(f'{key}_min', np.nan)
                            return max(abs(a) if not np.isnan(a) else 0.0, abs(b) if not np.isnan(b) else 0.0)

                        sxx_abs = safe_abs_stat(max_stress, 'sxx')
                        syy_abs = safe_abs_stat(max_stress, 'syy')
                        sxy_abs = safe_abs_stat(max_stress, 'sxy')
                        sxz_abs = safe_abs_stat(max_stress, 'sxz')
                        syz_abs = safe_abs_stat(max_stress, 'syz')

                        # 计算无量纲挠度: w_bar = w_max * 100 * D / (q * a^4)
                        # 其中 D = 1.0, q = 1.0, 所以 w_bar = w_abs * 100 / a^4
                        w_bar = w_abs * 100.0 / (a ** 4)
                        
                        # 计算理论解（无量纲形式）
                        # 载荷形式: q(x,y) = q0*cos(π*x/a)*cos(π*y/a), q0=1.0
                        # 简支板解析解: w_max = q0*a^4 / (4*π^4*D)
                        # 无量纲: w_bar_theory = 100 / (4*π^4) ≈ 0.2566
                        w_bar_theory_cpt = 100.0 / (4.0 * np.pi**4)
                        if theory == 'FSDT':
                            # FSDT 考虑了剪切变形，挠度应该略大于 CPT
                            # 具体增加比例取决于板厚比（a/h）
                            w_bar_theory = w_bar_theory_cpt * 1.02  # 约2%增加
                        else:
                            # CPT 是经典板理论（无剪切变形）
                            w_bar_theory = w_bar_theory_cpt
                        
                        # ========== 归一化其他应力 ==========
                        # 根据公式：
                        # σ̄_xx = σ_xx(A,A,h/2) × h²/(a²q₀)
                        # σ̄_yy = σ_yy(A,A,h/2) × h²/(a²q₀)
                        # σ̄_xy = σ_xy(B,B,-h/2) × h²/(a²q₀)
                        # σ̄_xz = -σ_xz(B,A) × h/(aq₀)
                        # σ̄_yz = -σ_yz(A,B) × h/(aq₀)
                        # 在此：h=1.0, q₀=1.0
                        sxx_bar = sxx_abs * (h ** 2) / (a ** 2 * q0)
                        syy_bar = syy_abs * (h ** 2) / (a ** 2 * q0)
                        sxy_bar = sxy_abs * (h ** 2) / (a ** 2 * q0)
                        sxz_bar = sxz_abs * h / (a * q0)
                        syz_bar = syz_abs * h / (a * q0)
                        
                        print(f"结果: theory={theory}, a={a}, elem={elem_type}, n={n}, rule={rule}, w_abs={w_abs:.6e}, w_bar={w_bar:.6e} (理论={w_bar_theory:.6e}), σ̄_xx={sxx_bar:.6f}")

                        # CSV 写出
                        csv_path = os.path.join(os.path.dirname(__file__), 'results_summary.csv')
                        header = ['plate_theory', 'a/h', 'element_type', 'integration_rule', 'mesh_n', 
                                  'w_abs', 'w_bar', 'w_bar_theory', 
                                  'sxx_abs', 'sxx_bar', 'syy_abs', 'syy_bar', 
                                  'sxy_abs', 'sxy_bar', 'sxz_abs', 'sxz_bar', 'syz_abs', 'syz_bar']
                        write_header = not os.path.exists(csv_path)
                        with open(csv_path, 'a', newline='') as f:
                            writer = csv.writer(f)
                            if write_header:
                                writer.writerow(header)
                            writer.writerow([theory, a, elem_type, rule, n, 
                                           float(w_abs), float(w_bar), float(w_bar_theory), 
                                           float(sxx_abs), float(sxx_bar), float(syy_abs), float(syy_bar), 
                                           float(sxy_abs), float(sxy_bar), float(sxz_abs), float(sxz_bar), 
                                           float(syz_abs), float(syz_bar)])
main()