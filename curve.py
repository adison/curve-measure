import math
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Arc
import numpy as np
import argparse
from stl import mesh
import trimesh
from shapely.geometry import Polygon, Point

"""
This script will gen STL and PDF for arc radius measuring.

"""

def mm2in(mm):
    return mm / 25.4

def make_arc_plate_stl_black(R=100, width=100, height=40, thickness=1, resolution=100, filename=None):
    """
    產生一個「帶弧面板」的 STL 模型
    R: 弧半徑 (mm)
    width: 板寬 (mm)
    height: 板高 (mm)
    thickness: 板厚 (mm)
    resolution: 弧面橫向分割數
    """
    # 弧線幾何
    half_w = width / 2
    d = math.sqrt(R**2 - half_w**2)
    cy = height + d  # 圓心位置
    cx = width / 2

    # 弧面 y 座標
    x = np.linspace(0, width, resolution)
    y_arc = cy - np.sqrt(R**2 - (x - cx)**2)

    # 把弧面與底板組合成 3D 曲面
    vertices = []
    for i in range(resolution - 1):
        # 上表面（弧形）
        p1 = [x[i], y_arc[i], thickness]
        p2 = [x[i+1], y_arc[i+1], thickness]
        # 下表面（平面）
        p3 = [x[i], 0, 0]
        p4 = [x[i+1], 0, 0]
        # 組兩個三角形形成矩形區域
        vertices.append([p1, p2, p3])
        vertices.append([p2, p4, p3])
    # 封邊
    left_top = [x[0], y_arc[0], thickness]
    left_bottom = [x[0], 0, 0]
    right_top = [x[-1], y_arc[-1], thickness]
    right_bottom = [x[-1], 0, 0]
    vertices.append([left_top, left_bottom, right_top])
    vertices.append([left_bottom, right_bottom, right_top])

    vertices = np.array(vertices)
    model = mesh.Mesh(np.zeros(vertices.shape[0], dtype=mesh.Mesh.dtype))
    for i, f in enumerate(vertices):
        model.vectors[i] = f
    model.vectors = np.array([f[[0, 2, 1]] for f in model.vectors])
    model.update_normals()
    if filename is None:
        filename = f"arc_plate_R{R}.stl"
    model.save(filename)
    print(f"✅ Saved: {filename}")

def make_arc_stl(R=100, width=100, thickness=1, chord_height=40, filename=None):
    """
    產生一個弧形量尺 STL (厚度=thickness mm)
    R: 弧半徑
    width: 弧寬 (mm)
    chord_height: 弧對應的高度（格高）
    """
    # 弧的兩端點
    half_w = width / 2
    d = math.sqrt(R**2 - half_w**2)
    cy = chord_height + d
    cx = width / 2

    # 生成弧線座標 (上表面)
    num_points = 100
    x = np.linspace(0, width, num_points)
    y = cy - np.sqrt(R**2 - (x - cx)**2)
    z_top = np.full_like(x, thickness)
    z_bot = np.zeros_like(x)

    # 組合上表面和下表面 (extrude)
    vertices = []
    for i in range(num_points - 1):
        # 上面兩點
        p1 = [x[i], y[i], z_top[i]]
        p2 = [x[i+1], y[i+1], z_top[i+1]]
        # 下面兩點
        p3 = [x[i], y[i], z_bot[i]]
        p4 = [x[i+1], y[i+1], z_bot[i+1]]
        # 兩個三角形組成矩形片段
        vertices.append([p1, p2, p3])
        vertices.append([p2, p4, p3])

    # 側邊封口
    p_left_top = [x[0], y[0], thickness]
    p_left_bot = [x[0], y[0], 0]
    p_right_top = [x[-1], y[-1], thickness]
    p_right_bot = [x[-1], y[-1], 0]
    vertices.append([p_left_top, p_left_bot, p_right_top])
    vertices.append([p_left_bot, p_right_bot, p_right_top])

    vertices = np.array(vertices)
    model = mesh.Mesh(np.zeros(vertices.shape[0], dtype=mesh.Mesh.dtype))
    for i, f in enumerate(vertices):
        model.vectors[i] = f

    if filename is None:
        filename = f"arc_R{R}.stl"
    model.save(filename)
    print(f"✅ STL saved: {filename}")

def make_arc_plate_stl(
    R: float,
    width: float = 100.0,
    height: float = 40.0,
    thickness: float = 1.0,
    res: int = 200,
    hole_r: float = 3.0,
    hole_margin: float = 5.0,
    filename: str | None = None,
) -> trimesh.Trimesh:
    """
    產生「上弧下平」的板件並輸出 STL。
    幾何條件：圓心在 y=height 之上，弧線通過左右上角；板為封閉實體（manifold）。

    Args:
        R: 弧半徑 (mm)，必須 > width/2
        width: 板寬 (mm)
        height: 板高 (mm)
        thickness: 板厚 (mm)
        res: 弧線取樣點數
        filename: 若給定則輸出 STL 檔；None 則不寫檔

    Returns:
        trimesh.Trimesh 實體網格
    """
    if R <= width / 2.0:
        raise ValueError(f"R must be > width/2. Given R={R}, width/2={width/2.0}")

    # ----- 建立上緣弧形 -----
    half_w = width / 2.0
    d = math.sqrt(R * R - half_w * half_w)
    # get center here
    cx, cy = width / 2.0, height + d
    xs = np.linspace(0.0, width, res)
    ys = cy - np.sqrt(R * R - (xs - cx) ** 2)

    # ----- 主體多邊形 -----
    arc_pts = np.column_stack([xs, ys])
    poly_pts = np.vstack([arc_pts, [width, 0.0], [0.0, 0.0], arc_pts[0]])
    outer = Polygon(poly_pts)

    # ----- 左上角圓孔 -----
    hole_center = (hole_margin + hole_r, hole_margin + hole_r)
    hole = Point(hole_center).buffer(hole_r, resolution=64)

    # 結合 hole 成為有洞的 Polygon
    main_poly = Polygon(outer.exterior.coords, [hole.exterior.coords])
    if not main_poly.is_valid:
        main_poly = main_poly.buffer(0)

    # ----- 擠出成 3D -----
    mesh = trimesh.creation.extrude_polygon(main_poly, thickness)
    mesh.rezero()
    mesh.fix_normals()

    if filename is None:
        filename = f"arc_plate_R{R}.stl"
    mesh.export(filename)
    print(f"✅ Saved: {filename}")

    return mesh

def add_cell(ax, x0, y0, R, cell_w_mm, cell_h_mm):
    """繪製單格弧度尺"""
    ax.add_patch(Rectangle((x0, y0), cell_w_mm, cell_h_mm, fill=False, linewidth=0.6))
    y_top = y0 + cell_h_mm
    cx = x0 + cell_w_mm / 2.0
    half_w = cell_w_mm / 2.0

    if R <= half_w:
        ax.plot([x0, x0 + cell_w_mm], [y_top, y_top], linewidth=0.6)
    else:
        d = math.sqrt(R*R - half_w*half_w)
        cy = y_top + d
        th1 = math.degrees(math.atan2(y_top - cy, x0 - cx))
        th2 = math.degrees(math.atan2(y_top - cy, (x0 + cell_w_mm) - cx))
        if th2 < th1:
            th2 += 360.0
        ax.add_patch(Arc((cx, cy), 2*R, 2*R, angle=0, theta1=th1, theta2=th2, linewidth=0.8))
    ax.text(x0 + cell_w_mm/2, y0 + 3.5, f"R = {R} mm", ha='center', va='bottom', fontsize=6)

    make_arc_plate_stl(R, width=100, height=40, thickness=1, res=200, filename=None)


def generate_pdf(R_list, page_w_mm=210, page_h_mm=297):
    """根據 R_list 產生多頁 A4 PDF"""
    cell_w_mm, cell_h_mm = 100.0, 40.0
    cols, rows_per_page = 2, 7
    cells_per_page = cols * rows_per_page

    margin_left_mm, margin_right_mm = 5.0, 5.0
    margin_top_mm, margin_bottom_mm = 10.0, 10.0
    usable_w_mm = page_w_mm - margin_left_mm - margin_right_mm
    gutter_h_mm = (usable_w_mm - cols * cell_w_mm) / (cols - 1)

    # 分頁
    for page_idx in range((len(R_list) + cells_per_page - 1) // cells_per_page):
        fig = plt.figure(figsize=(mm2in(page_w_mm), mm2in(page_h_mm)))
        ax = plt.axes()
        ax.set_xlim(0, page_w_mm)
        ax.set_ylim(0, page_h_mm)
        ax.set_aspect('equal')
        ax.axis('off')

        R_page = R_list[page_idx * cells_per_page : (page_idx + 1) * cells_per_page]

        for i, R in enumerate(R_page):
            col = i % cols
            row = rows_per_page - 1 - (i // cols)
            x0 = margin_left_mm + col * (cell_w_mm + gutter_h_mm)
            y0 = margin_bottom_mm + row * cell_h_mm
            add_cell(ax, x0, y0, R, cell_w_mm, cell_h_mm)

        output_file = f"curvature_gauge_A4_R{R_page[0]}-{R_page[-1]}.pdf"
        plt.savefig(output_file, format="pdf", bbox_inches='tight', pad_inches=0)
        plt.close(fig)
        print(f"✅ Generated: {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate A4 curvature gauge PDFs.")
    parser.add_argument("-s", "--start", type=float, required=True, help="起始半徑 (mm)")
    parser.add_argument("-t", "--step", type=float, required=True, help="步進 (mm)")
    parser.add_argument("-e", "--end", type=float, required=True, help="終止半徑 (mm)")
    args = parser.parse_args()

    R_list = [round(args.start + i * args.step, 2)
              for i in range(int((args.end - args.start) / args.step) + 1)]

    generate_pdf(R_list)
