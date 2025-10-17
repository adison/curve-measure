import math
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Arc
import numpy as np
import argparse
from stl import mesh
import trimesh
from shapely.geometry import Polygon, Point

def mm2in(mm):
    return mm / 25.4

def calculate_arc_geometry(R: float, width: float, height: float, res: int = 200):
    """
    計算弧線幾何（共用邏輯）

    Args:
        R: 弧半徑 (mm)
        width: 寬度 (mm)
        height: 高度 (mm)
        res: 取樣點數

    Returns:
        cx, cy: 圓心座標
        xs, ys: 弧線座標陣列
    """
    if R <= width / 2.0:
        raise ValueError(f"R must be > width/2. Given R={R}, width/2={width/2.0}")

    half_w = width / 2.0
    d = math.sqrt(R * R - half_w * half_w)
    cx, cy = width / 2.0, height + d
    xs = np.linspace(0.0, width, res)
    ys = cy - np.sqrt(R * R - (xs - cx) ** 2)

    return cx, cy, xs, ys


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
    """產生「上弧下平」的板件並輸出 STL。"""
    # 使用共用函數計算弧線
    cx, cy, xs, ys = calculate_arc_geometry(R, width, height, res)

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
    cx_local = x0 + cell_w_mm / 2.0
    half_w = cell_w_mm / 2.0

    if R <= half_w:
        ax.plot([x0, x0 + cell_w_mm], [y_top, y_top], linewidth=0.6)
    else:
        # 使用共用函數計算弧線
        cx, cy, xs, ys = calculate_arc_geometry(R, cell_w_mm, cell_h_mm, res=100)
        # 調整座標至 x0, y0 位置
        xs_offset = xs + x0
        ys_offset = ys + y0
        ax.plot(xs_offset, ys_offset, linewidth=0.8)

    ax.text(x0 + cell_w_mm/2, y0 + 3.5, f"R = {R} mm", ha='center', va='bottom', fontsize=6)
    make_arc_plate_stl(R, width=cell_w_mm, height=cell_h_mm, thickness=1, res=200, filename=f"arc_R{R}.stl")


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
