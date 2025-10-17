import math
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Arc
import numpy as np
import argparse
from shapely.geometry import Polygon, Point, MultiPolygon
from stl import mesh
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
from shapely.ops import unary_union
import trimesh

DEFAULT_BLOCK_RES = 200
DEFAULT_BLOCK_HEIGHT_MM = 40.0
DEFAULT_BLOCK_WIDTH_MM = 100.0
DEFAULT_BLOCK_THICKNESS_MM = 2.0

DEFAULT_TEXT_FONT_NAME = "DejaVu Sans"
DEFAULT_TEXT_FONT_SIZE_MM = 8.0
DEFAULT_TEXT_DEPTH_MM = 0.5

DEFAULT_HOLE_RADIUS_MM = 3.0
DEFAULT_HOLE_MARGIN_MM = 5.0

def text_to_extruded_mesh(
    text: str,
    size_mm: float = 8.0,
    depth_mm: float = 0.5,
    origin_xy: tuple[float, float] = (5.0, 5.0),
    z0: float = 0.0,
    font_name: str = "DejaVu Sans",
) -> trimesh.Trimesh:
    '''將文字轉換為擠出 3D 網格。'''
    fp = FontProperties(family=font_name)
    tp = TextPath((0, 0), text, size=size_mm, prop=fp)
    polys = tp.to_polygons()

    if not polys:
        raise RuntimeError("TextPath.to_polygons() returned empty; check font / text.")

    shapely_polys = []
    for arr in polys:
        if len(arr) >= 3:
            poly = Polygon(arr)
            if not poly.is_valid:
                poly = poly.buffer(0)  # fix self-intersections
            if not poly.is_empty:
                shapely_polys.append(poly)

    merged = unary_union(shapely_polys)  # may be Polygon or MultiPolygon

    meshes = []
    def _extrude_one(p: Polygon):
        # p may include holes via interior rings (supported by extrude_polygon)
        m = trimesh.creation.extrude_polygon(p, height=depth_mm)
        return m

    if isinstance(merged, Polygon):
        meshes.append(_extrude_one(merged))
    elif isinstance(merged, MultiPolygon):
        for p in merged.geoms:
            if not p.is_empty:
                meshes.append(_extrude_one(p))
    else:
        # rare: GeometryCollection → filter polygons only
        try:
            for g in merged.geoms:
                if isinstance(g, Polygon) and not g.is_empty:
                    meshes.append(_extrude_one(g))
        except AttributeError:
            raise RuntimeError(f"Unsupported geometry type: {type(merged)}")

    if not meshes:
        raise RuntimeError("No polygonal geometry to extrude.")

    text_mesh = trimesh.util.concatenate(meshes)
    ox, oy = origin_xy
    text_mesh.apply_translation([ox, oy, z0])
    return text_mesh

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
    width: float = DEFAULT_BLOCK_HEIGHT_MM,
    height: float = DEFAULT_BLOCK_WIDTH_MM,
    thickness: float = DEFAULT_BLOCK_THICKNESS_MM,
    res: int = DEFAULT_BLOCK_RES,
    hole_r: float = DEFAULT_HOLE_RADIUS_MM,
    hole_margin: float = DEFAULT_HOLE_MARGIN_MM,
    chamfer_r: float = 0.0,            # 圓角半徑（只作用在上緣弧的兩端）
    chamfer_window_factor: float = 6.0, # 視窗尺寸 = factor * chamfer_r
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
    main_poly = main_poly.buffer(1).buffer(-1)

    # ----- 擠出成 3D -----
    mesh = trimesh.creation.extrude_polygon(main_poly, thickness)
    mesh.rezero()
    mesh.fix_normals()

    text = "R = {:.1f} mm".format(R)
    if len(text) > 0:
        text_depth = 0.5
        text_font = "Arial"
        text_size = 8.0  # mm
        text_engrave = True  # 刻入文字
        text_xy = (width / 2.0 - 15.0, height / 2.0 - 4.0)  # 文字位置

        if text_engrave:
            z0 = thickness - text_depth  # 刻入：文字上表面 flush 板面
        else:
            z0 = thickness               # 浮雕：貼在上表面再往上擠出
        text_mesh = text_to_extruded_mesh(
            text=text,
            size_mm=text_size,
            depth_mm=text_depth,
            origin_xy=text_xy,
            z0=z0,
            font_name=text_font,
        )

        if text_engrave:
            '''刻入文字：從主體網格扣除文字網格。'''
            mesh = mesh.difference(text_mesh)
        else:
            '''浮雕文字：將文字網格合併到主體網格。'''
            mesh = trimesh.util.concatenate([mesh, text_mesh])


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
    make_arc_plate_stl(R, width=cell_w_mm, height=cell_h_mm, thickness=4, res=200, filename=f"arc_R{R}.stl")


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