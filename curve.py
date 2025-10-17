"""
弧度測量尺產生器
支援 PDF 預覽和 3D STL 模型輸出
"""
from __future__ import annotations

import math
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
import numpy as np
from shapely.geometry import Polygon, Point, MultiPolygon
from shapely.ops import unary_union
import trimesh

# ==================== 常數定義 ====================
@dataclass(frozen=True)
class BlockConfig:
    """板材預設配置"""
    RES: int = 200
    HEIGHT_MM: float = 40.0
    WIDTH_MM: float = 100.0
    THICKNESS_MM: float = 2.0

@dataclass(frozen=True)
class TextConfig:
    """文字預設配置"""
    FONT_NAME: str = "DejaVu Sans"
    FONT_SIZE_MM: float = 8.0
    DEPTH_MM: float = 0.5

@dataclass(frozen=True)
class HoleConfig:
    """孔位預設配置"""
    RADIUS_MM: float = 3.0
    MARGIN_MM: float = 5.0


# ==================== 工具函數 ====================
def mm2in(mm: float) -> float:
    """毫米轉英吋"""
    return mm / 25.4


def calculate_arc_geometry(
    R: float,
    width: float,
    height: float,
    res: int = 200
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """
    計算弧線幾何(共用邏輯)

    Args:
        R: 弧半徑 (mm)
        width: 寬度 (mm)
        height: 高度 (mm)
        res: 取樣點數

    Returns:
        (cx, cy, xs, ys): 圓心座標和弧線座標陣列

    Raises:
        ValueError: 當 R <= width/2 時
    """
    if R <= width / 2.0:
        raise ValueError(
            f"弧半徑必須大於寬度的一半。"
            f"目前 R={R:.2f} mm, width/2={width/2.0:.2f} mm"
        )

    half_w = width / 2.0
    d = math.sqrt(R * R - half_w * half_w)
    cx, cy = width / 2.0, height + d

    xs = np.linspace(0.0, width, res)
    ys = cy - np.sqrt(R * R - (xs - cx) ** 2)

    return cx, cy, xs, ys


# ==================== 3D 網格生成 ====================
def text_to_extruded_mesh(
    text: str,
    size_mm: float = 8.0,
    depth_mm: float = 0.5,
    origin_xy: tuple[float, float] = (5.0, 5.0),
    z0: float = 0.0,
    font_name: str = "DejaVu Sans",
) -> trimesh.Trimesh:
    """
    將文字轉換為擠出 3D 網格

    Args:
        text: 要轉換的文字
        size_mm: 字體大小
        depth_mm: 擠出深度
        origin_xy: 文字起點座標
        z0: Z 軸起始高度
        font_name: 字體名稱

    Returns:
        擠出的 3D 網格

    Raises:
        RuntimeError: 當文字無法轉換為多邊形時
    """
    fp = FontProperties(family=font_name)
    tp = TextPath((0, 0), text, size=size_mm, prop=fp)
    polys = tp.to_polygons()

    if not polys:
        raise RuntimeError(
            f"無法將文字 '{text}' 轉換為多邊形。請檢查字體或文字內容。"
        )

    # 建立 shapely polygon 清單（每個 contour 一個 polygon）
    raw_polys = []
    for arr in polys:
        if len(arr) >= 3:
            p = Polygon(arr)
            if not p.is_valid:
                p = p.buffer(0)
            if not p.is_empty:
                raw_polys.append(p)

    if not raw_polys:
        raise RuntimeError("No polygonal geometry from TextPath.")

    # 建立父子包含關係：找出每個 contour 的最小包含者（若有）
    parents = [None] * len(raw_polys)
    areas = [abs(p.area) for p in raw_polys]
    for j, pj in enumerate(raw_polys):
        min_parent = None
        min_area = None
        for i, pi in enumerate(raw_polys):
            if i == j:
                continue
            # 使用代表點判斷包含（較穩健）
            if pi.contains(pj):
                if min_parent is None or areas[i] < min_area:
                    min_parent = i
                    min_area = areas[i]
        parents[j] = min_parent

    # 根節點（沒有 parent 的為外圈），將其直接子當作 holes
    shapely_polys = []
    roots = [i for i, p in enumerate(parents) if p is None]
    if not roots:
        # 容錯：若所有輪廓都被包含（不太可能），回退到 union
        merged = unary_union(raw_polys)
    else:
        for root in roots:
            exterior_coords = list(raw_polys[root].exterior.coords)
            holes = []
            for idx, parent_idx in enumerate(parents):
                if parent_idx == root:
                    holes.append(list(raw_polys[idx].exterior.coords))
            poly = Polygon(exterior_coords, holes)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if not poly.is_empty:
                shapely_polys.append(poly)
        merged = unary_union(shapely_polys)

    meshes = []
    def _extrude_one(p: Polygon):
        m = trimesh.creation.extrude_polygon(p, height=depth_mm)
        return m

    if isinstance(merged, Polygon):
        meshes.append(_extrude_one(merged))
    elif isinstance(merged, MultiPolygon):
        for p in merged.geoms:
            if not p.is_empty:
                meshes.append(_extrude_one(p))
    else:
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

def make_arc_plate_stl(
    R: float,
    width: float = BlockConfig.WIDTH_MM,
    height: float = BlockConfig.HEIGHT_MM,
    thickness: float = BlockConfig.THICKNESS_MM,
    res: int = BlockConfig.RES,
    hole_r: float = HoleConfig.RADIUS_MM,
    hole_margin: float = HoleConfig.MARGIN_MM,
    text: Optional[str] = None,
    text_engrave: bool = True,
    filename: Optional[str] = None,
) -> trimesh.Trimesh:
    """
    產生「上弧下平」的板件並輸出 STL

    Args:
        R: 弧半徑
        width: 板寬
        height: 板高
        thickness: 板厚
        res: 弧線解析度
        hole_r: 孔半徑
        hole_margin: 孔邊距
        text: 自訂文字 (None 則使用預設 "R = {R} mm")
        text_engrave: True=刻入, False=浮雕
        filename: 輸出檔名

    Returns:
        生成的 3D 網格
    """
    # 計算弧線幾何
    try:
        cx, cy, xs, ys = calculate_arc_geometry(R, width, height, res)
    except ValueError as e:
        raise ValueError(f"無法生成 R={R} 的板件: {e}")

    # 建立主體多邊形
    arc_pts = np.column_stack([xs, ys])
    poly_pts = np.vstack([arc_pts, [width, 0.0], [0.0, 0.0], arc_pts[0]])
    outer = Polygon(poly_pts)

    # 建立圓孔
    hole_center = (hole_margin + hole_r, hole_margin + hole_r)
    hole = Point(hole_center).buffer(hole_r, resolution=64)

    # 合併並修復幾何
    main_poly = Polygon(outer.exterior.coords, [hole.exterior.coords])
    if not main_poly.is_valid:
        main_poly = main_poly.buffer(0)
    main_poly = main_poly.buffer(1).buffer(-1)

    # 擠出成 3D
    mesh = trimesh.creation.extrude_polygon(main_poly, thickness)
    mesh.rezero()
    mesh.fix_normals()

    # 加入文字
    if text is None:
        text = f"R = {R:.1f} mm"

    if text:
        text_size = TextConfig.FONT_SIZE_MM
        text_depth = TextConfig.DEPTH_MM
        text_xy = (width / 2.0 - 15.0, height / 2.0 - 14.0)

        z0 = thickness - text_depth if text_engrave else thickness

        try:
            text_mesh = text_to_extruded_mesh(
                text=text,
                size_mm=text_size,
                depth_mm=text_depth,
                origin_xy=text_xy,
                z0=z0,
                font_name=TextConfig.FONT_NAME,
            )

            mesh = mesh.difference(text_mesh) if text_engrave else trimesh.util.concatenate([mesh, text_mesh])
        except RuntimeError as e:
            print(f"⚠️  文字生成失敗: {e}")

    # 輸出 STL
    if filename is None:
        filename = f"arc_plate_R{R}.stl"

    output_path = Path(filename)
    mesh.export(str(output_path))
    print(f"✅ 已儲存: {output_path}")

    return mesh


# ==================== PDF 生成 ====================
def add_cell(
    ax: plt.Axes,
    x0: float,
    y0: float,
    R: float,
    cell_w_mm: float,
    cell_h_mm: float
) -> None:
    """繪製單格弧度尺到 matplotlib axes"""
    ax.add_patch(Rectangle((x0, y0), cell_w_mm, cell_h_mm, fill=False, linewidth=0.6))
    y_top = y0 + cell_h_mm
    half_w = cell_w_mm / 2.0

    if R <= half_w:
        ax.plot([x0, x0 + cell_w_mm], [y_top, y_top], linewidth=0.6)
    else:
        try:
            cx, cy, xs, ys = calculate_arc_geometry(R, cell_w_mm, cell_h_mm, res=100)
            xs_offset = xs + x0
            ys_offset = ys + y0
            ax.plot(xs_offset, ys_offset, linewidth=0.8)
        except ValueError:
            # R 太小,畫直線
            ax.plot([x0, x0 + cell_w_mm], [y_top, y_top], linewidth=0.6)

    ax.text(
        x0 + cell_w_mm/2,
        y0 + 3.5,
        f"R = {R} mm",
        ha='center',
        va='bottom',
        fontsize=6
    )

    # 同時生成 STL
    make_arc_plate_stl(
        R,
        width=cell_w_mm,
        height=cell_h_mm,
        thickness=4,
        res=200,
        filename=f"arc_R{R}.stl"
    )


def generate_pdf(
    R_list: list[float],
    page_w_mm: float = 210,
    page_h_mm: float = 297
) -> None:
    """根據 R_list 產生多頁 A4 PDF"""
    cell_w_mm, cell_h_mm = 100.0, 40.0
    cols, rows_per_page = 2, 7
    cells_per_page = cols * rows_per_page

    margin_left_mm, margin_right_mm = 5.0, 5.0
    margin_top_mm, margin_bottom_mm = 10.0, 10.0
    usable_w_mm = page_w_mm - margin_left_mm - margin_right_mm
    gutter_h_mm = (usable_w_mm - cols * cell_w_mm) / (cols - 1)

    num_pages = (len(R_list) + cells_per_page - 1) // cells_per_page

    for page_idx in range(num_pages):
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
        print(f"✅ 已產生: {output_file}")


# ==================== 主程式 ====================
def main():
    parser = argparse.ArgumentParser(
        description="產生 A4 弧度測量尺 PDF 和 STL 檔案",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "-s", "--start",
        type=float,
        required=True,
        help="起始半徑 (mm)"
    )
    parser.add_argument(
        "-t", "--step",
        type=float,
        required=True,
        help="步進 (mm)"
    )
    parser.add_argument(
        "-e", "--end",
        type=float,
        required=True,
        help="終止半徑 (mm)"
    )
    args = parser.parse_args()

    # 生成半徑列表
    R_list = [
        round(args.start + i * args.step, 2)
        for i in range(int((args.end - args.start) / args.step) + 1)
    ]

    print(f"📊 將產生 {len(R_list)} 個弧度尺: R={R_list[0]} ~ {R_list[-1]} mm")
    generate_pdf(R_list)


if __name__ == "__main__":
    main()