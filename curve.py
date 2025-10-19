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
    FONT_SIZE_MM: float = 10.0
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

def _arc_points(cx, cy, r, ang1, ang2, n=64, ccw=True):
    if ccw:
        if ang2 < ang1: ang2 += 2*math.pi
        thetas = np.linspace(ang1, ang2, n)
    else:
        if ang1 < ang2: ang1 += 2*math.pi
        thetas = np.linspace(ang1, ang2, n)
    xs = cx + r*np.cos(thetas)
    ys = cy + r*np.sin(thetas)
    return np.column_stack([xs, ys])

def _circle_centers_through_PQ_with_radius(P, Q, r):
    """兩點 P,Q 與半徑 r → 可能的兩個圓心（在弦的±法線方向）。"""
    P = np.array(P, float); Q = np.array(Q, float)
    mid = (P + Q)/2.0
    v = Q - P
    L = np.linalg.norm(v)
    if L == 0 or L > 2*r + 1e-9:
        return None, None
    n = np.array([-v[1], v[0]])/L  # 單位法線
    h = math.sqrt(max(r*r - (L*0.5)**2, 0.0))
    C1 = mid + n*h
    C2 = mid - n*h
    return C1, C2

def calculate_arc_geometry(
    start_point: tuple[float, float],
    end_point: tuple[float, float],
    R: float,
    res: int = 200,
    arc_side: str = "lower",  # "lower" or "upper" - 選擇弦的下方或上方弧
    ccw: bool = True  # 弧線方向：True=逆時針，False=順時針
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """
    計算通過兩點的圓弧幾何

    Args:
        start_point: 起點座標 (x, y)
        end_point: 終點座標 (x, y)
        R: 弧半徑 (mm)
        res: 取樣點數
        arc_side: "lower" 或 "upper" - 選擇弦下方或上方的弧
        ccw: 弧線方向 (True=逆時針, False=順時針)

    Returns:
        (cx, cy, xs, ys): 圓心座標和弧線座標陣列

    Raises:
        ValueError: 當 R 小於弦長的一半時
    """
    P = np.array(start_point, float)
    Q = np.array(end_point, float)

    # 計算弦長
    chord_length = np.linalg.norm(Q - P)

    if R == 0:
        R == chord_length / 2.0 + 0.1
    if R < chord_length / 2.0:
        raise ValueError(
            f"弧半徑必須 >= 弦長的一半。"
            f"目前 R={R:.2f} mm, 弦長/2={chord_length/2.0:.2f} mm"
        )

    # 計算兩個可能的圓心
    C1, C2 = _circle_centers_through_PQ_with_radius(P, Q, R)

    if C1 is None:
        raise ValueError(f"無法以半徑 {R} 通過給定的兩點")

    # 根據 arc_side 選擇圓心
    # "lower" = 選 y 較小的圓心（弦下方的弧）
    # "upper" = 選 y 較大的圓心（弦上方的弧）
    if arc_side == "lower":
        cx, cy = (C1[0], C1[1]) if C1[1] < C2[1] else (C2[0], C2[1])
    else:  # "upper"
        cx, cy = (C1[0], C1[1]) if C1[1] > C2[1] else (C2[0], C2[1])

    # 計算起點和終點的角度
    angle_start = math.atan2(P[1] - cy, P[0] - cx)
    angle_end = math.atan2(Q[1] - cy, Q[0] - cx)

    # 生成弧線點，使用傳入的 ccw 參數
    arc_pts = _arc_points(cx, cy, R, angle_start, angle_end, n=res, ccw=ccw)
    xs = arc_pts[:, 0]
    ys = arc_pts[:, 1]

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
    res_main: int = BlockConfig.RES,
    # hole
    hole_r: float = HoleConfig.RADIUS_MM,
    hole_margin: float = HoleConfig.MARGIN_MM,
    # text
    text: Optional[str] = None,
    text_engrave: bool = True,
    # scallop settings
    scallop: bool = True,
    scallop_parts: int = 7,
    scallop_indices: tuple[int, ...] = (2, 4, 6),  # 1-based indices of segments to replace
    scallop_r: tuple[float, ...] = (0.0, 0.0, 0.0),  # 對應每個 scallop_indices 的半徑 (0=自動計算)
    filename: str | None = None,
) -> trimesh.Trimesh:
    """
    產生「上弧下平」的板件並輸出 STL

    Args:
        R: 主弧線半徑
        scallop_parts: 將弧線分成幾段（0 表示不分段）
        scallop_indices: 要替換成小圓弧的段落編號（1-based）
        scallop_r: 對應每個 scallop_indices 的小圓弧半徑
                   (0 表示自動計算：圓心在起點/終點中點，半徑=弦長/2)
    """
    if R <= width/2.0:
        raise ValueError(f"R must be > width/2. Given R={R}, width/2={width/2.0}")

    # 驗證 scallop_r 長度與 scallop_indices 相符
    if scallop and len(scallop_r) != len(scallop_indices):
        raise ValueError(
            f"scallop_r 的長度 ({len(scallop_r)}) 必須與 scallop_indices 的長度 ({len(scallop_indices)}) 相同"
        )

    # Step 1: 使用 calculate_arc_geometry 生成完整弧線點
    try:
        cx, cy, xs, ys = calculate_arc_geometry(
            start_point=(0.0, height),
            end_point=(width, height),
            R=R,
            res=res_main,
            arc_side="upper",  # 上方弧（凸向上）
            ccw=True  # 順時針
        )
    except ValueError as e:
        raise ValueError(f"無法生成 R={R} 的板件: {e}")

    arc_points = np.column_stack([xs, ys])

    # Step 2 & 3: 處理 scallop 分段
    if scallop_parts is None or scallop_parts == 0 or not scallop:
        # 不分段，直接使用完整弧線
        top_pts = arc_points.tolist()
    else:
        # 將弧線點分成 scallop_parts 段
        n_points = len(arc_points)
        segment_indices = np.linspace(0, n_points - 1, scallop_parts + 1, dtype=int)

        # 建立 segment_num -> scallop_r 的對應表
        scallop_r_map = dict(zip(scallop_indices, scallop_r))

        top_pts = []

        for i in range(scallop_parts):
            start_idx = segment_indices[i]
            end_idx = segment_indices[i + 1]

            # 取該段的起點和終點
            P = arc_points[start_idx]
            Q = arc_points[end_idx]

            segment_num = i + 1  # 1-based

            if segment_num in scallop_r_map:
                # Step 3: 用小圓弧替換此段，使用對應的半徑
                current_scallop_r = scallop_r_map[segment_num]

                # 如果 scallop_r == 0，自動計算半徑（圓心在中點）
                if current_scallop_r == 0:
                    # 弦長的一半 = 最小可能半徑
                    chord_length = np.linalg.norm(Q - P)
                    current_scallop_r = chord_length / 2.0
                    print(f"ℹ️  Segment {segment_num}: scallop_r=0，自動計算為 {current_scallop_r:.2f} mm")

                try:
                    _, _, seg_xs, seg_ys = calculate_arc_geometry(
                        start_point=(P[0], P[1]),
                        end_point=(Q[0], Q[1]),
                        R=current_scallop_r,
                        res=max(32, (end_idx - start_idx)),
                        arc_side="lower",  # 下方弧
                        ccw=True  # 逆時針（外凸效果）
                    )
                    seg_pts = np.column_stack([seg_xs, seg_ys])
                except ValueError as e:
                    raise ValueError(
                        f"Segment {segment_num}: 無法以 r={current_scallop_r} 建立 scallop. {e}"
                    )
            else:
                # 保留原始弧線段
                seg_pts = arc_points[start_idx:end_idx + 1]

            # 添加點（避免重複起點）
            if len(top_pts) == 0:
                top_pts.extend(seg_pts.tolist())
            else:
                # 跳過起點避免重複
                if np.linalg.norm(np.array(top_pts[-1]) - seg_pts[0]) > 1e-6:
                    top_pts.append(seg_pts[0].tolist())
                top_pts.extend(seg_pts[1:].tolist())

    # 組外輪廓：上緣 → 右下 → 左下
    outline = []
    outline.extend(top_pts)
    outline.append([width, 0.0])
    outline.append([0.0, 0.0])
    outer = Polygon(outline)

    if not outer.is_valid:
        outer = outer.buffer(0)

    # 若 buffer(0) 回傳 MultiPolygon，取最大面積的 Polygon
    if isinstance(outer, MultiPolygon):
        outer = max(outer.geoms, key=lambda p: p.area)

    # 確保 outer 是 Polygon
    if not isinstance(outer, Polygon):
        raise RuntimeError(f"outer should be Polygon but got {type(outer)}")

    # 建立圓孔
    hole_center = (hole_margin + hole_r, hole_margin + hole_r)
    hole = Point(hole_center).buffer(hole_r, resolution=64)

    # 使用 difference 而非直接建立帶洞的 Polygon
    main_poly = outer.difference(hole)

    # difference 可能回傳 MultiPolygon
    if isinstance(main_poly, MultiPolygon):
        main_poly = max(main_poly.geoms, key=lambda p: p.area)

    if not main_poly.is_valid:
        main_poly = main_poly.buffer(0)
        if isinstance(main_poly, MultiPolygon):
            main_poly = max(main_poly.geoms, key=lambda p: p.area)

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
            _, _, xs, ys = calculate_arc_geometry(
                start_point=(0.0, cell_h_mm),
                end_point=(cell_w_mm, cell_h_mm),
                R=R,
                res=100,
                arc_side="upper",
                ccw=True  # 順時針
            )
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
        thickness=BlockConfig.THICKNESS_MM,
        res_main=BlockConfig.RES,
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