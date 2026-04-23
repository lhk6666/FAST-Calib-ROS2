#!/usr/bin/env python3
"""
generate_board.py — Generate a FAST-Calib calibration board at any size.

Board layout (DICT_6X6_250, IDs: top-left=1, top-right=2, bottom-left=3, bottom-right=4):

    ┌──────────────────────────────────────────────┐
    │  [ID1]                              [ID2]    │
    │                                              │
    │          ( ○ )          ( ○ )                │
    │                                              │
    │          ( ○ )          ( ○ )                │
    │                                              │
    │  [ID3]                              [ID4]    │
    └──────────────────────────────────────────────┘

Reference board (1400 × 1000 mm):
  • 4 ArUco markers (200 mm) at corners, 50 mm from each edge
  • 4 circular holes (r=120 mm) in a 500 × 400 mm grid at board centre

Usage:
    # Single image (e.g. for A3 printing):
    python3 generate_board.py --width 560 --dpi 300 --out board.png

    # 4-tile A4 assembly:
    python3 generate_board.py --tile --dpi 300

    # Custom size tiles:
    python3 generate_board.py --tile --width 560 --dpi 300
"""

import argparse
import os
import numpy as np
import cv2
import sys

# ── Reference dimensions (mm) ─────────────────────────────────────────────────
REF_BOARD_W  = 1400.0   # board width
REF_BOARD_H  = 1000.0   # board height
REF_MARKER   =  200.0   # ArUco marker side length
REF_MARGIN   =   50.0   # gap from board edge to marker edge
REF_CIRCLE_R =  120.0   # circle radius
REF_CW       =  500.0   # horiz. distance between circle centres
REF_CH       =  400.0   # vert.  distance between circle centres

# Marker-centre half-distances from board centre
REF_QW = REF_BOARD_W / 2 - REF_MARGIN - REF_MARKER / 2   # 550 mm
REF_QH = REF_BOARD_H / 2 - REF_MARGIN - REF_MARKER / 2   # 350 mm

# A4 printable area (assuming 12 mm margins on all sides)
A4_W_MM = 210 - 24   # 186 mm
A4_H_MM = 297 - 24   # 273 mm


# ── Helpers ────────────────────────────────────────────────────────────────────

def mm2px_f(mm, dpi):
    return mm * dpi / 25.4

def make_aruco(marker_id, side_px):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    img = np.zeros((side_px, side_px), dtype=np.uint8)
    cv2.aruco.generateImageMarker(d, marker_id, side_px, img, 1)
    return img

def paste(canvas, patch, cx, cy):
    h, w = patch.shape
    x0, y0 = cx - w // 2, cy - h // 2
    x1, y1 = x0 + w, y0 + h
    sx0 = max(0, -x0); sx1 = sx0 + (min(x1, canvas.shape[1]) - max(x0, 0))
    sy0 = max(0, -y0); sy1 = sy0 + (min(y1, canvas.shape[0]) - max(y0, 0))
    dx0 = max(x0, 0);  dx1 = dx0 + (sx1 - sx0)
    dy0 = max(y0, 0);  dy1 = dy0 + (sy1 - sy0)
    if dx1 > dx0 and dy1 > dy0:
        canvas[dy0:dy1, dx0:dx1] = patch[sy0:sy1, sx0:sx1]

def save_png(path, img, dpi):
    try:
        from PIL import Image as PILImage
        PILImage.fromarray(img).save(path, dpi=(dpi, dpi))
    except ImportError:
        cv2.imwrite(path, img)
        print(f"  ⚠  Pillow not found — DPI metadata not embedded in {path}.")
        print(f"     Tell the printer to print at 100% scale (no fit-to-page).")

def draw_crosshair(canvas, cx, cy, arm_px, thickness=2, color=128):
    """Draw a +-crosshair for tile alignment."""
    cv2.line(canvas, (cx - arm_px, cy), (cx + arm_px, cy), color, thickness)
    cv2.line(canvas, (cx, cy - arm_px), (cx, cy + arm_px), color, thickness)

def print_config(board_width_mm, board_h_mm, scale, dpi, W, H, out_label):
    marker_m = REF_MARKER  * scale / 1000
    qw_m     = REF_QW      * scale / 1000
    qh_m     = REF_QH      * scale / 1000
    cw_m     = REF_CW      * scale / 1000
    ch_m     = REF_CH      * scale / 1000
    cr_m     = REF_CIRCLE_R* scale / 1000
    print(f"\n{'='*62}")
    print(f"  Output         : {out_label}")
    print(f"  Physical size  : {board_width_mm:.1f} × {board_h_mm:.1f} mm")
    print(f"  Image size     : {W} × {H} px  ({dpi} DPI)")
    print(f"{'='*62}")
    print(f"\n  ► Copy into plant_vpr_localization/configs/calib_params.yaml:\n")
    print(f"    marker_size:             {marker_m:.4f}   # m")
    print(f"    delta_width_qr_center:   {qw_m:.4f}   # m")
    print(f"    delta_height_qr_center:  {qh_m:.4f}   # m")
    print(f"    delta_width_circles:     {cw_m:.4f}   # m")
    print(f"    delta_height_circles:    {ch_m:.4f}   # m")
    print(f"    circle_radius:           {cr_m:.4f}   # m")
    print(f"{'='*62}\n")


# ── Board renderer ─────────────────────────────────────────────────────────────

def render_board(board_width_mm, dpi):
    """Return (canvas, scale, board_h_mm)."""
    scale = board_width_mm / REF_BOARD_W
    board_h_mm = REF_BOARD_H * scale
    mpx = dpi / 25.4   # mm → px factor

    W = int(round(board_width_mm * mpx))
    H = int(round(board_h_mm    * mpx))
    canvas = np.full((H, W), 255, dtype=np.uint8)

    cx, cy = W // 2, H // 2

    marker_px  = int(round(REF_MARKER   * scale * mpx))
    circle_px  = int(round(REF_CIRCLE_R * scale * mpx))
    cw_px      = int(round(REF_CW / 2   * scale * mpx))
    ch_px      = int(round(REF_CH / 2   * scale * mpx))
    qw_px      = int(round(REF_QW       * scale * mpx))
    qh_px      = int(round(REF_QH       * scale * mpx))
    ring_t     = max(3, circle_px // 12)
    border_px  = max(2, int(round(3 * mpx)))

    # Circles (outlines = cut guides)
    for sx, sy in [(-1,+1),(+1,+1),(-1,-1),(+1,-1)]:
        cv2.circle(canvas, (cx + sx*cw_px, cy - sy*ch_px), circle_px, 0, ring_t)

    # ArUco markers
    for mid, mx, my in [
        (1, cx - qw_px, cy - qh_px),
        (2, cx + qw_px, cy - qh_px),
        (3, cx - qw_px, cy + qh_px),
        (4, cx + qw_px, cy + qh_px),
    ]:
        paste(canvas, make_aruco(mid, marker_px), mx, my)

    # Board border
    cv2.rectangle(canvas, (border_px, border_px), (W-border_px, H-border_px), 0, border_px)

    return canvas, scale, board_h_mm


# ── Single-image mode ──────────────────────────────────────────────────────────

def generate_single(board_width_mm, dpi, out_path):
    canvas, scale, board_h_mm = render_board(board_width_mm, dpi)
    H, W = canvas.shape
    save_png(out_path, canvas, dpi)
    print_config(board_width_mm, board_h_mm, scale, dpi, W, H, out_path)
    print(f"  ► Print at EXACTLY {board_width_mm:.0f} mm wide (disable 'fit to page').")
    print(f"    Verify dimensions with a ruler before recording the bag.\n")


# ── 4-tile A4 assembly mode ────────────────────────────────────────────────────

def generate_tiles(board_width_mm, dpi, out_dir):
    """
    Split the board into 4 A4 tiles (2 cols × 2 rows), no bleed, no overlap.

    Each tile contains exactly 1/4 of the board image centred on an A4 sheet
    (210 × 297 mm). A thin black cut-line frames the content area. After
    printing at 100 %, cut along the cut-line and butt the four sheets together
    directly on the backing board.

    Default board width is 420 mm (= A3 width), giving tiles of 210 × 150 mm —
    a perfect fit for A4 paper with room to spare for the cut-line.
    """
    canvas, scale, board_h_mm = render_board(board_width_mm, dpi)
    H, W = canvas.shape
    mpx = dpi / 25.4

    # A4 sheet in pixels
    A4_W_PX = int(round(210.0 * mpx))
    A4_H_PX = int(round(297.0 * mpx))

    # Each tile is exactly half the board in each axis (clamped to A4)
    tile_content_w = min(W // 2 + (W % 2), A4_W_PX)
    tile_content_h = min(H // 2 + (H % 2), A4_H_PX)

    if (W // 2) > A4_W_PX or (H // 2) > A4_H_PX:
        print(
            f"  ⚠  Tile content ({W//2/mpx:.0f}×{H//2/mpx:.0f} mm) "
            f"exceeds A4 printable area. Consider reducing --width."
        )

    os.makedirs(out_dir, exist_ok=True)

    positions = [
        ("TL", 0,              0),
        ("TR", 0,              W // 2),
        ("BL", H // 2,         0),
        ("BR", H // 2,         W // 2),
    ]

    CUT_PX = max(2, int(round(0.5 * mpx)))   # 0.5 mm cut-line

    # Each tile's content is placed at the corner of the A4 sheet that matches
    # its position on the final board, so all four sheets can be placed corner-
    # to-corner on the backing board with no measuring or cutting required.
    #   TL → content at top-left  of A4  (dr=0,       dc=0      )
    #   TR → content at top-right of A4  (dr=0,       dc=A4_W-cw)
    #   BL → content at bot-left  of A4  (dr=A4_H-ch, dc=0      )
    #   BR → content at bot-right of A4  (dr=A4_H-ch, dc=A4_W-cw)
    corner_offsets = {
        "TL": (0,             0),
        "TR": (0,             "A4_W-cw"),
        "BL": ("A4_H-ch",    0),
        "BR": ("A4_H-ch",    "A4_W-cw"),
    }

    for name, r0, c0 in positions:
        r1 = min(r0 + tile_content_h, H)
        c1 = min(c0 + tile_content_w, W)
        content = canvas[r0:r1, c0:c1]
        ch, cw = content.shape

        dr_expr, dc_expr = corner_offsets[name]
        dr = (A4_H_PX - ch) if isinstance(dr_expr, str) else dr_expr
        dc = (A4_W_PX - cw) if isinstance(dc_expr, str) else dc_expr

        sheet = np.full((A4_H_PX, A4_W_PX), 255, dtype=np.uint8)
        sheet[dr:dr+ch, dc:dc+cw] = content

        # Cut-line on the OUTER edges only (the inner seam edges need no cutting)
        if name in ("TL", "TR"):   # top tiles: cut-line at top
            cv2.line(sheet, (dc, dr), (dc+cw-1, dr), 0, CUT_PX)
        else:                       # bottom tiles: cut-line at bottom
            cv2.line(sheet, (dc, dr+ch-1), (dc+cw-1, dr+ch-1), 0, CUT_PX)
        if name in ("TL", "BL"):   # left tiles: cut-line at left
            cv2.line(sheet, (dc, dr), (dc, dr+ch-1), 0, CUT_PX)
        else:                       # right tiles: cut-line at right
            cv2.line(sheet, (dc+cw-1, dr), (dc+cw-1, dr+ch-1), 0, CUT_PX)

        path = os.path.join(out_dir, f"board_tile_{name}.png")
        save_png(path, sheet, dpi)
        print(f"  {name}: {path}  (content {cw/mpx:.1f} × {ch/mpx:.1f} mm on A4)")

    print_config(board_width_mm, board_h_mm, scale, dpi,
                 W, H, f"{out_dir}/board_tile_*.png")
    print("  ► Assembly:")
    print("    1. Print all 4 files at 100% / actual size (disable 'fit to page').")
    print("    2. Place A3 board face-up.")
    print("    3. Align each sheet by its PRINTED CORNER to the matching corner of the A3 board:")
    print("         TL → top-left corner   TR → top-right corner")
    print("         BL → bot-left corner   BR → bot-right corner")
    print("    4. The inner edges meet automatically — tape or glue from behind.")
    print("    5. Trim outer white margins flush with the board edge if desired.")
    print(f"    → Final board: {board_width_mm:.0f} × {board_h_mm:.0f} mm\n")


# ── Markers-only mode ─────────────────────────────────────────────────────────

def generate_markers_only(board_width_mm: float, dpi: int, out_dir: str) -> None:
    """
    Generate 4 individual ArUco marker images (for cutting & pasting onto a
    physical board) plus an annotated layout diagram.

    The layout diagram shows exact placement coordinates so the user can:
      • Mark circle centres with a compass and cut the holes.
      • Align and paste the printed markers at the correct positions.
    """
    scale  = board_width_mm / REF_BOARD_W
    board_h_mm = REF_BOARD_H * scale
    mpx    = dpi / 25.4

    marker_mm  = REF_MARKER   * scale
    circle_r   = REF_CIRCLE_R * scale
    cw_mm      = REF_CW       * scale   # horiz dist between circle centres
    ch_mm      = REF_CH       * scale   # vert  dist between circle centres
    qw_mm      = REF_QW       * scale   # horiz dist from board centre to marker centre
    qh_mm      = REF_QH       * scale   # vert  dist from board centre to marker centre

    os.makedirs(out_dir, exist_ok=True)

    # ── 1. All 4 markers on a single A4 sheet ────────────────────────────────
    marker_px = int(round(marker_mm * mpx))
    ids_names = [(1, "TL"), (2, "TR"), (3, "BL"), (4, "BR")]

    A4_W_PX = int(round(210.0 * mpx))
    A4_H_PX = int(round(297.0 * mpx))
    sheet = np.full((A4_H_PX, A4_W_PX), 255, dtype=np.uint8)

    # Layout: 2×2 grid, evenly spaced with equal margins
    margin_x = (A4_W_PX - 2 * marker_px) // 3
    margin_y = (A4_H_PX - 2 * marker_px) // 3

    grid_positions = {
        "TL": (0, 0), "TR": (0, 1),
        "BL": (1, 0), "BR": (1, 1),
    }
    label_fs = max(0.4, mpx * 2.5)
    for mid, name in ids_names:
        row, col = grid_positions[name]
        x0 = margin_x + col * (marker_px + margin_x)
        y0 = margin_y + row * (marker_px + margin_y)
        img = make_aruco(mid, marker_px)
        sheet[y0:y0+marker_px, x0:x0+marker_px] = img
        # Label below each marker
        label = f"ID{mid} ({name})  {marker_mm:.0f}mm"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, label_fs, 1)
        lx = x0 + marker_px//2 - tw//2
        ly = y0 + marker_px + max(6, int(round(3*mpx))) + th
        cv2.putText(sheet, label, (lx, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, label_fs, 0, 1, cv2.LINE_AA)
        # Thin border around each marker (cut guide)
        cv2.rectangle(sheet, (x0-1, y0-1), (x0+marker_px, y0+marker_px), 0, 1)

    sheet_path = os.path.join(out_dir, "markers_a4.png")
    save_png(sheet_path, sheet, dpi)
    print(f"  markers sheet: {sheet_path}  (A4, print at 100%, 4×{marker_mm:.0f}mm markers)")

    # ── 2. Annotated layout diagram ──────────────────────────────────────────
    # Draw at a lower DPI so the diagram fits on one sheet
    DIAG_DPI = 150
    dm = DIAG_DPI / 25.4
    DW = int(round(board_width_mm * dm))
    DH = int(round(board_h_mm    * dm))

    diag = np.full((DH, DW), 255, dtype=np.uint8)
    cx, cy = DW // 2, DH // 2

    # Board border
    bpx = max(2, int(round(2 * dm)))
    cv2.rectangle(diag, (bpx, bpx), (DW-bpx, DH-bpx), 0, bpx)

    # Circles with cross-hair centres
    cw_px = int(round(cw_mm / 2 * dm))
    ch_px = int(round(ch_mm / 2 * dm))
    cr_px = int(round(circle_r * dm))
    arm   = max(8, cr_px // 3)
    for sx, sy in [(-1,+1),(+1,+1),(-1,-1),(+1,-1)]:
        ox, oy = cx + sx * cw_px, cy - sy * ch_px
        cv2.circle(diag, (ox, oy), cr_px, 0, max(2, int(round(1.5*dm))))
        cv2.line(diag, (ox-arm, oy), (ox+arm, oy), 80, 1)
        cv2.line(diag, (ox, oy-arm), (ox, oy+arm), 80, 1)

    # Marker outlines (dashed rectangles)
    qw_px = int(round(qw_mm * dm))
    qh_px = int(round(qh_mm * dm))
    mp    = int(round(marker_mm / 2 * dm))
    for mid, name in ids_names:
        sx = -1 if "L" in name else +1
        sy = -1 if "T" in name else +1
        mx, my = cx + sx * qw_px, cy + sy * qh_px
        x0, y0, x1, y1 = mx-mp, my-mp, mx+mp, my+mp
        # dashed rectangle
        dash, gap = max(4, int(round(3*dm))), max(2, int(round(2*dm)))
        for x in range(x0, x1, dash+gap):
            cv2.line(diag, (x, y0), (min(x+dash, x1), y0), 0, 1)
            cv2.line(diag, (x, y1), (min(x+dash, x1), y1), 0, 1)
        for y in range(y0, y1, dash+gap):
            cv2.line(diag, (x0, y), (x0, min(y+dash, y1)), 0, 1)
            cv2.line(diag, (x1, y), (x1, min(y+dash, y1)), 0, 1)
        # label
        label = f"ID{mid}"
        font_scale = max(0.4, dm * 3)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        cv2.putText(diag, label, (mx - tw//2, my + th//2),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, 0, 1, cv2.LINE_AA)

    # ── Dimension annotations ────────────────────────────────────────────────
    def draw_dim(img, p1, p2, text, offset=(0, -12)):
        """Draw a simple dimension line with label."""
        cv2.line(img, p1, p2, 100, 1)
        mx, my = (p1[0]+p2[0])//2 + offset[0], (p1[1]+p2[1])//2 + offset[1]
        fs = max(0.3, dm * 2.2)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        cv2.putText(img, text, (mx - tw//2, my + th//2),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, 60, 1, cv2.LINE_AA)

    # Board width/height
    draw_dim(diag, (bpx, DH-10), (DW-bpx, DH-10), f"{board_width_mm:.0f} mm", (0, -6))
    draw_dim(diag, (DW-10, bpx), (DW-10, DH-bpx), f"{board_h_mm:.0f} mm",    (0, 0))

    # Circle centre spacing
    draw_dim(diag,
             (cx - cw_px, cy - ch_px - cr_px - 6),
             (cx + cw_px, cy - ch_px - cr_px - 6),
             f"circles horiz: {cw_mm:.0f} mm")
    draw_dim(diag,
             (cx - cw_px - cr_px - 6, cy - ch_px),
             (cx - cw_px - cr_px - 6, cy + ch_px),
             f"vert: {ch_mm:.0f} mm", (-4, 0))

    # Circle radius label near top-left circle
    tl_cx, tl_cy = cx - cw_px, cy - ch_px
    fs2 = max(0.3, dm * 2.0)
    cv2.putText(diag, f"r={circle_r:.0f}mm",
                (tl_cx + cr_px + 3, tl_cy),
                cv2.FONT_HERSHEY_SIMPLEX, fs2, 60, 1, cv2.LINE_AA)

    # Marker size label
    cv2.putText(diag, f"marker={marker_mm:.0f}mm sq",
                (cx - qw_px, cy - qh_px - mp - 8),
                cv2.FONT_HERSHEY_SIMPLEX, fs2, 60, 1, cv2.LINE_AA)

    diag_path = os.path.join(out_dir, "layout_diagram.png")
    save_png(diag_path, diag, DIAG_DPI)
    print(f"\n  layout:  {diag_path}  (print at any size — for reference only)")

    # ── Summary ──────────────────────────────────────────────────────────────
    marker_m = marker_mm / 1000
    qw_m     = qw_mm     / 1000
    qh_m     = qh_mm     / 1000
    cw_m     = cw_mm     / 1000
    ch_m     = ch_mm     / 1000
    cr_m     = circle_r  / 1000

    print(f"\n{'='*62}")
    print(f"  Board size     : {board_width_mm:.0f} × {board_h_mm:.0f} mm")
    print(f"  Marker size    : {marker_mm:.1f} × {marker_mm:.1f} mm  (print & paste)")
    print(f"  Circle radius  : {circle_r:.1f} mm  (cut with compass or hole saw)")
    print(f"  Circle centres : {cw_mm:.0f} mm apart horizontally, {ch_mm:.0f} mm vertically")
    print(f"  Marker centres : {qw_mm:.0f} mm from board centre (horiz), {qh_mm:.0f} mm (vert)")
    print(f"{'='*62}")
    print(f"\n  ► Copy into plant_vpr_localization/configs/calib_params.yaml:\n")
    print(f"    marker_size:             {marker_m:.4f}")
    print(f"    delta_width_qr_center:   {qw_m:.4f}")
    print(f"    delta_height_qr_center:  {qh_m:.4f}")
    print(f"    delta_width_circles:     {cw_m:.4f}")
    print(f"    delta_height_circles:    {ch_m:.4f}")
    print(f"    circle_radius:           {cr_m:.4f}")
    print(f"\n  ► Steps:")
    print(f"    1. Print layout_diagram.png and use it as a placement guide.")
    print(f"    2. Find board centre, mark the 4 circle centres (see diagram).")
    print(f"    3. Cut circles with compass+knife or {circle_r:.0f}mm hole saw.")
    print(f"    4. Print the 4 marker_*.png files at EXACTLY {marker_mm:.0f}mm wide.")
    print(f"    5. Paste markers at the corner positions shown in the diagram.")
    print(f"{'='*62}\n")


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate FAST-Calib LiDAR-camera calibration board")
    parser.add_argument("--width", type=float, default=420.0,
                        help="Total board width in mm (default: 420 = A3 width)")
    parser.add_argument("--dpi",   type=int,   default=300,
                        help="Output DPI (default: 300)")
    parser.add_argument("--out",   type=str,   default="calibration_board.png",
                        help="Output file for single-image mode")
    parser.add_argument("--tile",  action="store_true",
                        help="Split into 4 A4 tiles for home printing & assembly")
    parser.add_argument("--tile-dir", type=str, default="board_tiles",
                        help="Output directory for tiles (default: board_tiles/)")
    parser.add_argument("--markers-only", action="store_true",
                        help="Generate 4 individual marker images + layout diagram "
                             "(for printing & pasting onto a physical board)")
    parser.add_argument("--markers-dir", type=str, default="markers",
                        help="Output directory for markers-only mode (default: markers/)")
    args = parser.parse_args()

    if args.width < 100:
        print("ERROR: --width must be >= 100 mm", file=sys.stderr); sys.exit(1)

    if args.markers_only:
        generate_markers_only(args.width, args.dpi, args.markers_dir)
    elif args.tile:
        generate_tiles(args.width, args.dpi, args.tile_dir)
    else:
        generate_single(args.width, args.dpi, args.out)


if __name__ == "__main__":
    main()
