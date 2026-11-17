"""
build_e2espot_drawio.py

Generates e2espot.drawio accurately representing the Stanford/Adobe E2E-Spot
architecture (paper 2207.10213v1, ECCV 2022 & SoccerNet 2022 Runner-up).

Strictly follows:
  1. 2304.md conceptual style: Clean architectural terminology, NO raw code lines,
     focused vocabulary, explicit functional blocks, seamless orthogonal connectors.
  2. Clear division into:
     - SECTION A: END-TO-END ARCHITECTURE & TRAINING PIPELINE (QUY TRÌNH HUẤN LUYỆN ĐA KHUNG HÌNH)
     - SECTION B: END-TO-END INFERENCE & BENCHMARK EVALUATION (LUỒNG THỰC NGHIỆM SUY LUẬN TOÀN CỤC)
  3. Visual color harmony matching 2304.drawio, oppo.drawio, deltalab.drawio, and baidu.drawio.
"""

import os
import xml.etree.ElementTree as ET
from xml.dom import minidom


def create_drawio_xml(diagram_name="E2E-Spot Architecture (ECCV 2022)", width=1760, height=1480):
    mxfile = ET.Element('mxfile', host="65bd71144e")
    diagram = ET.SubElement(mxfile, 'diagram', id="diagram_e2espot", name=diagram_name)
    model = ET.SubElement(
        diagram, 'mxGraphModel',
        dx="1100", dy="1900", grid="0", gridSize="10",
        guides="1", tooltips="1", connect="1", arrows="1",
        fold="1", page="1", pageScale="1",
        pageWidth=str(width), pageHeight=str(height),
        math="0", shadow="0"
    )
    root = ET.SubElement(model, 'root')
    ET.SubElement(root, 'mxCell', id="0")
    ET.SubElement(root, 'mxCell', id="1", parent="0")
    return mxfile, root


def add_geometry(cell, x=None, y=None, width=None, height=None, relative=None, points=None):
    attribs = {'as': 'geometry'}
    if relative is not None:
        attribs['relative'] = str(relative)
    if x is not None:
        attribs['x'] = str(x)
    if y is not None:
        attribs['y'] = str(y)
    if width is not None:
        attribs['width'] = str(width)
    if height is not None:
        attribs['height'] = str(height)
    geom = ET.SubElement(cell, 'mxGeometry', attribs)
    if points:
        arr = ET.SubElement(geom, 'Array', {'as': 'points'})
        for px, py in points:
            ET.SubElement(arr, 'mxPoint', {'x': str(px), 'y': str(py)})
    return geom


def add_edge(root, edge_id, source_id, target_id, label="", style=None, points=None, exit_x=None, exit_y=None, entry_x=None, entry_y=None):
    if style is None:
        style = (
            "edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;jettySize=auto;"
            "html=1;strokeColor=#475569;strokeWidth=1.5;fontFamily=Segoe UI;fontSize=10;"
            "fontColor=#334155;labelBackgroundColor=#FFFFFF;"
        )
    if exit_x is not None and exit_y is not None:
        style += f"exitX={exit_x};exitY={exit_y};exitDx=0;exitDy=0;"
    if entry_x is not None and entry_y is not None:
        style += f"entryX={entry_x};entryY={entry_y};entryDx=0;entryDy=0;"

    edge = ET.SubElement(
        root, 'mxCell', id=edge_id, value=label,
        style=style, edge="1", parent="1",
        source=source_id, target=target_id
    )
    add_geometry(edge, relative=1, points=points)
    return edge


def build_diagram():
    mxfile, root = create_drawio_xml()

    base_style = "rounded=1;whiteSpace=wrap;html=1;fontFamily=Segoe UI;fontSize=11;arcSize=10;"
    styles = {
        'input': base_style + "fillColor=#E2E8F0;strokeColor=#64748B;fontColor=#1E293B;strokeWidth=1.5;",
        'feature': base_style + "fillColor=#DBEAFE;strokeColor=#2563EB;fontColor=#1E3A8A;strokeWidth=1.5;",
        'feature_sub': base_style + "fillColor=#EFF6FF;strokeColor=#3B82F6;fontColor=#1E40AF;strokeWidth=1.2;",
        'gsm': base_style + "fillColor=#FEE2E2;strokeColor=#EF4444;fontColor=#991B1B;strokeWidth=1.5;",
        'gsm_sub': base_style + "fillColor=#FEF2F2;strokeColor=#F87171;fontColor=#B91C1C;strokeWidth=1.2;",
        'gru': base_style + "fillColor=#EDE9FE;strokeColor=#8B5CF6;fontColor=#4C1D95;strokeWidth=1.5;",
        'gru_sub': base_style + "fillColor=#FAF5FF;strokeColor=#A855F7;fontColor=#581C87;strokeWidth=1.2;",
        'spot': base_style + "fillColor=#DCFCE7;strokeColor=#16A34A;fontColor=#14532D;strokeWidth=1.5;",
        'spot_sub': base_style + "fillColor=#F0FDF4;strokeColor=#22C55E;fontColor=#15803D;strokeWidth=1.2;",
        'loss': base_style + "fillColor=#FFE4E6;strokeColor=#E11D48;fontColor=#881337;strokeWidth=1.5;fontStyle=1;",
        'output': base_style + "fillColor=#FEF9C3;strokeColor=#CA8A04;fontColor=#713F12;strokeWidth=2;fontStyle=1;fontSize=12;",
        'card': base_style + "fillColor=#F1F5F9;strokeColor=#94A3B8;fontColor=#334155;strokeWidth=1.2;"
    }

    # ==========================================
    # MAIN HEADER TITLE
    # ==========================================
    title_cell = ET.SubElement(
        root, 'mxCell', id="TITLE",
        value="<b>E2E-Spot: Spotting Temporally Precise, Fine-Grained Events in Video</b><br/>"
              "<font style='font-size:11px;font-weight:normal;color:#475569;'>Stanford University &amp; Adobe Research (ECCV 2022 &middot; 2nd Place SoccerNet-v2 Action Spotting Challenge 2022) &middot; "
              "End-to-End Single-GPU Trainable Pipeline: Lightweight RegNet-Y + Gate Shift Modules (GSM) + Bidirectional GRU</font>",
        style="text;html=1;align=center;verticalAlign=middle;whiteSpace=wrap;rounded=0;fontSize=15;fontFamily=Segoe UI;fontColor=#0F172A;",
        vertex="1", parent="1"
    )
    add_geometry(title_cell, x=40, y=10, width=1680, height=35)

    # ==========================================
    # SECTION A: END-TO-END ARCHITECTURE & TRAINING PIPELINE
    # ==========================================
    sec_a_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=28;horizontal=1;"
        "fillColor=#F8FAFC;strokeColor=#1E40AF;strokeWidth=2;rounded=1;arcSize=4;"
        "fontColor=#1E3A8A;fontSize=12;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    sec_a = ET.SubElement(
        root, 'mxCell', id="SEC_A",
        value="PHẦN A &middot; KIẾN TRÚC MÔ HÌNH &amp; QUY TRÌNH HUẤN LUYỆN END-TO-END TRÊN GPU ĐƠN (END-TO-END TRAINING PIPELINE)",
        style=sec_a_style, vertex="1", parent="1"
    )
    add_geometry(sec_a, x=40, y=55, width=1680, height=755)

    # Training Clip Input
    tr_clip = ET.SubElement(
        root, 'mxCell', id="TR_CLIP_IN",
        value="<b>RGB Video Clip (Huấn luyện)</b><br/>Chuỗi N = 100 khung hình liên tiếp<br/>Kích thước tensor: <b>[B, 100, 3, 224, 224]</b><br/>Lấy mẫu ngẫu nhiên từ video thể thao",
        style=styles['input'], vertex="1", parent="1"
    )
    add_geometry(tr_clip, x=65, y=95, width=250, height=65)

    # Data Augmentation Suite
    tr_aug = ET.SubElement(
        root, 'mxCell', id="TR_AUG",
        value="<b>Bộ Tăng cường Dữ liệu (Augmentation Suite)</b><br/>Cắt ngẫu nhiên ngang (Crop 224&times;224) &bull; Biến đổi màu (Color Jitter)<br/>Làm mờ Gauss (Gaussian Blur) &bull; Trộn mẫu thời gian (Mixup)",
        style=styles['input'], vertex="1", parent="1"
    )
    add_geometry(tr_aug, x=345, y=95, width=330, height=65)

    # Augmented Stream
    tr_stream = ET.SubElement(
        root, 'mxCell', id="TR_STREAM",
        value="<b>Dòng Khung hình Chuẩn hóa</b><br/>Tensor tăng cường: <b>[B, 100, 3, 224, 224]</b><br/>Sẵn sàng nạp trực tiếp vào mạng F",
        style=styles['feature'], vertex="1", parent="1"
    )
    add_geometry(tr_stream, x=705, y=95, width=240, height=65)

    # Note on Single GPU Trainability
    tr_gpu_note = ET.SubElement(
        root, 'mxCell', id="TR_GPU_NOTE",
        value="<b>Ưu thế Tối ưu Bộ nhớ &amp; Tốc độ Huấn luyện</b><br/>"
              "&bull; Khả năng xử lý <b>100 khung hình liên tiếp</b> trên <b>1 GPU đơn lẻ</b> (Nvidia A5000 24GB)<br/>"
              "&bull; Batch size tối đa: <b>18 clips (200MF)</b> hoặc <b>8 clips (800MF)</b> &middot; Không cần lưu trữ trung gian",
        style=styles['card'], vertex="1", parent="1"
    )
    add_geometry(tr_gpu_note, x=975, y=95, width=720, height=65)

    # --- SUB-SWIMLANE F: LOCAL SPATIAL-TEMPORAL EXTRACTOR F ---
    f_swim_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=24;horizontal=1;"
        "fillColor=#EFF6FF;strokeColor=#2563EB;strokeWidth=1.5;rounded=1;arcSize=4;"
        "fontColor=#1E3A8A;fontSize=11;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    f_swim = ET.SubElement(
        root, 'mxCell', id="F_SWIM",
        value="BỘ TRÍCH XUẤT ĐẶC TRƯNG KHÔNG-THỜI GIAN CỤC BỘ F (LOCAL SPATIAL-TEMPORAL FEATURE EXTRACTOR &middot; REGNET-Y + GSM)",
        style=f_swim_style, vertex="1", parent="1"
    )
    add_geometry(f_swim, x=65, y=175, width=1630, height=270)

    # RegNet-Y Backbone
    f_regnet = ET.SubElement(
        root, 'mxCell', id="F_REGNET",
        value="<b>Xương sống 2D CNN: RegNet-Y</b><br/>"
              "Phiên bản <b>200MF</b> (3.2M params) hoặc <b>800MF</b> (6.2M params)<br/>"
              "Khởi tạo trọng số từ ImageNet-1K &middot; Xử lý độc lập từng ảnh<br/>"
              "Hiệu quả tham số vượt trội hoàn toàn so với ResNet-18/152",
        style=styles['feature'], vertex="1", parent="1"
    )
    add_geometry(f_regnet, x=85, y=215, width=280, height=75)

    # GSM Sub-box Anatomy
    gsm_box_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=20;horizontal=1;"
        "fillColor=#FEF2F2;strokeColor=#EF4444;strokeWidth=1.5;rounded=1;arcSize=4;"
        "fontColor=#991B1B;fontSize=10;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    gsm_box = ET.SubElement(
        root, 'mxCell', id="GSM_BOX",
        value="GIẢI PHẪU MÔ-ĐUN DỊCH CHUYỂN CỔNG GSM (GATE SHIFT MODULE &middot; CHÈN VÀO MỖI RESIDUAL BLOCK)",
        style=gsm_box_style, vertex="1", parent="1"
    )
    add_geometry(gsm_box, x=395, y=210, width=760, height=220)

    # Inside GSM
    gsm_split = ET.SubElement(
        root, 'mxCell', id="GSM_SPLIT",
        value="<b>Phân tách Kênh (Channel Splitting)</b><br/>Tách <b>1/4 số kênh (C/4)</b> của khối Residual<br/>3/4 kênh còn lại giữ nguyên không biến đổi",
        style=styles['gsm'], vertex="1", parent="1"
    )
    add_geometry(gsm_split, x=415, y=240, width=210, height=60)

    gsm_gate = ET.SubElement(
        root, 'mxCell', id="GSM_GATE",
        value="<b>Cổng Học Trọng số (Learned Gating)</b><br/>Nhánh tích chập nhẹ học trọng số cổng <b>&alpha;</b><br/>Kiểm soát mức độ trao đổi chuyển động",
        style=styles['gsm_sub'], vertex="1", parent="1"
    )
    add_geometry(gsm_gate, x=415, y=315, width=210, height=60)

    gsm_shift = ET.SubElement(
        root, 'mxCell', id="GSM_SHIFT",
        value="<b>Dịch chuyển Thời gian Hai chiều (Temporal Shift)</b><br/>"
              "&bull; <b>Kênh Lùi (Backward):</b> Dịch chuyển sang khung hình trước <b>x<sub>t-1</sub></b> (&Delta;t = &minus;1)<br/>"
              "&bull; <b>Kênh Tiến (Forward):</b> Dịch chuyển sang khung hình sau <b>x<sub>t+1</sub></b> (&Delta;t = +1)<br/>"
              "<b>0 FLOPs bổ sung</b> &bull; Biến mạng 2D thành bộ lọc không-thời gian 3D",
        style=styles['gsm'], vertex="1", parent="1"
    )
    add_geometry(gsm_shift, x=655, y=240, width=320, height=135)

    gsm_merge = ET.SubElement(
        root, 'mxCell', id="GSM_MERGE",
        value="<b>Ghép lại Kênh (Merge)</b><br/>Hợp nhất các kênh dịch chuyển với 3/4 kênh gốc<br/>Đưa vào tích chập không gian của RegNet",
        style=styles['gsm_sub'], vertex="1", parent="1"
    )
    add_geometry(gsm_merge, x=1005, y=275, width=135, height=70)

    # No Temporal Pooling Block
    f_nopool = ET.SubElement(
        root, 'mxCell', id="F_NOPOOL",
        value="<b>Loại bỏ Hoàn toàn Temporal Pooling</b><br/>"
              "<i>Omission of Temporal Pooling</i><br/>"
              "Không gộp thời gian như phân loại video<br/>"
              "<b>Bảo toàn nguyên vẹn 100 bước thời gian</b>",
        style=styles['feature_sub'], vertex="1", parent="1"
    )
    add_geometry(f_nopool, x=1185, y=215, width=230, height=75)

    # Spatial Global Pooling Block
    f_spool = ET.SubElement(
        root, 'mxCell', id="F_SPOOL",
        value="<b>Spatial Global Average Pooling</b><br/>Gộp trung bình trên không gian ảnh (H, W)<br/>Nén mỗi frame thành 1 vector duy nhất<br/>Kích thước: <b>368-d (200MF)</b> hoặc <b>768-d (800MF)</b>",
        style=styles['feature_sub'], vertex="1", parent="1"
    )
    add_geometry(f_spool, x=1185, y=315, width=230, height=75)

    # Feature Output Hub
    f_out = ET.SubElement(
        root, 'mxCell', id="F_OUT",
        value="<b>Chuỗi Vector Đặc trưng Dày đặc (Dense Frame Features)</b><br/>"
              "Đầu ra của mô-đun F: Tensor kích thước <b>[B, 100, D]</b><br/>"
              "(D = 368 với RegNet-Y 200MF &bull; D = 768 với RegNet-Y 800MF)<br/>"
              "Mỗi vector đã chứa đựng thông tin biến động vi mô lân cận",
        style=styles['spot'], vertex="1", parent="1"
    )
    add_geometry(f_out, x=1445, y=240, width=235, height=125)

    # Connectors in F
    add_edge(root, "E_TR_1", "TR_CLIP_IN", "TR_AUG", "100 frames")
    add_edge(root, "E_TR_2", "TR_AUG", "TR_STREAM", "Augmented")
    add_edge(root, "E_TR_3", "TR_STREAM", "F_REGNET", "Nạp vào F", points=[(825, 165), (225, 165), (225, 215)])
    add_edge(root, "E_F_1", "F_REGNET", "GSM_BOX", "Residual Block")
    add_edge(root, "E_GSM_1", "GSM_SPLIT", "GSM_SHIFT", "1/4 Channels")
    add_edge(root, "E_GSM_2", "GSM_GATE", "GSM_SHIFT", "Gate weight alpha")
    add_edge(root, "E_GSM_3", "GSM_SHIFT", "GSM_MERGE", "Shifted features")
    add_edge(root, "E_F_2", "GSM_BOX", "F_NOPOOL", "Video representations")
    add_edge(root, "E_F_3", "F_NOPOOL", "F_SPOOL", "100 frames giữ nguyên")
    add_edge(root, "E_F_4", "F_SPOOL", "F_OUT", "Vector [B, 100, D]")

    # --- SUB-SWIMLANE G: TEMPORAL REASONING G & LOSS ---
    g_swim_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=24;horizontal=1;"
        "fillColor=#FAF5FF;strokeColor=#8B5CF6;strokeWidth=1.5;rounded=1;arcSize=4;"
        "fontColor=#4C1D95;fontSize=11;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    g_swim = ET.SubElement(
        root, 'mxCell', id="G_SWIM",
        value="BỘ LẬP LUẬN THỜI GIAN DÀI HẠN G &amp; GIÁM SÁT MẤT MÁT (LONG-TERM REASONING G &amp; PER-FRAME LOSS)",
        style=g_swim_style, vertex="1", parent="1"
    )
    add_geometry(g_swim, x=65, y=460, width=1630, height=335)

    # Bidirectional GRU
    g_gru = ET.SubElement(
        root, 'mxCell', id="G_BIGRU",
        value="<b>1-Layer Bidirectional Gated Recurrent Unit (Bi-GRU)</b><br/>"
              "Mô hình hóa chuỗi thời gian dài hạn &bull; Số chiều ẩn: <b>H = D</b> (368 hoặc 768)<br/>"
              "&bull; <b>Nhánh Tiến (Forward GRU):</b> Truyền ngữ cảnh từ quá khứ &rarr; hiện tại (ví dụ: giai đoạn vung vợt, lấy đà)<br/>"
              "&bull; <b>Nhánh Lùi (Backward GRU):</b> Truyền ngữ cảnh từ tương lai &rarr; hiện tại (ví dụ: bóng nảy sân, tiếp đất)<br/>"
              "<b>Đầu ra trạng thái ẩn: Tensor [B, 100, 2H]</b>",
        style=styles['gru'], vertex="1", parent="1"
    )
    add_geometry(g_gru, x=85, y=500, width=440, height=90)

    # Dense Classification Head
    g_head = ET.SubElement(
        root, 'mxCell', id="G_HEAD",
        value="<b>Tầng Phân loại Dày đặc Cấp Khung hình (Dense Frame Head)</b><br/>"
              "Tầng tuyến tính Fully Connected chiếu từ 2H &rarr; (K + 1) lớp<br/>"
              "Kích hoạt Softmax trên từng frame: <b>p&#770;<sub>t</sub> = Softmax(W &middot; h<sub>t</sub> + b)</b><br/>"
              "K Lớp sự kiện thể thao + 1 Lớp nền (Background)",
        style=styles['gru_sub'], vertex="1", parent="1"
    )
    add_geometry(g_head, x=565, y=505, width=330, height=80)

    # Per-frame Prediction Tensor
    g_pred = ET.SubElement(
        root, 'mxCell', id="G_PRED",
        value="<b>Ma trận Dự đoán Xác suất Khung hình</b><br/>Tensor xác suất: <b>y&#770; &isin; [0, 1]<sup>B &times; 100 &times; (K+1)</sup></b><br/>Mỗi khung hình có một phân phối xác suất riêng biệt",
        style=styles['spot'], vertex="1", parent="1"
    )
    add_geometry(g_pred, x=935, y=510, width=270, height=70)

    # Ground-truth Labels
    gt_label = ET.SubElement(
        root, 'mxCell', id="GT_LABEL",
        value="<b>Nhãn Thực tế One-hot (Ground-truth Labels)</b><br/>Chuỗi nhãn thực tế cho từng khung hình: <b>y<sub>t</sub> &isin; {c<sub>1</sub>..c<sub>K</sub>} &cup; {c<sub>bg</sub>}</b><br/>Cực kỳ thưa thớt: Sự kiện chỉ chiếm <b>&lt; 3%</b> tổng số khung hình",
        style=styles['input'], vertex="1", parent="1"
    )
    add_geometry(gt_label, x=935, y=605, width=270, height=70)

    # Weighted Cross-Entropy Loss
    g_loss = ET.SubElement(
        root, 'mxCell', id="G_LOSS",
        value="<b>Hàm Mất Mát Có Trọng Số Phạt (Weighted Per-frame Cross-Entropy Loss)</b><br/>"
              "<b>L = &sum;<sub>t=1..100</sub> w<sub>y<sub>t</sub></sub> &middot; CE(y&#770;<sub>t</sub>, y<sub>t</sub>)</b><br/>"
              "Đánh trọng số phạt <b>5&times;</b> cho các lớp sự kiện (Foreground Weight = 5.0)<br/>"
              "Triệt tiêu triệt để vấn đề mất cân bằng dữ liệu cực đoan giữa sự kiện và nền",
        style=styles['loss'], vertex="1", parent="1"
    )
    add_geometry(g_loss, x=1245, y=505, width=430, height=90)

    # End-to-End Optimization
    g_opt = ET.SubElement(
        root, 'mxCell', id="G_OPT",
        value="<b>Bộ Tối ưu Hóa End-to-End Toàn diện</b><br/>"
              "AdamW &bull; Tốc độ học cơ sở 10<sup>-3</sup> &bull; 3 Linear Warmup Cycles &bull; Cosine Decay<br/>"
              "Gradient truyền thẳng từ Loss qua G xuống tận các lớp tích chập của RegNet-Y trong F<br/>"
              "<b>Huấn luyện hoàn tất toàn bộ mạng trực tiếp từ pixel thô</b>",
        style=styles['feature'], vertex="1", parent="1"
    )
    add_geometry(g_opt, x=1245, y=615, width=430, height=80)

    # Model Ready Checkpoint Hub
    g_ckpt = ET.SubElement(
        root, 'mxCell', id="G_CKPT",
        value="<b>TRỌNG SỐ MÔ HÌNH HUẤN LUYỆN HOÀN CHỈNH (E2E-SPOT TRAINED WEIGHTS)</b><br/>"
              "Mô hình G &comp; F nhỏ gọn, siêu tốc, sẵn sàng đưa vào luồng suy luận toàn cục",
        style=styles['output'], vertex="1", parent="1"
    )
    add_geometry(g_ckpt, x=85, y=615, width=810, height=65)

    # Connectors in G
    add_edge(root, "E_G_1", "F_OUT", "G_BIGRU", "Chuỗi đặc trưng [B, 100, D]", points=[(1562, 375), (1562, 455), (305, 455), (305, 500)])
    add_edge(root, "E_G_2", "G_BIGRU", "G_HEAD", "Trạng thái ẩn [B, 100, 2H]")
    add_edge(root, "E_G_3", "G_HEAD", "G_PRED", "Dự đoán Softmax")
    add_edge(root, "E_G_PRED_LOSS", "G_PRED", "G_LOSS", "Xác suất dự đoán y_hat")
    add_edge(root, "E_GT_LOSS", "GT_LABEL", "G_LOSS", "Nhãn ground-truth y_t", points=[(1220, 640), (1220, 560), (1245, 560)])
    add_edge(root, "E_LOSS_OPT", "G_LOSS", "G_OPT", "Tính Gradient")
    add_edge(root, "E_OPT_BACKPROP", "G_OPT", "F_REGNET", "Lan truyền ngược End-to-End", points=[(1460, 715), (50, 715), (50, 252), (85, 252)])
    add_edge(root, "E_OPT_CKPT", "G_OPT", "G_CKPT", "Lưu Trọng số Tối ưu", points=[(1245, 655), (895, 655)])

    # ==========================================
    # SECTION B: END-TO-END INFERENCE & BENCHMARK EVALUATION
    # ==========================================
    sec_b_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=28;horizontal=1;"
        "fillColor=#F8FAFC;strokeColor=#16A34A;strokeWidth=2;rounded=1;arcSize=4;"
        "fontColor=#14532D;fontSize=12;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    sec_b = ET.SubElement(
        root, 'mxCell', id="SEC_B",
        value="PHẦN B &middot; LUỒNG THỰC NGHIỆM SUY LUẬN TOÀN CỤC &amp; ĐỐI SÁNH HIỆU NĂNG (END-TO-END INFERENCE &amp; BENCHMARKS)",
        style=sec_b_style, vertex="1", parent="1"
    )
    add_geometry(sec_b, x=40, y=830, width=1680, height=620)

    # Full Video Input
    inf_vin = ET.SubElement(
        root, 'mxCell', id="INF_VIN",
        value="<b>Untrimmed Match Video</b><br/>Video thể thao đầy đủ chưa cắt tỉa<br/>(Tennis, Skating, Soccer 90 mins)<br/>Không dùng Data Augmentation",
        style=styles['input'], vertex="1", parent="1"
    )
    add_geometry(inf_vin, x=65, y=875, width=220, height=75)

    # 50% Overlapping Sliding Window
    inf_slide = ET.SubElement(
        root, 'mxCell', id="INF_SLIDE",
        value="<b>Cửa sổ Trượt Gối đầu 50% (50% Overlapping Stride)</b><br/>"
              "Trích xuất các clip 100 khung hình liên tiếp<br/>"
              "Độ trượt: <b>50 frames</b> &bull; Mỗi frame nằm trong 2 cửa sổ kề cận<br/>"
              "Khắc phục triệt để hiện tượng sai lệch ở biên của chuỗi",
        style=styles['feature'], vertex="1", parent="1"
    )
    add_geometry(inf_slide, x=325, y=875, width=280, height=75)

    # Frozen E2E-Spot Inference Engine
    inf_engine = ET.SubElement(
        root, 'mxCell', id="INF_ENGINE",
        value="<b>Bộ Suy luận E2E-Spot Đóng băng (Frozen Inference G &comp; F)</b><br/>"
              "RegNet-Y 200MF / 800MF w/ GSM + 1-Layer Bi-GRU<br/>"
              "<b>Tốc độ siêu tốc: 0.3 ms (200MF) &bull; 0.6 ms (800MF) mỗi khung hình</b><br/>"
              "Nhanh hơn từ 10&times; đến 30&times; so với các bộ trích xuất I3D / R(2+1)D",
        style=styles['spot'], vertex="1", parent="1"
    )
    add_geometry(inf_engine, x=645, y=875, width=340, height=75)

    # Overlap-Add Averaging
    inf_avg = ET.SubElement(
        root, 'mxCell', id="INF_AVG",
        value="<b>Trung bình hóa Xác suất Giao thoa (Temporal Prediction Averaging)</b><br/>"
              "Cộng gộp và chia đôi xác suất tại các khung hình giao thoa:<br/>"
              "<b>p&#772;<sub>t</sub> = (p<sub>t</sub><sup>(clip 1)</sup> + p<sub>t</sub><sup>(clip 2)</sup>) / 2</b><br/>"
              "Tạo chuỗi xác suất liên tục, êm dịu, loại bỏ nhiễu biên",
        style=styles['spot_sub'], vertex="1", parent="1"
    )
    add_geometry(inf_avg, x=1025, y=875, width=320, height=75)

    # Fine-grained Temporal NMS
    inf_nms = ET.SubElement(
        root, 'mxCell', id="INF_NMS",
        value="<b>Triệt tiêu Cực đại Cục bộ Cực hẹp (Fine-grained Temporal NMS)</b><br/>"
              "&bull; <b>Các môn chính xác cao (Tennis, Skating, Gym):</b> Cửa sổ <b>&plusmn; 1 frame</b><br/>"
              "&bull; <b>SoccerNet-v2 (2 fps):</b> Cửa sổ <b>&plusmn; 2 frames</b><br/>"
              "Dập tắt các đỉnh lân cận, giữ lại đúng 1 khung hình tâm điểm chính xác nhất",
        style=styles['spot'], vertex="1", parent="1"
    )
    add_geometry(inf_nms, x=1385, y=875, width=310, height=75)

    # Final Output Result
    inf_out = ET.SubElement(
        root, 'mxCell', id="INF_OUT",
        value="<b>KẾT QUẢ ĐỊNH VỊ SỰ KIỆN CHÍNH XÁC ĐẾN TỪNG KHUNG HÌNH (PRECISE SPOTTING OUTPUT)</b><br/>"
              "Mốc thời gian (Timestamps) &bull; Chỉ số khung hình (Frame Index) &bull; Loại sự kiện &bull; Điểm tự tin (Confidence Scores)<br/>"
              "<b>Độ chính xác chuẩn xác: Dung sai sai số khắt khe &delta; = 1 frame (&sim; 33 mili-giây)</b>",
        style=styles['output'], vertex="1", parent="1"
    )
    add_geometry(inf_out, x=65, y=980, width=1630, height=55)

    # Connectors in Inference Pipeline
    add_edge(root, "E_INF_1", "INF_VIN", "INF_SLIDE", "Video stream")
    add_edge(root, "E_INF_2", "INF_SLIDE", "INF_ENGINE", "Overlapping Clips")
    add_edge(root, "E_INF_3", "INF_ENGINE", "INF_AVG", "Per-frame Scores")
    add_edge(root, "E_INF_4", "INF_AVG", "INF_NMS", "Smoothed Sequence")
    add_edge(root, "E_INF_5", "INF_NMS", "INF_OUT", "Peak Frames", points=[(1540, 955), (1540, 970), (880, 970), (880, 980)])
    add_edge(root, "E_CKPT_INF", "G_CKPT", "INF_ENGINE", "Nạp Trọng số Huấn luyện", points=[(490, 690), (490, 815), (815, 815), (815, 875)])

    # Benchmark Cards Sub-grid
    bm_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=22;horizontal=1;"
        "fillColor=#F1F5F9;strokeColor=#475569;strokeWidth=1.5;rounded=1;arcSize=4;"
        "fontColor=#0F172A;fontSize=11;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    bm_box = ET.SubElement(
        root, 'mxCell', id="BM_BOX",
        value="BẢNG ĐỐI SÁNH THỰC NGHIỆM VƯỢT TRỘI TRÊN 5 TẬP DỮ LIỆU THỂ THAO (EMPIRICAL SOTA BENCHMARKS)",
        style=bm_style, vertex="1", parent="1"
    )
    add_geometry(bm_box, x=65, y=1055, width=1630, height=375)

    # Card 1: Tennis
    c_tennis = ET.SubElement(
        root, 'mxCell', id="C_TENNIS",
        value="<b>TENNIS (Vid2Player Dataset)</b><br/>"
              "&bull; Sự kiện: Vợt chạm bóng khi giao bóng, đánh bóng, bóng nảy sân<br/>"
              "&bull; Baseline tốt nhất (TSP + ASFormer): 89.8% mAP<br/>"
              "&bull; <b>E2E-Spot 200MF (RGB): 96.1% mAP (@ &delta; = 1 frame)</b><br/>"
              "&bull; <b>E2E-Spot 800MF (2-stream): 96.9% mAP (@ &delta; = 1 frame)</b><br/>"
              "<i>Vượt trội baseline +7.1% mAP ở dung sai khắt khe nhất</i>",
        style=styles['card'], vertex="1", parent="1"
    )
    add_geometry(c_tennis, x=85, y=1090, width=370, height=140)

    # Card 2: Figure Skating
    c_skate = ET.SubElement(
        root, 'mxCell', id="C_SKATE",
        value="<b>FIGURE SKATING (Trượt băng nghệ thuật)</b><br/>"
              "&bull; Sự kiện: Thời điểm bật nhảy (Take-off) và Tiếp đất (Landing)<br/>"
              "&bull; Baseline I3D (K400): 41.8% mAP &bull; TSP fine-tuned: 68.4% mAP<br/>"
              "&bull; <b>E2E-Spot 200MF: 81.0% (Comp) &bull; 85.1% (Perf) (@ &delta; = 1)</b><br/>"
              "&bull; <b>E2E-Spot 800MF: 83.4% (Comp) &bull; 83.3% (Perf) (@ &delta; = 1)</b><br/>"
              "<i>Ngang ngửa với đặc trưng theo dõi tư thế người 2D-VPD (83.5%) mà không cần tri thức miền</i>",
        style=styles['card'], vertex="1", parent="1"
    )
    add_geometry(c_skate, x=485, y=1090, width=380, height=140)

    # Card 3: FineGym & FineDiving
    c_gym = ET.SubElement(
        root, 'mxCell', id="C_GYM",
        value="<b>FINEGYM &amp; FINEDIVING (Gymnastics &amp; Diving)</b><br/>"
              "&bull; FineDiving: Chuyển bước xoay vòng, gập người, tiếp nước<br/>"
              "&bull; FineGym: 32 lớp ranh giới hành động thể dục dụng cụ<br/>"
              "&bull; FineDiving: <b>68.4% mAP (@ &delta; = 1)</b> (Vượt TSP 57.7% mAP)<br/>"
              "&bull; FineGym-Start: <b>65.3% mAP (@ &delta; = 1)</b> (Vượt TSP 53.9% mAP)<br/>"
              "<i>Chứng minh tính tổng quát hóa cao trên nhiều thể loại thể thao</i>",
        style=styles['card'], vertex="1", parent="1"
    )
    add_geometry(c_gym, x=895, y=1090, width=380, height=140)

    # Card 4: SoccerNet-v2 Action Spotting
    c_soccer = ET.SubElement(
        root, 'mxCell', id="C_SOCCER",
        value="<b>SOCCERNET-V2 ACTION SPOTTING (Bóng đá 90 phút)</b><br/>"
              "&bull; 17 Lớp sự kiện bóng đá trên 550 trận đấu truyền hình LQ<br/>"
              "&bull; Baidu Winner 2021 (Zhou et al.): 49.56% Average-mAP (Tight 1&ndash;5s)<br/>"
              "&bull; <b>E2E-Spot 800MF: 66.01% Average-mAP (Tight 1&ndash;5s) (+16.45%)</b><br/>"
              "&bull; <b>Challenge 2022: Á quân (66.73%) &bull; Top-1 ở sự kiện hiển thị (74.84%)</b><br/>"
              "<i>Mô hình End-to-End đơn lẻ vượt qua các hệ thống tổ hợp 5&ndash;6 backbone phức tạp</i>",
        style=styles['spot'], vertex="1", parent="1"
    )
    add_geometry(c_soccer, x=1305, y=1090, width=370, height=140)

    # Bottom Architectural Insights Note
    bm_summary = ET.SubElement(
        root, 'mxCell', id="BM_SUMMARY",
        value="<b>CÁC KẾT LUẬN KIẾN TRÚC then chốt TỪ BÀI BÁO (KEY ARCHITECTURAL TAKEAWAYS)</b><br/>"
              "1. <b>Chất lượng đặc trưng cấp khung hình quyết định thành bại:</b> Học End-to-End trực tiếp từ pixel giải quyết hiện tượng mất mát thông tin của phương pháp 2 giai đoạn.<br/>"
              "2. <b>GSM mang lại khả năng nắm bắt không-thời gian với 0 FLOPs:</b> Việc dịch chuyển 1/4 kênh biến 2D CNN thành mạng 3D hiệu năng cao mà không làm bùng nổ bộ nhớ GPU.<br/>"
              "3. <b>Mô hình đuôi đơn giản (1-Layer Bi-GRU) là tối ưu nhất:</b> Khi đặc trưng thị giác từ F đã được huấn luyện trúng đích, các mô hình chuỗi phức tạp (MS-TCN, ASFormer) không đem lại thêm lợi ích.",
        style=styles['feature_sub'], vertex="1", parent="1"
    )
    add_geometry(bm_summary, x=85, y=1255, width=1590, height=155)

    return mxfile


def main():
    target_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(target_dir, "e2espot.drawio")

    mxfile = build_diagram()
    xml_str = ET.tostring(mxfile, encoding='utf-8')
    dom = minidom.parseString(xml_str)
    pretty_xml = dom.toprettyxml(indent="  ", encoding="utf-8")

    with open(out_path, "wb") as f:
        f.write(pretty_xml)

    print(f"Successfully generated {out_path} ({os.path.getsize(out_path)} bytes)")


if __name__ == "__main__":
    main()
