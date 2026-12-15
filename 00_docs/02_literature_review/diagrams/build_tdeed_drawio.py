"""
build_tdeed_drawio.py

Generates tdeed.drawio accurately representing the T-DEED architecture
(paper 2404.05392v2, CVPRW 2024 SOTA in Precise Event Spotting).

Strictly follows:
  1. 2304.md conceptual style: Clean architectural terminology, NO raw code lines,
     focused vocabulary, explicit functional blocks, seamless orthogonal connectors.
  2. Clear division into:
     - SECTION A: END-TO-END ARCHITECTURE & TRAINING PIPELINE (QUY TRÌNH HUẤN LUYỆN ĐA QUY MÔ THỜI GIAN)
     - SECTION B: END-TO-END INFERENCE & SOTA BENCHMARKS (LUỒNG THỰC NGHIỆM SUY LUẬN & ĐỐI SÁNH HIỆU NĂNG)
  3. Visual color harmony matching 2304.drawio, oppo.drawio, deltalab.drawio, baidu.drawio, and e2espot.drawio.
"""

import os
import xml.etree.ElementTree as ET
from xml.dom import minidom


def create_drawio_xml(diagram_name="T-DEED Architecture (CVPRW 2024 SOTA)", width=1760, height=1520):
    mxfile = ET.Element('mxfile', host="65bd71144e")
    diagram = ET.SubElement(mxfile, 'diagram', id="diagram_tdeed", name=diagram_name)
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
        'sgp': base_style + "fillColor=#DCFCE7;strokeColor=#16A34A;fontColor=#14532D;strokeWidth=1.5;",
        'sgp_sub': base_style + "fillColor=#F0FDF4;strokeColor=#22C55E;fontColor=#15803D;strokeWidth=1.2;",
        'mixer': base_style + "fillColor=#EDE9FE;strokeColor=#8B5CF6;fontColor=#4C1D95;strokeWidth=1.5;",
        'mixer_sub': base_style + "fillColor=#FAF5FF;strokeColor=#A855F7;fontColor=#581C87;strokeWidth=1.2;",
        'skip': base_style + "fillColor=#FEF3C7;strokeColor=#D97706;fontColor=#78350F;strokeWidth=1.5;fontStyle=1;",
        'loss': base_style + "fillColor=#FFE4E6;strokeColor=#E11D48;fontColor=#881337;strokeWidth=1.5;fontStyle=1;",
        'output': base_style + "fillColor=#FEF9C3;strokeColor=#CA8A04;fontColor=#713F12;strokeWidth=2;fontStyle=1;fontSize=12;",
        'card': base_style + "fillColor=#F1F5F9;strokeColor=#94A3B8;fontColor=#334155;strokeWidth=1.2;"
    }

    # ==========================================
    # MAIN HEADER TITLE
    # ==========================================
    title_cell = ET.SubElement(
        root, 'mxCell', id="TITLE",
        value="<b>T-DEED: Temporal-Discriminability Enhancer Encoder-Decoder Architecture</b><br/>"
              "<font style='font-size:11px;font-weight:normal;color:#475569;'>Universitat de Barcelona, CVC &amp; Aalborg University (CVPRW 2024 SOTA) &middot; "
              "Precise Event Spotting (PES) via Multi-Scale Temporal U-Net, Scalable-Granularity Perception (SGP) &amp; SGP-Mixer Skip Fusion</font>",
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
        value="PHẦN A &middot; KIẾN TRÚC MÔ HÌNH U-NET THỜI GIAN &amp; QUY TRÌNH HUẤN LUYỆN END-TO-END (END-TO-END TRAINING PIPELINE)",
        style=sec_a_style, vertex="1", parent="1"
    )
    add_geometry(sec_a, x=40, y=55, width=1680, height=785)

    # Top Inputs & Feature Extractor F
    tr_clip = ET.SubElement(
        root, 'mxCell', id="TR_CLIP_IN",
        value="<b>RGB Video Clip (Huấn luyện)</b><br/>L = 100 khung hình liên tiếp &middot; Tần số 25&ndash;30 fps<br/>Kích thước tensor: <b>[B, 100, 3, 224, 224]</b>",
        style=styles['input'], vertex="1", parent="1"
    )
    add_geometry(tr_clip, x=65, y=95, width=240, height=65)

    tr_aug = ET.SubElement(
        root, 'mxCell', id="TR_AUG",
        value="<b>Bộ Tăng cường Dữ liệu (Augmentation)</b><br/>Crop ngang ngẫu nhiên &bull; Color Jitter &bull; Blur<br/>Trộn mẫu Mixup (&alpha; = &beta; = 0.2)",
        style=styles['input'], vertex="1", parent="1"
    )
    add_geometry(tr_aug, x=330, y=95, width=260, height=65)

    # Feature Extractor F Box
    f_box_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=22;horizontal=1;"
        "fillColor=#EFF6FF;strokeColor=#2563EB;strokeWidth=1.5;rounded=1;arcSize=4;"
        "fontColor=#1E3A8A;fontSize=11;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    f_box = ET.SubElement(
        root, 'mxCell', id="F_BOX",
        value="BỘ TRÍCH XUẤT ĐẶC TRƯNG KHÔNG-THỜI GIAN CỤC BỘ F (REGNET-Y + GATE-SHIFT-FUSE &bull; GSF)",
        style=f_box_style, vertex="1", parent="1"
    )
    add_geometry(f_box, x=615, y=90, width=740, height=75)

    f_regnet = ET.SubElement(
        root, 'mxCell', id="F_REGNET",
        value="<b>2D RegNet-Y</b><br/>200MF (d=368)<br/>800MF (d=768)",
        style=styles['feature'], vertex="1", parent="1"
    )
    add_geometry(f_regnet, x=630, y=118, width=125, height=40)

    f_gsf = ET.SubElement(
        root, 'mxCell', id="F_GSF",
        value="<b>Gate-Shift-Fuse (GSF)</b><br/>Áp dụng ở nửa sau backbone (Latter Half) &bull; Dịch chuyển &amp; Hợp nhất",
        style=styles['feature_sub'], vertex="1", parent="1"
    )
    add_geometry(f_gsf, x=770, y=118, width=380, height=40)

    f_spool = ET.SubElement(
        root, 'mxCell', id="F_SPOOL",
        value="<b>Spatial Pooling</b><br/>Nén H, W &rarr; 1&times;1",
        style=styles['feature_sub'], vertex="1", parent="1"
    )
    add_geometry(f_spool, x=1165, y=118, width=175, height=40)

    # Initial Tokens Hub
    f_tokens = ET.SubElement(
        root, 'mxCell', id="F_TOKENS",
        value="<b>Tokens Cấp Khung hình Ban đầu</b><br/>Tensor: <b>X &isin; R<sup>B &times; 100 &times; d</sup></b><br/>Độ phân giải gốc: L = 100 frames",
        style=styles['feature'], vertex="1", parent="1"
    )
    add_geometry(f_tokens, x=1380, y=95, width=210, height=65)

    f_pos = ET.SubElement(
        root, 'mxCell', id="F_POS",
        value="<b>Learnable Temporal Positional Encoding</b><br/>Bổ sung vector tọa độ vị trí học được vào từng token",
        style=styles['feature_sub'], vertex="1", parent="1"
    )
    add_geometry(f_pos, x=1605, y=95, width=100, height=65)

    # Connectors for F
    add_edge(root, "E_TR_1", "TR_CLIP_IN", "TR_AUG", "100 frames")
    add_edge(root, "E_TR_2", "TR_AUG", "F_REGNET", "Nạp vào F")
    add_edge(root, "E_F_1", "F_REGNET", "F_GSF", "Chuyển giao")
    add_edge(root, "E_F_2", "F_GSF", "F_SPOOL", "Feature maps")
    add_edge(root, "E_F_3", "F_SPOOL", "F_TOKENS", "Tokens 100 frames")
    add_edge(root, "E_F_4", "F_TOKENS", "F_POS", "+ Pos Emb")

    # --- MAIN U-NET TEMPORAL ENCODER-DECODER ---
    unet_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=24;horizontal=1;"
        "fillColor=#F0FDF4;strokeColor=#16A34A;strokeWidth=1.5;rounded=1;arcSize=4;"
        "fontColor=#14532D;fontSize=11;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    unet_box = ET.SubElement(
        root, 'mxCell', id="UNET_BOX",
        value="BỘ MÃ HÓA - GIẢI MÃ TĂNG CƯỜNG TÍNH PHÂN BIỆT THỜI GIAN (TEMPORALLY DISCRIMINANT ENCODER-DECODER)",
        style=unet_style, vertex="1", parent="1"
    )
    add_geometry(unet_box, x=65, y=180, width=1630, height=395)

    # --- LEFT: ENCODER (Multi-scale Context) ---
    enc_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=20;horizontal=1;"
        "fillColor=#DCFCE7;strokeColor=#16A34A;strokeWidth=1.2;rounded=1;arcSize=4;"
        "fontColor=#14532D;fontSize=10;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    enc_box = ET.SubElement(root, 'mxCell', id="ENC_BOX", value="BỘ MÃ HÓA ĐA QUY MÔ THỜI GIAN (ENCODER &bull; B BLOCKS)", style=enc_style, vertex="1", parent="1")
    add_geometry(enc_box, x=85, y=215, width=420, height=345)

    # Encoder Block 1
    enc_sgp1 = ET.SubElement(
        root, 'mxCell', id="ENC_SGP1",
        value="<b>Tầng SGP Mã hóa 1 (SGP Layer 1)</b><br/>Tăng tính phân biệt token &bull; Triệt tiêu Rank-Loss<br/>Tensor: <b>[B, 100, d]</b>",
        style=styles['sgp'], vertex="1", parent="1"
    )
    add_geometry(enc_sgp1, x=105, y=245, width=380, height=50)

    enc_pool1 = ET.SubElement(
        root, 'mxCell', id="ENC_POOL1",
        value="<b>Temporal Max-Pooling (k = 2)</b><br/>Nén 1/2 chiều dài thời gian &rarr; Mở rộng tầm nhìn ngữ cảnh: <b>L = 50 frames</b>",
        style=styles['sgp_sub'], vertex="1", parent="1"
    )
    add_geometry(enc_pool1, x=105, y=305, width=380, height=45)

    # Encoder Block 2
    enc_sgp2 = ET.SubElement(
        root, 'mxCell', id="ENC_SGP2",
        value="<b>Tầng SGP Mã hóa 2 (SGP Layer 2)</b><br/>Mô hình hóa ngữ cảnh thời gian quy mô rộng hơn<br/>Tensor: <b>[B, 50, d]</b>",
        style=styles['sgp'], vertex="1", parent="1"
    )
    add_geometry(enc_sgp2, x=105, y=365, width=380, height=50)

    enc_pool2 = ET.SubElement(
        root, 'mxCell', id="ENC_POOL2",
        value="<b>Temporal Max-Pooling (k = 2)</b><br/>Nén tiếp 1/2 chiều thời gian: <b>L = 25 frames</b>",
        style=styles['sgp_sub'], vertex="1", parent="1"
    )
    add_geometry(enc_pool2, x=105, y=425, width=380, height=45)

    # Bottleneck Neck
    neck_sgp = ET.SubElement(
        root, 'mxCell', id="NECK_SGP",
        value="<b>Tầng Cổ Chai (Bottleneck Neck SGP Layer)</b><br/>Mô hình hóa tương tác toàn cục tại quy mô thời gian sâu nhất<br/>Tensor: <b>[B, 25, d]</b>",
        style=styles['sgp'], vertex="1", parent="1"
    )
    add_geometry(neck_sgp, x=105, y=485, width=380, height=55)

    # --- MIDDLE: ANATOMY OF SGP & SGP-MIXER ---
    anat_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=20;horizontal=1;"
        "fillColor=#FAF5FF;strokeColor=#A855F7;strokeWidth=1.2;rounded=1;arcSize=4;"
        "fontColor=#581C87;fontSize=10;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    anat_box = ET.SubElement(root, 'mxCell', id="ANAT_BOX", value="GIẢI PHẪU NGUYÊN LÝ CỐT LÕI: TẦNG SGP &amp; TẦNG ĐỘT PHÁ SGP-MIXER", style=anat_style, vertex="1", parent="1")
    add_geometry(anat_box, x=530, y=215, width=640, height=345)

    # Anatomy SGP Module
    sgp_mod_title = ET.SubElement(
        root, 'mxCell', id="SGP_MOD_TITLE",
        value="<b>1. Khối SGP Module (Scalable-Granularity Perception) &bull; Khử Rank-Loss</b><br/>"
              "&bull; <b>Instant-level Branch:</b> Đo khoảng cách từng token tới token trung bình chuỗi &rarr; Tăng độ cách biệt cosine<br/>"
              "&bull; <b>Window-level Branch:</b> Tích chập 1D với nhiều độ rộng nhân (Receptive Fields) nắm bắt vi mô động tác<br/>"
              "&bull; <b>Group Normalization + Layer Normalization + FFN:</b> Tối ưu hóa cực nhanh, triệt tiêu suy giảm rank",
        style=styles['sgp_sub'], vertex="1", parent="1"
    )
    add_geometry(sgp_mod_title, x=545, y=245, width=610, height=75)

    # Anatomy SGP-Mixer Module
    mixer_mod_title = ET.SubElement(
        root, 'mxCell', id="MIXER_MOD_TITLE",
        value="<b>2. Khối SGP-Mixer Module &bull; Hợp nhất Đột phá trên Skip Connections</b><br/>"
              "Tiếp nhận 2 nguồn: Đặc trưng tầng trước <b>z &isin; R<sup>L/k<sup>j</sup> &times; d</sup></b> và từ Skip Connection <b>x &isin; R<sup>L/k<sup>j-1</sup> &times; d</sup></b><br/>"
              "&bull; <b>Linear Interpolation:</b> Nội suy nâng gấp đôi độ phân giải thời gian của z: L/k<sup>j</sup> &rarr; L/k<sup>j-1</sup><br/>"
              "&bull; <b>Dual Instant Branches:</b> Khử trùng lặp giữa các token lân cận vừa sinh ra từ nội suy tuyến tính<br/>"
              "&bull; <b>Dual Window Branches with Cross-Gating:</b> Luồng đặc trưng này đóng vai trò cổng gating kiểm soát luồng kia<br/>"
              "&bull; <b>Concatenation &amp; Linear Projection:</b> Nối kênh và chiếu tuyến tính (Đánh bại phép cộng sum truyền thống)",
        style=styles['mixer_sub'], vertex="1", parent="1"
    )
    add_geometry(mixer_mod_title, x=545, y=330, width=610, height=125)

    mixer_adv_note = ET.SubElement(
        root, 'mxCell', id="MIXER_ADV_NOTE",
        value="<b>Tại sao U-Net SGP-Mixer đánh bại Feature Pyramid của TriDet / ActionFormer?</b><br/>"
              "Trong bài toán PES khắt khe (&delta; = 1 frame), dự đoán ở tầng kim tự tháp thấp làm mất độ chính xác mốc thời gian. "
              "T-DEED nén thời gian để học ngữ cảnh nhưng <b>phục hồi 100% độ phân giải ban đầu (L=100)</b> trước khi đưa vào đầu dự đoán!",
        style=styles['skip'], vertex="1", parent="1"
    )
    add_geometry(mixer_adv_note, x=545, y=465, width=610, height=75)

    # --- RIGHT: DECODER (Resolution Restoration) ---
    dec_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=20;horizontal=1;"
        "fillColor=#EDE9FE;strokeColor=#8B5CF6;strokeWidth=1.2;rounded=1;arcSize=4;"
        "fontColor=#4C1D95;fontSize=10;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    dec_box = ET.SubElement(root, 'mxCell', id="DEC_BOX", value="BỘ GIẢI MÃ PHỤC HỒI ĐỘ PHÂN GIẢI (DECODER &bull; B BLOCKS)", style=dec_style, vertex="1", parent="1")
    add_geometry(dec_box, x=1190, y=215, width=485, height=345)

    # Decoder Block 1
    dec_mix1 = ET.SubElement(
        root, 'mxCell', id="DEC_MIX1",
        value="<b>Tầng SGP-Mixer Giải mã 1 (SGP-Mixer Layer 1)</b><br/>"
              "Nội suy thời gian: <b>25 &rarr; 50 frames</b><br/>"
              "Hợp nhất với Skip Connection từ Encoder Layer 2 (50 frames)<br/>"
              "Tensor đầu ra: <b>[B, 50, d]</b>",
        style=styles['mixer'], vertex="1", parent="1"
    )
    add_geometry(dec_mix1, x=1210, y=275, width=445, height=75)

    # Decoder Block 2
    dec_mix2 = ET.SubElement(
        root, 'mxCell', id="DEC_MIX2",
        value="<b>Tầng SGP-Mixer Giải mã 2 (SGP-Mixer Layer 2)</b><br/>"
              "Nội suy thời gian: <b>50 &rarr; 100 frames</b><br/>"
              "Hợp nhất với Skip Connection từ Tokens gốc (100 frames)<br/>"
              "Tensor đầu ra: <b>[B, 100, d]</b>",
        style=styles['mixer'], vertex="1", parent="1"
    )
    add_geometry(dec_mix2, x=1210, y=385, width=445, height=75)

    dec_out = ET.SubElement(
        root, 'mxCell', id="DEC_OUT",
        value="<b>Tokens Phục hồi Nguyên vẹn Độ phân giải Cao</b><br/>Tensor: <b>Z &isin; R<sup>B &times; 100 &times; d</sup></b> &bull; Đầy đủ 100 frames độc lập, giàu tính phân biệt",
        style=styles['output'], vertex="1", parent="1"
    )
    add_geometry(dec_out, x=1210, y=485, width=445, height=55)

    # Connectors inside U-Net
    add_edge(root, "E_ENC_IN", "F_POS", "ENC_SGP1", "Tokens gốc L=100", points=[(1655, 170), (295, 170), (295, 245)])
    add_edge(root, "E_ENC_1", "ENC_SGP1", "ENC_POOL1", "100 frames")
    add_edge(root, "E_ENC_2", "ENC_POOL1", "ENC_SGP2", "Nén 50 frames")
    add_edge(root, "E_ENC_3", "ENC_SGP2", "ENC_POOL2", "50 frames")
    add_edge(root, "E_ENC_4", "ENC_POOL2", "NECK_SGP", "Nén 25 frames")
    add_edge(root, "E_NECK_DEC", "NECK_SGP", "DEC_MIX1", "Truyền lên Decoder", points=[(295, 550), (1432, 550), (1432, 350)])
    add_edge(root, "E_DEC_1", "DEC_MIX1", "DEC_MIX2", "50 frames đã nội suy")
    add_edge(root, "E_DEC_2", "DEC_MIX2", "DEC_OUT", "100 frames phục hồi hoàn chỉnh")

    # SKIP CONNECTIONS (HIGHLIGHT!)
    skip_style1 = (
        "edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;jettySize=auto;"
        "html=1;strokeColor=#D97706;strokeWidth=2.2;dashed=1;dashPattern=5 3;"
        "fontFamily=Segoe UI;fontSize=10;fontStyle=1;fontColor=#D97706;labelBackgroundColor=#FFFBEB;"
    )
    add_edge(
        root, "E_SKIP_1", "ENC_SGP2", "DEC_MIX1",
        label="Skip Connection 1 (50 frames)",
        style=skip_style1,
        points=[(485, 390), (515, 390), (515, 300), (1210, 300)]
    )
    add_edge(
        root, "E_SKIP_2", "ENC_SGP1", "DEC_MIX2",
        label="Skip Connection 2 (100 frames)",
        style=skip_style1,
        points=[(485, 270), (505, 270), (505, 410), (1210, 410)]
    )

    # --- BOTTOM OF SEC A: DUAL PREDICTION HEAD & LOSS ---
    pred_box_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=22;horizontal=1;"
        "fillColor=#FFF1F2;strokeColor=#E11D48;strokeWidth=1.5;rounded=1;arcSize=4;"
        "fontColor=#881337;fontSize=11;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    pred_box = ET.SubElement(root, 'mxCell', id="PRED_BOX", value="ĐẦU DỰ ĐOÁN KÉP &amp; HÀM MẤT MÁT KẾT HỢP (DUAL PREDICTION HEAD &amp; JOINT TRAINING LOSS)", style=pred_box_style, vertex="1", parent="1")
    add_geometry(pred_box, x=65, y=590, width=1630, height=230)

    # Head 1: Classification Head
    head_cls = ET.SubElement(
        root, 'mxCell', id="HEAD_CLS",
        value="<b>Đầu Phân loại Sự kiện (Classification Head)</b><br/>"
              "Lớp tuyến tính Linear(d &rarr; C + 1) + Kích hoạt Softmax<br/>"
              "Dự đoán xác suất sự kiện tại mỗi frame: <b>y&#770;<sup>c</sup> &isin; [0, 1]<sup>B &times; 100 &times; (C+1)</sup></b><br/>"
              "Bán kính phát hiện sự kiện tích cực: <b>r<sub>E</sub> &isin; {1, 2} khung hình</b>",
        style=styles['sgp'], vertex="1", parent="1"
    )
    add_geometry(head_cls, x=85, y=625, width=440, height=75)

    # Head 2: Displacement Head
    head_disp = ET.SubElement(
        root, 'mxCell', id="HEAD_DISP",
        value="<b>Đầu Hồi quy Độ lệch Thời gian (Displacement Head)</b><br/>"
              "Lớp tuyến tính Linear(d &rarr; 1) dự đoán độ lệch: <b>y&#770;<sup>d</sup> &isin; R<sup>B &times; 100 &times; 1</sup></b><br/>"
              "Chỉ ra chính xác khoảng cách từ khung hình hiện tại tới mốc sự kiện thực tế<br/>"
              "<i>Loại bỏ hoàn toàn sự thô ráp của kỹ thuật gán nhãn giãn nở (Label Dilation)</i>",
        style=styles['mixer'], vertex="1", parent="1"
    )
    add_geometry(head_disp, x=555, y=625, width=440, height=75)

    # Joint Loss Function
    loss_joint = ET.SubElement(
        root, 'mxCell', id="LOSS_JOINT",
        value="<b>Hàm Mất Mát Kết Hợp Toàn Phần (Joint Multi-Task Loss)</b><br/>"
              "<b>L = L<sub>c</sub> + L<sub>d</sub> = (1/L) &sum; [ CE<sub>w</sub>(y<sub>l</sub><sup>c</sup>, y&#770;<sub>l</sub><sup>c</sup>) + MSE(y<sub>l</sub><sup>d</sup>, y&#770;<sub>l</sub><sup>d</sup>) ]</b><br/>"
              "&bull; <b>L<sub>c</sub> (Phân loại):</b> Cross-Entropy đánh trọng số phạt <b>w = 5.0</b> cho các lớp sự kiện (Foreground)<br/>"
              "&bull; <b>L<sub>d</sub> (Độ lệch):</b> Sai số toàn phương trung bình Mean Squared Error (tính trong bán kính r<sub>E</sub>)",
        style=styles['loss'], vertex="1", parent="1"
    )
    add_geometry(loss_joint, x=1025, y=625, width=645, height=75)

    # Optimization & Checkpoint
    train_opt = ET.SubElement(
        root, 'mxCell', id="TRAIN_OPT",
        value="<b>Bộ Tối ưu Hóa End-to-End Toàn diện</b><br/>"
              "AdamW &bull; lr = 8&times;10<sup>-4</sup> &bull; 3 Linear Warmup Epochs &bull; Cosine Decay &bull; 50 Epochs<br/>"
              "Lan truyền gradient đồng thời qua cả 2 đầu dự đoán về U-Net và RegNet-Y",
        style=styles['card'], vertex="1", parent="1"
    )
    add_geometry(train_opt, x=85, y=720, width=910, height=80)

    model_ckpt = ET.SubElement(
        root, 'mxCell', id="MODEL_CKPT",
        value="<b>TRỌNG SỐ MÔ HÌNH T-DEED TỐI ƯU HOÀN CHỈNH (OPTIMAL MODEL WEIGHTS)</b><br/>"
              "Mô hình lưu trữ đầy đủ khả năng biểu diễn không-thời gian đa quy mô, sẵn sàng suy luận",
        style=styles['output'], vertex="1", parent="1"
    )
    add_geometry(model_ckpt, x=1025, y=720, width=645, height=80)

    # Connectors for Heads & Loss
    add_edge(root, "E_HEAD_1", "DEC_OUT", "HEAD_CLS", "Tokens Z", points=[(1432, 540), (1432, 575), (305, 575), (305, 625)])
    add_edge(root, "E_HEAD_2", "DEC_OUT", "HEAD_DISP", "Tokens Z", points=[(1432, 540), (1432, 575), (775, 575), (775, 625)])
    add_edge(root, "E_LOSS_1", "HEAD_CLS", "LOSS_JOINT", "Xác suất y_hat^c", points=[(525, 662), (1025, 662)])
    add_edge(root, "E_LOSS_2", "HEAD_DISP", "LOSS_JOINT", "Độ lệch y_hat^d", points=[(995, 662), (1025, 662)])
    add_edge(root, "E_OPT_1", "LOSS_JOINT", "TRAIN_OPT", "Cập nhật Gradient", points=[(1347, 700), (1347, 760), (995, 760)])
    add_edge(root, "E_OPT_2", "TRAIN_OPT", "MODEL_CKPT", "Lưu Checkpoint")

    # ==========================================
    # SECTION B: END-TO-END INFERENCE & SOTA BENCHMARKS
    # ==========================================
    sec_b_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=28;horizontal=1;"
        "fillColor=#F8FAFC;strokeColor=#16A34A;strokeWidth=2;rounded=1;arcSize=4;"
        "fontColor=#14532D;fontSize=12;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    sec_b = ET.SubElement(
        root, 'mxCell', id="SEC_B",
        value="PHẦN B &middot; LUỒNG THỰC NGHIỆM SUY LUẬN TOÀN CỤC &amp; ĐỐI SÁNH HIỆU NĂNG SOTA (END-TO-END INFERENCE &amp; SOTA BENCHMARKS)",
        style=sec_b_style, vertex="1", parent="1"
    )
    add_geometry(sec_b, x=40, y=860, width=1680, height=635)

    # Inference Flow
    inf_vin = ET.SubElement(
        root, 'mxCell', id="INF_VIN",
        value="<b>Untrimmed Match Video</b><br/>Video thể thao đầy đủ chưa cắt tỉa<br/>(Figure Skating, FineDiving, Gym)<br/>Không dùng Data Augmentation",
        style=styles['input'], vertex="1", parent="1"
    )
    add_geometry(inf_vin, x=65, y=905, width=220, height=75)

    inf_slide = ET.SubElement(
        root, 'mxCell', id="INF_SLIDE",
        value="<b>Cửa sổ Trượt Gối đầu 50% (50% Overlapping Stride)</b><br/>"
              "Trích xuất các clip L = 100 khung hình liên tiếp<br/>"
              "Độ trượt: <b>50 frames</b> &bull; Mỗi frame xuất hiện trong 2 clip kề cận<br/>"
              "Loại bỏ hiện tượng suy giảm độ chính xác ở vùng biên",
        style=styles['feature'], vertex="1", parent="1"
    )
    add_geometry(inf_slide, x=325, y=905, width=280, height=75)

    inf_engine = ET.SubElement(
        root, 'mxCell', id="INF_ENGINE",
        value="<b>Bộ Suy luận T-DEED Đóng băng (Frozen T-DEED Engine)</b><br/>"
              "RegNet-Y w/ GSF + U-Net Encoder-Decoder (SGP-Mixer)<br/>"
              "Đồng thời sinh ra: <b>Xác suất p&#770;<sub>t</sub>(c)</b> và <b>Độ lệch d&#770;<sub>t</sub></b> cho mỗi frame",
        style=styles['mixer'], vertex="1", parent="1"
    )
    add_geometry(inf_engine, x=645, y=905, width=320, height=75)

    inf_avg = ET.SubElement(
        root, 'mxCell', id="INF_AVG",
        value="<b>Trung bình hóa Xác suất Giao thoa (Prediction Averaging)</b><br/>"
              "Cộng gộp và chia đôi xác suất tại các khung hình giao thoa:<br/>"
              "<b>p&#772;<sub>t</sub> = (p<sub>t</sub><sup>(clip 1)</sup> + p<sub>t</sub><sup>(clip 2)</sup>) / 2</b>",
        style=styles['sgp_sub'], vertex="1", parent="1"
    )
    add_geometry(inf_avg, x=1005, y=905, width=280, height=75)

    inf_refine = ET.SubElement(
        root, 'mxCell', id="INF_REFINE",
        value="<b>Tinh chỉnh Mốc Sự kiện (Displacement Refinement)</b><br/>"
              "Hiệu chỉnh tọa độ thời gian chính xác:<br/>"
              "<b>t<sup>*</sup> = t + d&#770;<sub>t</sub></b> &bull; Đưa mốc về đúng khung hình tâm điểm",
        style=styles['skip'], vertex="1", parent="1"
    )
    add_geometry(inf_refine, x=1325, y=905, width=240, height=75)

    inf_snms = ET.SubElement(
        root, 'mxCell', id="INF_SNMS",
        value="<b>Soft Non-Maximum Suppression (Soft-NMS)</b><br/>"
              "Làm suy giảm điểm số theo hàm Gauss (Gaussian Decay) trong cửa sổ <b>3 frames</b><br/>"
              "<b>Vượt trội Hard NMS +3.88% mAP</b> trên Figure Skating &bull; Giữ lại sự kiện sát kề",
        style=styles['sgp'], vertex="1", parent="1"
    )
    add_geometry(inf_snms, x=1605, y=905, width=95, height=75)

    inf_out = ET.SubElement(
        root, 'mxCell', id="INF_OUT",
        value="<b>KẾT QUẢ ĐỊNH VỊ SỰ KIỆN CHÍNH XÁC TUYỆT ĐỐI (PRECISE SPOTTING FINAL PREDICTIONS)</b><br/>"
              "Mốc thời gian (Timestamps) &bull; Chỉ số khung hình chuẩn xác (Frame Index) &bull; Tên loại sự kiện &bull; Điểm tự tin (Confidence Scores)<br/>"
              "<b>Thiết lập kỷ lục SOTA thế giới tại dung sai cực kỳ khắt khe: &delta; = 1 frame (&sim; 33 mili-giây)</b>",
        style=styles['output'], vertex="1", parent="1"
    )
    add_geometry(inf_out, x=65, y=1005, width=1635, height=55)

    # Connectors for Inference
    add_edge(root, "E_INF_1", "INF_VIN", "INF_SLIDE", "Video stream")
    add_edge(root, "E_INF_2", "INF_SLIDE", "INF_ENGINE", "Overlapping Clips")
    add_edge(root, "E_INF_3", "INF_ENGINE", "INF_AVG", "Per-frame outputs")
    add_edge(root, "E_INF_4", "INF_AVG", "INF_REFINE", "Smoothed scores")
    add_edge(root, "E_INF_5", "INF_REFINE", "INF_SNMS", "Refined timestamps")
    add_edge(root, "E_INF_6", "INF_SNMS", "INF_OUT", "Soft-NMS filter", points=[(1652, 980), (1652, 995), (882, 995), (882, 1005)])
    add_edge(root, "E_CKPT_INF", "MODEL_CKPT", "INF_ENGINE", "Nạp Trọng số Huấn luyện", points=[(1347, 800), (1347, 845), (805, 845), (805, 905)])

    # Benchmarks Box
    bm_box_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=22;horizontal=1;"
        "fillColor=#F1F5F9;strokeColor=#475569;strokeWidth=1.5;rounded=1;arcSize=4;"
        "fontColor=#0F172A;fontSize=11;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    bm_box = ET.SubElement(
        root, 'mxCell', id="BM_BOX",
        value="BẢNG ĐỐI SÁNH THỰC NGHIỆM VƯỢT TRỘI SO VỚI SOTA TRÊN CÁC TẬP DỮ LIỆU THỂ THAO (EMPIRICAL BENCHMARKS)",
        style=bm_box_style, vertex="1", parent="1"
    )
    add_geometry(bm_box, x=65, y=1080, width=1635, height=395)

    # Card 1: Figure Skating
    c_skate = ET.SubElement(
        root, 'mxCell', id="C_SKATE",
        value="<b>FIGURE SKATING (Trượt băng nghệ thuật)</b><br/>"
              "&bull; Tập FS-Comp (Đánh giá trên giải đấu mới):<br/>"
              "  - E2E-Spot 200MF: 81.00% &bull; E2E-Spot 800MF: 84.00% mAP<br/>"
              "  - <b>T-DEED 200MF: 85.15% mAP (@ &delta; = 1 frame) (+4.15%) [SOTA]</b><br/>"
              "&bull; Tập FS-Perf (Đánh giá trên bài diễn mới):<br/>"
              "  - E2E-Spot 200MF: 85.10% &bull; E2E-Spot 800MF: 83.60% mAP<br/>"
              "  - <b>T-DEED 800MF: 88.17% mAP (@ &delta; = 1 frame) (+3.07%) [SOTA]</b><br/>"
              "<i>Thiết lập kỷ lục mới, bỏ xa hoàn toàn các phương pháp pose thủ công</i>",
        style=styles['card'], vertex="1", parent="1"
    )
    add_geometry(c_skate, x=85, y=1115, width=510, height=155)

    # Card 2: FineDiving
    c_dive = ET.SubElement(
        root, 'mxCell', id="C_DIVE",
        value="<b>FINEDIVING (Nhảy cầu đỉnh cao)</b><br/>"
              "&bull; 3000 video clip nhảy cầu với 4 lớp chuyển bước kỹ thuật vi mô<br/>"
              "&bull; TSP Fine-tuned (Baseline): 57.70% mAP<br/>"
              "&bull; E2E-Spot 200MF: 68.40% &bull; E2E-Spot 800MF: 64.60% mAP<br/>"
              "&bull; <b>T-DEED 200MF: 71.48% mAP (@ &delta; = 1 frame)</b><br/>"
              "&bull; <b>T-DEED 800MF: 73.23% mAP (@ &delta; = 1 frame) (+4.83%) [SOTA]</b><br/>"
              "&bull; Tại dung sai nới lỏng &delta; = 2 frames: <b>88.88% mAP</b> (Top-1 SOTA)",
        style=styles['card'], vertex="1", parent="1"
    )
    add_geometry(c_dive, x=625, y=1115, width=510, height=155)

    # Card 3: Key Ablations Comparison
    c_abl = ET.SubElement(
        root, 'mxCell', id="C_ABL",
        value="<b>KẾT QUẢ ABLATION CỐT LÕI (CHỨNG MINH VAI TRÒ TỪNG KHỐI)</b><br/>"
              "&bull; <b>SGP Module vs Transformer vs GRU:</b><br/>"
              "  - Transformer: 69.68% mAP (Bị Rank-Loss làm suy giảm tính phân biệt)<br/>"
              "  - GRU: 72.04% mAP &bull; <b>SGP: 73.14% mAP</b> (Tối ưu tính phân biệt token)<br/>"
              "&bull; <b>SGP-Mixer Skip Connection vs Các phương pháp khác:</b><br/>"
              "  - Không Skip Connection: 74.29% &bull; Phép cộng (Addition): 73.27%<br/>"
              "  - Phép nối (Concat): 76.78% &bull; <b>SGP-Mixer: 77.96% mAP [Tốt nhất]</b><br/>"
              "&bull; <b>Hậu xử lý:</b> Soft-NMS (85.15%) vượt Hard NMS (81.27%) tới <b>+3.88% mAP</b>",
        style=styles['card'], vertex="1", parent="1"
    )
    add_geometry(c_abl, x=1165, y=1115, width=515, height=155)

    # Bottom Architectural Insights Note
    bm_summary = ET.SubElement(
        root, 'mxCell', id="BM_SUMMARY",
        value="<b>CÁC BÀI HỌC KIẾN TRÚC ĐỈNH CAO TỪ T-DEED CHO HỆ THỐNG HIỂU VIDEO THỂ THAO</b><br/>"
              "1. <b>Giải quyết triệt để Rank-Loss là chìa khóa cho độ chính xác cao:</b> Khi các khung hình quá giống nhau, Transformer Self-Attention truyền thống bị sụp đổ biểu diễn. Tầng SGP duy trì tính phân biệt tối đa giữa các token kề cận.<br/>"
              "2. <b>Cấu trúc U-Net thời gian đánh bại Feature Pyramid:</b> Đừng bao giờ dự đoán sự kiện ở tầng kim tự tháp có độ phân giải thời gian bị nén thấp. Hãy nén để gom ngữ cảnh, rồi phục hồi 100% độ phân giải ban đầu qua SGP-Mixer.<br/>"
              "3. <b>Đầu dự đoán kép (Classification + Displacement) hoàn thiện khả năng định vị:</b> Vừa xác định sự kiện trong vùng lân cận, vừa tính toán độ lệch chính xác đến từng mili-giây.",
        style=styles['feature_sub'], vertex="1", parent="1"
    )
    add_geometry(bm_summary, x=85, y=1290, width=1595, height=165)

    return mxfile


def main():
    target_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(target_dir, "tdeed.drawio")

    mxfile = build_diagram()
    xml_str = ET.tostring(mxfile, encoding='utf-8')
    dom = minidom.parseString(xml_str)
    pretty_xml = dom.toprettyxml(indent="  ", encoding="utf-8")

    with open(out_path, "wb") as f:
        f.write(pretty_xml)

    print(f"Successfully generated {out_path} ({os.path.getsize(out_path)} bytes)")


if __name__ == "__main__":
    main()

