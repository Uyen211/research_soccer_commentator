"""
build_baidu_drawio.py

Generates baidu.drawio accurately representing the Baidu Research (SoccerNet-v2 Challenge Winner)
Two-Stage Action Spotting and Replay Grounding architecture (paper 2106.14447v1).

Strictly follows:
  1. 2304.md conceptual style: Clean architectural terminology, NO raw code lines,
     focused vocabulary, explicit functional blocks, seamless orthogonal connectors.
  2. Clear division into:
     - STAGE 1: MULTI-MODEL FEATURE EXTRACTION & BAIDU SOCCER EMBEDDINGS
     - STAGE 2A: TRANSFORMER TEMPORAL ACTION SPOTTING
     - STAGE 2B: TRANSFORMER REPLAY GROUNDING & CROSS-TASK SPOTTING FUSION
  3. Visual color harmony matching 2304.drawio, deltalab.drawio, and oppo.drawio.
"""

import os
import xml.etree.ElementTree as ET
from xml.dom import minidom


def create_drawio_xml(diagram_name="Baidu Soccer Embeddings & Transformer Temporal Detection", width=1760, height=1480):
    mxfile = ET.Element('mxfile', host="65bd71144e")
    diagram = ET.SubElement(mxfile, 'diagram', id="diagram_baidu", name=diagram_name)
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
        'spot': base_style + "fillColor=#DCFCE7;strokeColor=#16A34A;fontColor=#14532D;strokeWidth=1.5;",
        'spot_sub': base_style + "fillColor=#F0FDF4;strokeColor=#22C55E;fontColor=#15803D;strokeWidth=1.5;",
        'ground': base_style + "fillColor=#EDE9FE;strokeColor=#8B5CF6;fontColor=#4C1D95;strokeWidth=1.5;",
        'ground_sub': base_style + "fillColor=#FAF5FF;strokeColor=#A855F7;fontColor=#581C87;strokeWidth=1.5;",
        'fusion': base_style + "fillColor=#FFEDD5;strokeColor=#EA580C;fontColor=#9A3412;strokeWidth=1.5;fontStyle=1;",
        'loss': base_style + "fillColor=#FEE2E2;strokeColor=#DC2626;fontColor=#991B1B;strokeWidth=1.5;",
        'output': base_style + "fillColor=#FEF9C3;strokeColor=#CA8A04;fontColor=#713F12;strokeWidth=2;fontStyle=1;fontSize=12;"
    }

    # ==========================================
    # MAIN HEADER TITLE
    # ==========================================
    title_cell = ET.SubElement(
        root, 'mxCell', id="TITLE",
        value="<b>Baidu Soccer Embeddings &amp; Transformer-based Temporal Detection Architecture</b><br/>"
              "<font style='font-size:11px;font-weight:normal;color:#475569;'>Winner of SoccerNet-v2 Challenge (CVPR 2021) &middot; "
              "Unified Two-Stage Paradigm: Multi-Model Feature Ensemble + Transformer Action Spotting &amp; Replay Grounding with Cross-Task Fusion</font>",
        style="text;html=1;align=center;verticalAlign=middle;whiteSpace=wrap;rounded=0;fontSize=15;fontFamily=Segoe UI;fontColor=#0F172A;",
        vertex="1", parent="1"
    )
    add_geometry(title_cell, x=40, y=10, width=1680, height=35)

    # ==========================================
    # STAGE 1: MULTI-MODEL FEATURE EXTRACTION & BAIDU SOCCER EMBEDDINGS
    # ==========================================
    st1_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=28;horizontal=1;"
        "fillColor=#F8FAFC;strokeColor=#1E40AF;strokeWidth=2;rounded=1;arcSize=4;"
        "fontColor=#1E3A8A;fontSize=12;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    st1_swim = ET.SubElement(
        root, 'mxCell', id="ST1_SWIM",
        value="GIAI ĐOẠN 1 &middot; TRÍCH XUẤT ĐẶC TRƯNG NGỮ NGHĨA ĐA MÔ HÌNH &amp; TỔ HỢP BAIDU SOCCER EMBEDDINGS (STAGE 1 &middot; FEATURE EXTRACTION)",
        style=st1_style, vertex="1", parent="1"
    )
    add_geometry(st1_swim, x=40, y=55, width=1680, height=450)

    # Video Input
    v_in = ET.SubElement(
        root, 'mxCell', id="S1_V_IN",
        value="<b>Soccer Broadcast Videos</b><br/>Untrimmed Match Videos (90 mins)<br/>Resolution: LQ 398 &times; 224 &middot; 25 fps<br/>SoccerNet-v2 + 77 LaLiga Games",
        style=styles['input'], vertex="1", parent="1"
    )
    add_geometry(v_in, x=65, y=100, width=220, height=80)

    # Snippet Dataset Generation
    snip_gen = ET.SubElement(
        root, 'mxCell', id="S1_SNIP_GEN",
        value="<b>Temporal Snippet Generation</b><br/>5-second Snippets Centered at 17 Events<br/>+ Random Background Snippets<br/>18-class Action Classification Dataset",
        style=styles['feature'], vertex="1", parent="1"
    )
    add_geometry(snip_gen, x=65, y=215, width=220, height=80)

    # Sliding Window Sampling
    slide_win = ET.SubElement(
        root, 'mxCell', id="S1_SLIDE_WIN",
        value="<b>Temporal Sliding Window</b><br/>Slide Across Match Videos at 1 fps<br/>5-second Snippet Window per Step<br/>Tensor Stream: [T<sub>match</sub>, 5s Clips]",
        style=styles['feature'], vertex="1", parent="1"
    )
    add_geometry(slide_win, x=65, y=330, width=220, height=80)

    # Sub-Swimlane: 5 Parallel Action Recognition Models
    bb_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=22;horizontal=1;"
        "fillColor=#EFF6FF;strokeColor=#2563EB;strokeWidth=1.5;rounded=1;arcSize=4;"
        "fontColor=#1E3A8A;fontSize=11;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    bb_swim = ET.SubElement(
        root, 'mxCell', id="S1_BB_SWIM",
        value="TỔ HỢP 5 MÔ HÌNH NHẬN DẠNG HÀNH ĐỘNG VIDEO ĐƯỢC TINH CHỈNH TRÊN BÓNG ĐÁ (5 FINE-TUNED ACTION BACKBONES)",
        style=bb_style, vertex="1", parent="1"
    )
    add_geometry(bb_swim, x=325, y=95, width=720, height=390)

    # 5 Parallel Backbones
    # Model 1: TPN
    m_tpn = ET.SubElement(
        root, 'mxCell', id="S1_M_TPN",
        value="<b>TPN (Temporal Pyramid Network)</b><br/>Backbone: ResNet-101 / ResNet-50 &middot; Pretrained Kinetics-400<br/>Tích hợp thông tin thị giác ở nhiều tốc độ chuyển động<br/><b>Output Feature Dimension: 2048-d</b>",
        style=styles['feature_sub'], vertex="1", parent="1"
    )
    add_geometry(m_tpn, x=345, y=130, width=330, height=62)

    # Model 2: GTA
    m_gta = ET.SubElement(
        root, 'mxCell', id="S1_M_GTA",
        value="<b>GTA (Global Temporal Attention)</b><br/>Backbone: SlowFast ResNet-50 &middot; Pretrained Kinetics-400<br/>Mô hình hóa tách biệt tương tác không gian &amp; thời gian<br/><b>Output Feature Dimension: 2048-d</b>",
        style=styles['feature_sub'], vertex="1", parent="1"
    )
    add_geometry(m_gta, x=345, y=200, width=330, height=62)

    # Model 3: VTN
    m_vtn = ET.SubElement(
        root, 'mxCell', id="S1_M_VTN",
        value="<b>VTN (Video Transformer Network)</b><br/>Backbone: ViT-Base &middot; Pretrained Kinetics-400<br/>Cấu trúc Transformer thuần túy, huấn luyện nhanh<br/><b>Output Feature Dimension: 384-d</b>",
        style=styles['feature_sub'], vertex="1", parent="1"
    )
    add_geometry(m_vtn, x=345, y=270, width=330, height=62)

    # Model 4: irCSN
    m_csn = ET.SubElement(
        root, 'mxCell', id="S1_M_CSN",
        value="<b>irCSN (Interaction-reduced CSN)</b><br/>Backbone: ResNet-152 &middot; Pretrained IG-65M + Kinetics-400<br/>Phân tách tích chập 3D theo kênh &amp; không thời gian<br/><b>Output Feature Dimension: 2048-d</b>",
        style=styles['feature_sub'], vertex="1", parent="1"
    )
    add_geometry(m_csn, x=695, y=130, width=330, height=62)

    # Model 5: I3D-Slow
    m_i3d = ET.SubElement(
        root, 'mxCell', id="S1_M_I3D",
        value="<b>I3D-Slow (SlowFast Spatial Pathway)</b><br/>Backbone: ResNet-101 &middot; Pretrained OmniSource<br/>Tốc độ khung hình thấp, bảo toàn ngữ nghĩa không gian<br/><b>Output Feature Dimension: 2048-d</b>",
        style=styles['feature_sub'], vertex="1", parent="1"
    )
    add_geometry(m_i3d, x=695, y=200, width=330, height=62)

    # Optional 6th Model Note
    m_note = ET.SubElement(
        root, 'mxCell', id="S1_M_NOTE",
        value="<b>Huấn luyện Tinh chỉnh (Action Fine-tuning)</b><br/>Huấn luyện phân loại 18 nhãn trên tập Snippet<br/>Đạt Top-1 Accuracy: 78% &sim; 82% trên SoccerNet-v2<br/>Chế độ Mega Features: Bổ sung 77 trận LaLiga",
        style=styles['spot_sub'], vertex="1", parent="1"
    )
    add_geometry(m_note, x=695, y=270, width=330, height=62)

    # Feature Concatenation Block
    feat_concat = ET.SubElement(
        root, 'mxCell', id="S1_FEAT_CONCAT",
        value="<b>Feature Concatenation Layer</b><br/>Ghép nối đặc trưng từ 5 mô hình<br/>theo chiều đặc trưng (Feature Dimension)<br/>2048 + 2048 + 384 + 2048 + 2048<br/><b>Combined Dimension: D = 8576-d</b><br/>(Lên đến 10624-d khi dùng 6 backbone)",
        style=styles['feature'], vertex="1", parent="1"
    )
    add_geometry(feat_concat, x=1075, y=145, width=250, height=110)

    # L2 Normalization Block
    l2_norm = ET.SubElement(
        root, 'mxCell', id="S1_L2_NORM",
        value="<b>L2 Normalization Layer</b><br/>Chuẩn hóa vector đặc trưng:<br/><b>f&#770; = f / ||f||<sub>2</sub></b><br/>Cân bằng biên độ đặc trưng giữa các backbone",
        style=styles['feature'], vertex="1", parent="1"
    )
    add_geometry(l2_norm, x=1075, y=285, width=250, height=80)

    # Baidu Soccer Embeddings Hub (Output of Stage 1)
    baidu_hub = ET.SubElement(
        root, 'mxCell', id="S1_BAIDU_HUB",
        value="<b>KHO ĐẶC TRƯNG BAIDU SOCCER EMBEDDINGS</b><br/>"
              "Đặc trưng ngữ nghĩa video chuẩn hóa tại tần số 1 fps<br/>"
              "Kích thước ma trận trận đấu: <b>[T<sub>match</sub>, 8576]</b><br/>"
              "<i>Cung cấp đầu vào đồng nhất cho cả Action Spotting &amp; Replay Grounding</i>",
        style=styles['output'], vertex="1", parent="1"
    )
    add_geometry(baidu_hub, x=1355, y=180, width=340, height=140)

    # Connectors in Stage 1
    add_edge(root, "E_S1_1", "S1_V_IN", "S1_SNIP_GEN", "Trích đoạn sự kiện 5s")
    add_edge(root, "E_S1_2", "S1_V_IN", "S1_SLIDE_WIN", "Quét toàn bộ trận đấu")
    add_edge(root, "E_S1_3", "S1_SNIP_GEN", "S1_BB_SWIM", "Dữ liệu huấn luyện tinh chỉnh", points=[(305, 255), (305, 230)])
    add_edge(root, "E_S1_4", "S1_SLIDE_WIN", "S1_M_VTN", "Trích xuất tại 1 fps", points=[(305, 370), (305, 301)])

    # Backbones to Concat
    add_edge(root, "E_S1_5", "S1_M_TPN", "S1_FEAT_CONCAT", "2048-d", points=[(685, 161), (685, 170), (1075, 170)])
    add_edge(root, "E_S1_6", "S1_M_GTA", "S1_FEAT_CONCAT", "2048-d", points=[(685, 231), (1055, 231), (1055, 190), (1075, 190)])
    add_edge(root, "E_S1_7", "S1_M_VTN", "S1_FEAT_CONCAT", "384-d", points=[(685, 301), (1065, 301), (1065, 210), (1075, 210)])
    add_edge(root, "E_S1_8", "S1_M_CSN", "S1_FEAT_CONCAT", "2048-d", points=[(1035, 161), (1055, 161), (1055, 175), (1075, 175)])
    add_edge(root, "E_S1_9", "S1_M_I3D", "S1_FEAT_CONCAT", "2048-d", points=[(1035, 231), (1075, 231)])

    add_edge(root, "E_S1_10", "S1_FEAT_CONCAT", "S1_L2_NORM", "Vector 8576-d")
    add_edge(root, "E_S1_11", "S1_L2_NORM", "S1_BAIDU_HUB", "Vector chuẩn hóa L2", points=[(1335, 325), (1345, 325), (1345, 250), (1355, 250)])

    # ==========================================
    # STAGE 2A: TEMPORAL ACTION SPOTTING
    # ==========================================
    st2a_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=26;horizontal=1;"
        "fillColor=#F0FDF4;strokeColor=#16A34A;strokeWidth=2;rounded=1;arcSize=4;"
        "fontColor=#14532D;fontSize=12;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    st2a_swim = ET.SubElement(
        root, 'mxCell', id="ST2A_SWIM",
        value="GIAI ĐOẠN 2A &middot; MÔ HÌNH ĐỊNH VỊ HÀNH ĐỘNG THỜI GIAN (STAGE 2A &middot; TRANSFORMER ACTION SPOTTING)",
        style=st2a_style, vertex="1", parent="1"
    )
    add_geometry(st2a_swim, x=40, y=525, width=820, height=920)

    # 2A Input: Sliding Clip Features
    s2a_clip = ET.SubElement(
        root, 'mxCell', id="S2A_CLIP",
        value="<b>Sliding Window Clip Extraction</b><br/>Cửa sổ trượt thời gian &middot; Chunk Size: <b>T = 7s</b> (1 fps)<br/>Độ trượt: 1 giây &middot; Tensor: <b>[B, 7, 8576]</b>",
        style=styles['input'], vertex="1", parent="1"
    )
    add_geometry(s2a_clip, x=65, y=565, width=280, height=65)

    # 2A Mixup Augmentation
    s2a_mixup = ET.SubElement(
        root, 'mxCell', id="S2A_MIXUP",
        value="<b>Mix-up Data Augmentation</b><br/>Trộn đặc trưng &amp; nhãn giữa 2 mẫu ngẫu nhiên:<br/><b>x&#771; = &lambda;x<sub>i</sub> + (1-&lambda;)x<sub>j</sub></b><br/>Chống quá khớp (Regularization)",
        style=styles['spot_sub'], vertex="1", parent="1"
    )
    add_geometry(s2a_mixup, x=375, y=565, width=280, height=65)

    # 2A Positional Encoding
    s2a_pos = ET.SubElement(
        root, 'mxCell', id="S2A_POS",
        value="<b>Sine / Cosine Positional Encoding</b><br/>Mã hóa tọa độ thời gian cục bộ trong cửa sổ 7s:<br/>PE<sub>(pos, 2i)</sub> = sin(pos/10000<sup>2i/d</sup>), PE<sub>(pos, 2i+1)</sub> = cos(pos/10000<sup>2i/d</sup>)",
        style=styles['spot'], vertex="1", parent="1"
    )
    add_geometry(s2a_pos, x=65, y=655, width=590, height=60)

    # 2A Transformer Encoder Sub-box
    tf_spot_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=22;horizontal=1;"
        "fillColor=#DCFCE7;strokeColor=#16A34A;strokeWidth=1.5;rounded=1;arcSize=4;"
        "fontColor=#14532D;fontSize=11;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    tf_spot_swim = ET.SubElement(
        root, 'mxCell', id="S2A_TF_SWIM",
        value="MẠNG TRANSFORMER ENCODER 3 TẦNG (3-LAYER TEMPORAL TRANSFORMER ENCODER)",
        style=tf_spot_style, vertex="1", parent="1"
    )
    add_geometry(tf_spot_swim, x=65, y=740, width=590, height=210)

    s2a_l1 = ET.SubElement(
        root, 'mxCell', id="S2A_TF_L1",
        value="<b>Transformer Encoding Layer 1</b><br/>Multi-Head Self-Attention (4 Heads &middot; Hidden Dim d = 64) + Add &amp; Norm<br/>Feed-Forward Network (FFN) + Add &amp; Norm",
        style=styles['spot_sub'], vertex="1", parent="1"
    )
    add_geometry(s2a_l1, x=85, y=775, width=550, height=50)

    s2a_l2 = ET.SubElement(
        root, 'mxCell', id="S2A_TF_L2",
        value="<b>Transformer Encoding Layer 2</b><br/>Multi-Head Self-Attention (4 Heads &middot; Hidden Dim d = 64) + Add &amp; Norm<br/>Feed-Forward Network (FFN) + Add &amp; Norm",
        style=styles['spot_sub'], vertex="1", parent="1"
    )
    add_geometry(s2a_l2, x=85, y=835, width=550, height=50)

    s2a_l3 = ET.SubElement(
        root, 'mxCell', id="S2A_TF_L3",
        value="<b>Transformer Encoding Layer 3</b><br/>Multi-Head Self-Attention (4 Heads &middot; Hidden Dim d = 64) + Add &amp; Norm<br/>Feed-Forward Network (FFN) + Add &amp; Norm",
        style=styles['spot_sub'], vertex="1", parent="1"
    )
    add_geometry(s2a_l3, x=85, y=895, width=550, height=50)

    # 2A Spotting Classification Head + Sigmoid
    s2a_head = ET.SubElement(
        root, 'mxCell', id="S2A_HEAD",
        value="<b>Action Classification Head + Sigmoid Activation</b><br/>Tầng tuyến tính chiếu từ 64 &rarr; 18 chiều xác suất độc lập<br/><b>18 Lớp: 17 Sự kiện bóng đá mục tiêu + 1 Lớp nền (Background)</b><br/>Tensor xác suất: <b>p &isin; [0, 1]<sup>18</sup></b>",
        style=styles['spot'], vertex="1", parent="1"
    )
    add_geometry(s2a_head, x=65, y=975, width=590, height=75)

    # Training Loss (BCELoss)
    s2a_loss = ET.SubElement(
        root, 'mxCell', id="S2A_LOSS",
        value="<b>Hàm mất mát Huấn luyện: BCELoss</b><br/>Binary Cross-Entropy Loss đa nhãn:<br/><b>L<sub>spot</sub> = &minus; &sum; [y<sub>c</sub> log(p<sub>c</sub>) + (1-y<sub>c</sub>) log(1-p<sub>c</sub>)]</b><br/>Tối ưu hóa Ultra Mode (50 Epochs, lr = 5&times;10<sup>-4</sup>)",
        style=styles['loss'], vertex="1", parent="1"
    )
    add_geometry(s2a_loss, x=65, y=1075, width=590, height=75)

    # Inference & Post-processing
    s2a_nms = ET.SubElement(
        root, 'mxCell', id="S2A_NMS",
        value="<b>Hậu xử lý Suy luận: Triệt tiêu Cực đại Cục bộ (Temporal NMS)</b><br/>Cửa sổ triệt tiêu tối ưu: <b>Window = 20 giây</b> (giảm từ 30s)<br/>Loại bỏ các mốc trùng lặp, giữ đỉnh xác suất tin cậy nhất",
        style=styles['spot'], vertex="1", parent="1"
    )
    add_geometry(s2a_nms, x=65, y=1175, width=590, height=70)

    # Action Spotting Final Output
    s2a_out = ET.SubElement(
        root, 'mxCell', id="S2A_OUT",
        value="<b>KẾT QUẢ ĐỊNH VỊ HÀNH ĐỘNG (ACTION SPOTTING PREDICTIONS)</b><br/>"
              "Mốc thời gian (Spot Timestamps) &middot; Tên 17 sự kiện &middot; Điểm tự tin (Confidence Scores)<br/>"
              "<b>SoccerNet-v2 Challenge Winner: 74.84% Average-mAP</b> (Top-1 SOTA)",
        style=styles['output'], vertex="1", parent="1"
    )
    add_geometry(s2a_out, x=65, y=1275, width=765, height=85)

    # Connectors in Stage 2A
    add_edge(root, "E_S2A_HUB", "S1_BAIDU_HUB", "S2A_CLIP", "Cung cấp Embeddings", points=[(1525, 330), (1525, 480), (205, 480), (205, 565)])
    add_edge(root, "E_S2A_1", "S2A_CLIP", "S2A_MIXUP", "Training Clips")
    add_edge(root, "E_S2A_2", "S2A_MIXUP", "S2A_POS", "Augmented Features", points=[(515, 635), (515, 645), (360, 645), (360, 655)])
    add_edge(root, "E_S2A_CLIP_INF", "S2A_CLIP", "S2A_POS", "Inference Clips (Không Mixup)", points=[(110, 635), (110, 655)])
    add_edge(root, "E_S2A_3", "S2A_POS", "S2A_TF_L1", "Tensor: [B, 7, 8576]")
    add_edge(root, "E_S2A_4", "S2A_TF_L1", "S2A_TF_L2", "Encoder State 1")
    add_edge(root, "E_S2A_5", "S2A_TF_L2", "S2A_TF_L3", "Encoder State 2")
    add_edge(root, "E_S2A_6", "S2A_TF_L3", "S2A_HEAD", "Representation [B, 7, 64]")
    add_edge(root, "E_S2A_TRAIN", "S2A_HEAD", "S2A_LOSS", "Luồng Huấn luyện (Training Flow)")
    add_edge(root, "E_S2A_INF", "S2A_HEAD", "S2A_NMS", "Luồng Suy luận (Inference Flow)", points=[(670, 1012), (670, 1210), (655, 1210)])
    add_edge(root, "E_S2A_OUT", "S2A_NMS", "S2A_OUT", "Dự đoán sau NMS")

    # ==========================================
    # STAGE 2B: REPLAY GROUNDING & CROSS-TASK FUSION
    # ==========================================
    st2b_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=26;horizontal=1;"
        "fillColor=#FAF5FF;strokeColor=#8B5CF6;strokeWidth=2;rounded=1;arcSize=4;"
        "fontColor=#4C1D95;fontSize=12;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    st2b_swim = ET.SubElement(
        root, 'mxCell', id="ST2B_SWIM",
        value="GIAI ĐOẠN 2B &middot; MÔ HÌNH ĐỊNH VỊ PHA PHÁT LẠI &amp; HỢP NHẤT CHÉO NHIỆM VỤ (REPLAY GROUNDING &amp; FUSION)",
        style=st2b_style, vertex="1", parent="1"
    )
    add_geometry(st2b_swim, x=890, y=525, width=830, height=920)

    # Prior Analysis Note
    s2b_prior = ET.SubElement(
        root, 'mxCell', id="S2B_PRIOR",
        value="<b>Phân tích Tiên nghiệm Dữ liệu Replay (Replay Pattern Prior Analysis)</b><br/>"
              "&bull; <b>92.83%</b> pha replay diễn ra trong phạm vi <b>0 &sim; 120 giây</b> sau tình huống bóng thực tế<br/>"
              "&bull; Top-3 sự kiện có tần suất Replay áp đảo: <b>Phạm lỗi (Foul), Bàn thắng (Goal), Sút ra ngoài (Shots-off target)</b>",
        style=styles['ground_sub'], vertex="1", parent="1"
    )
    add_geometry(s2b_prior, x=915, y=560, width=780, height=52)

    # Candidate Clip Features
    s2b_cand = ET.SubElement(
        root, 'mxCell', id="S2B_CAND",
        value="<b>Candidate Clip Features</b><br/>Đoạn ứng viên trong khoảng &le; 120s trước replay<br/>Chunk Size: 30s &middot; Tần số 1 fps &middot; Dimension: 8576-d<br/>Mẫu cân bằng: 4 Positive + 4 Negative",
        style=styles['ground'], vertex="1", parent="1"
    )
    add_geometry(s2b_cand, x=915, y=625, width=280, height=75)

    # Replay Clip Features
    s2b_rep = ET.SubElement(
        root, 'mxCell', id="S2B_REP",
        value="<b>Replay Clip Features</b><br/>Đoạn video phát lại tình huống chậm/đổi góc máy<br/>Baidu Embeddings trích xuất tại 1 fps<br/>Kích thước chuỗi đặc trưng replay",
        style=styles['ground'], vertex="1", parent="1"
    )
    add_geometry(s2b_rep, x=1220, y=625, width=270, height=75)

    # Feature Concat & Positional Encoding
    s2b_joint = ET.SubElement(
        root, 'mxCell', id="S2B_JOINT",
        value="<b>Joint Sequence Temporal Concatenation + Sine/Cosine Positional Encoding</b><br/>"
              "Ghép nối chuỗi đặc trưng [Candidate Clip, Replay Clip] theo trục thời gian + Mã hóa tọa độ vị trí",
        style=styles['ground'], vertex="1", parent="1"
    )
    add_geometry(s2b_joint, x=915, y=720, width=575, height=50)

    # 4-Layer Transformer Encoder Sub-box
    tf_rep_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=22;horizontal=1;"
        "fillColor=#EDE9FE;strokeColor=#8B5CF6;strokeWidth=1.5;rounded=1;arcSize=4;"
        "fontColor=#4C1D95;fontSize=11;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    tf_rep_swim = ET.SubElement(
        root, 'mxCell', id="S2B_TF_SWIM",
        value="MẠNG TRANSFORMER ENCODER 4 TẦNG (4-LAYER TEMPORAL REPLAY TRANSFORMER)",
        style=tf_rep_style, vertex="1", parent="1"
    )
    add_geometry(tf_rep_swim, x=915, y=785, width=575, height=130)

    s2b_l12 = ET.SubElement(
        root, 'mxCell', id="S2B_TF_L12",
        value="<b>Transformer Encoding Layers 1 &amp; 2</b><br/>Mô hình hóa tương quan góc quay Replay &amp; trận đấu trực tiếp qua cơ chế Self-Attention",
        style=styles['ground_sub'], vertex="1", parent="1"
    )
    add_geometry(s2b_l12, x=935, y=815, width=535, height=42)

    s2b_l34 = ET.SubElement(
        root, 'mxCell', id="S2B_TF_L34",
        value="<b>Transformer Encoding Layers 3 &amp; 4</b><br/>Tổng hợp biểu diễn không thời gian liên kết, sẵn sàng cho 2 đầu dự đoán độc lập",
        style=styles['ground_sub'], vertex="1", parent="1"
    )
    add_geometry(s2b_l34, x=935, y=865, width=535, height=42)

    # Dual Output Heads
    s2b_prob_head = ET.SubElement(
        root, 'mxCell', id="S2B_PROB_HEAD",
        value="<b>Đầu ra 1: Xác suất Replay (Replay Probability)</b><br/>Lớp tuyến tính + Hàm Sigmoid &isin; [0, 1]<br/><b>Loss: Binary Cross-Entropy (BCELoss)</b>",
        style=styles['ground'], vertex="1", parent="1"
    )
    add_geometry(s2b_prob_head, x=915, y=930, width=280, height=65)

    s2b_offset_head = ET.SubElement(
        root, 'mxCell', id="S2B_OFFSET_HEAD",
        value="<b>Đầu ra 2: Độ lệch Thời gian (Temporal Offset)</b><br/>Lớp tuyến tính dự đoán offset &isin; [0, 1]<br/><b>Loss: L2 Loss (Mean Squared Error)</b>",
        style=styles['ground'], vertex="1", parent="1"
    )
    add_geometry(s2b_offset_head, x=1210, y=930, width=280, height=65)

    # Filtering Technique
    s2b_filter = ET.SubElement(
        root, 'mxCell', id="S2B_FILTER",
        value="<b>Kỹ thuật Hậu xử lý 1: Lọc Ngưỡng Thời gian (Temporal Filtering)</b><br/>"
              "Loại bỏ mọi dự đoán diễn ra sau mốc Replay hoặc diễn ra trước thời điểm phát lại > 120 giây",
        style=styles['ground_sub'], vertex="1", parent="1"
    )
    add_geometry(s2b_filter, x=915, y=1015, width=575, height=45)

    # CROSS-TASK SPOTTING FUSION ENGINE (Core highlight!)
    s2b_fusion = ET.SubElement(
        root, 'mxCell', id="S2B_FUSION",
        value="<b>KỸ THUẬT HẬU XỬ LÝ 2: HỢP NHẤT CHÉO NHIỆM VỤ (CROSS-TASK SPOTTING FUSION)</b><br/>"
              "&bull; Tiếp nhận kết quả Action Spotting từ Giai đoạn 2A &middot; Lọc Top-3 lớp (Foul, Goal, Shots-off target) có điểm &gt; S (S = 0.02)<br/>"
              "&bull; Khớp mốc trong phạm vi [T<sub>replay</sub> &minus; W, T<sub>replay</sub>] với cửa sổ W = 42 giây<br/>"
              "&bull; Trọng số điều chỉnh: Điểm gần nhất &times; &beta;<sub>1</sub> = 1.25 &middot; Điểm gần thứ nhì &times; &beta;<sub>2</sub> = 0.8<br/>"
              "<i>Tận dụng thông tin phân loại hành động chuẩn xác để trợ lực định vị Replay Grounding (+12% AP)</i>",
        style=styles['fusion'], vertex="1", parent="1"
    )
    add_geometry(s2b_fusion, x=915, y=1080, width=780, height=95)

    # Ensemble & NMS
    s2b_nms = ET.SubElement(
        root, 'mxCell', id="S2B_NMS",
        value="<b>Kỹ thuật Hậu xử lý 3: Ensemble Đa mô hình &amp; Temporal NMS</b><br/>"
              "Kết hợp kết quả từ mô hình Cmn (CALF-more-negative) + Transformer Grounding (Ultra mode)<br/>"
              "Chuẩn hóa điểm số về [0.0, 1.0] &middot; Áp dụng Non-Maximum Suppression với cửa sổ <b>Window = 25s</b>",
        style=styles['ground'], vertex="1", parent="1"
    )
    add_geometry(s2b_nms, x=915, y=1190, width=780, height=65)

    # Final Replay Grounding Output
    s2b_out = ET.SubElement(
        root, 'mxCell', id="S2B_OUT",
        value="<b>KẾT QUẢ ĐỊNH VỊ PHA PHÁT LẠI (REPLAY GROUNDING ACTION TIMESTAMPS)</b><br/>"
              "Mốc thời gian chuẩn xác của pha bóng gốc diễn ra trên sân trực tiếp<br/>"
              "<b>SoccerNet-v2 Challenge Winner: 71.9% Average-AP</b> (Đánh bại Baseline Cmn 40.75%)",
        style=styles['output'], vertex="1", parent="1"
    )
    add_geometry(s2b_out, x=915, y=1275, width=780, height=85)

    # Connectors in Stage 2B
    add_edge(root, "E_S2B_HUB", "S1_BAIDU_HUB", "S2B_CAND", "Cung cấp Embeddings", points=[(1525, 330), (1525, 595), (1055, 595), (1055, 625)])
    add_edge(root, "E_S2B_HUB2", "S1_BAIDU_HUB", "S2B_REP", "Replay Embeddings", points=[(1525, 330), (1525, 595), (1355, 595), (1355, 625)])
    add_edge(root, "E_S2B_1", "S2B_CAND", "S2B_JOINT", "Candidate Features")
    add_edge(root, "E_S2B_2", "S2B_REP", "S2B_JOINT", "Replay Features")
    add_edge(root, "E_S2B_3", "S2B_JOINT", "S2B_TF_L12", "Joint Sequence")
    add_edge(root, "E_S2B_4", "S2B_TF_L12", "S2B_TF_L34", "Encoder States")
    add_edge(root, "E_S2B_5", "S2B_TF_L34", "S2B_PROB_HEAD", "Representation")
    add_edge(root, "E_S2B_6", "S2B_TF_L34", "S2B_OFFSET_HEAD", "Representation", points=[(1202, 915), (1202, 922), (1350, 922), (1350, 930)])
    add_edge(root, "E_S2B_7", "S2B_PROB_HEAD", "S2B_FILTER", "Probabilities")
    add_edge(root, "E_S2B_8", "S2B_OFFSET_HEAD", "S2B_FILTER", "Offsets", points=[(1350, 1000), (1202, 1000), (1202, 1015)])
    add_edge(root, "E_S2B_9", "S2B_FILTER", "S2B_FUSION", "Filtered Grounding Candidates")

    # CRUCIAL CROSS-TASK FUSION CONNECTOR FROM 2A TO 2B
    cross_edge_style = (
        "edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;jettySize=auto;"
        "html=1;strokeColor=#EA580C;strokeWidth=2.5;dashed=1;dashPattern=6 3;"
        "fontFamily=Segoe UI;fontSize=11;fontStyle=1;fontColor=#EA580C;labelBackgroundColor=#FFF7ED;"
    )
    add_edge(
        root, "E_CROSS_FUSION", "S2A_OUT", "S2B_FUSION",
        label="HỢP NHẤT CHÉO: Truyền Top-3 Action Spots (Foul, Goal, Shots-off) sang trợ lực Replay Grounding",
        style=cross_edge_style,
        points=[(830, 1317), (870, 1317), (870, 1127), (915, 1127)]
    )

    add_edge(root, "E_S2B_10", "S2B_FUSION", "S2B_NMS", "Fused Weighted Predictions")
    add_edge(root, "E_S2B_11", "S2B_NMS", "S2B_OUT", "Final Grounding Timestamps")

    return mxfile


def main():
    target_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(target_dir, "baidu.drawio")

    mxfile = build_diagram()
    xml_str = ET.tostring(mxfile, encoding='utf-8')
    dom = minidom.parseString(xml_str)
    pretty_xml = dom.toprettyxml(indent="  ", encoding="utf-8")

    with open(out_path, "wb") as f:
        f.write(pretty_xml)

    print(f"Successfully generated {out_path} ({os.path.getsize(out_path)} bytes)")


if __name__ == "__main__":
    main()

