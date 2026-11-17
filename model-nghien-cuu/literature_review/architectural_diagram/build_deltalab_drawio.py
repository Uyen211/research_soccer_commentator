"""
build_deltalab_drawio.py

Generates deltalab.drawio accurately representing the DeLTA Lab (SoccerNet 2024 Winner)
Dense Video Captioning architecture diagram.

Strictly follows:
  1. 2304.md conceptual style: Clean architectural terminology, NO raw code lines,
     focused vocabulary, explicit functional blocks, seamless orthogonal connectors.
  2. Two clearly separated major sections:
     - SECTION A: MULTI-STAGE TRAINING PIPELINE (QUY TRÌNH HUẤN LUYỆN ĐA GIAI ĐOẠN)
     - SECTION B: END-TO-END INFERENCE & EXPERIMENTAL EVALUATION (LUỒNG THỰC NGHIỆM SUY LUẬN)
  3. Visual color harmony matching 2304.drawio & oppo.drawio.
"""

import os
import xml.etree.ElementTree as ET
from xml.dom import minidom


def create_drawio_xml(diagram_name="DeLTA Lab SoccerNet-Caption Architecture (2024 Winner)", width=1750, height=1450):
    mxfile = ET.Element('mxfile', host="65bd71144e")
    diagram = ET.SubElement(mxfile, 'diagram', id="diagram_1", name=diagram_name)
    model = ET.SubElement(
        diagram, 'mxGraphModel',
        dx="1067", dy="1893", grid="0", gridSize="10",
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


def build_diagram():
    mxfile, root = create_drawio_xml()

    base_style = "rounded=1;whiteSpace=wrap;html=1;fontFamily=Segoe UI;fontSize=11;arcSize=10;"
    styles = {
        'input': base_style + "fillColor=#E2E8F0;strokeColor=#64748B;fontColor=#1E293B;strokeWidth=1.5;",
        'feature': base_style + "fillColor=#DBEAFE;strokeColor=#2563EB;fontColor=#1E3A8A;strokeWidth=1.5;",
        'spot': base_style + "fillColor=#DCFCE7;strokeColor=#16A34A;fontColor=#14532D;strokeWidth=1.5;",
        'spot_sub': base_style + "fillColor=#F0FDF4;strokeColor=#22C55E;fontColor=#15803D;strokeWidth=1.5;",
        'caption': base_style + "fillColor=#EDE9FE;strokeColor=#8B5CF6;fontColor=#4C1D95;strokeWidth=1.5;",
        'caption_sub': base_style + "fillColor=#FAF5FF;strokeColor=#A855F7;fontColor=#581C87;strokeWidth=1.5;",
        'proposal': base_style + "fillColor=#FEF3C7;strokeColor=#D97706;fontColor=#78350F;strokeWidth=1.5;fontStyle=1;",
        'output': base_style + "fillColor=#FEF9C3;strokeColor=#CA8A04;fontColor=#713F12;strokeWidth=2;fontStyle=1;fontSize=12;"
    }

    # Main Diagram Header Title
    title_cell = ET.SubElement(
        root, 'mxCell', id="TITLE",
        value="<b>DeLTA Lab SoccerNet-Caption Architecture (SoccerNet 2024 Winner)</b><br/>"
              "<font style='font-size:11px;font-weight:normal;color:#475569;'>Comprehensive Dual-Section Architecture: "
              "Multi-Stage Training Pipeline (Classification Pre-training &rarr; Parallel Spotting &amp; Captioning) &amp; End-to-End Inference Flow</font>",
        style="text;html=1;align=center;verticalAlign=middle;whiteSpace=wrap;rounded=0;fontSize=15;fontFamily=Segoe UI;fontColor=#0F172A;",
        vertex="1", parent="1"
    )
    add_geometry(title_cell, x=40, y=10, width=1660, height=35)

    # ==========================================
    # SECTION A: MULTI-STAGE TRAINING PIPELINE
    # ==========================================
    sec_train_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=28;horizontal=1;"
        "fillColor=#F8FAFC;strokeColor=#334155;strokeWidth=2;rounded=1;arcSize=4;"
        "fontColor=#0F172A;fontSize=13;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    sec_train = ET.SubElement(root, 'mxCell', id="SEC_TRAIN", value="PHẦN A &middot; QUY TRÌNH HUẤN LUYỆN ĐA GIAI ĐOẠN (MULTI-STAGE MODEL TRAINING PIPELINE)", style=sec_train_style, vertex="1", parent="1")
    add_geometry(sec_train, x=40, y=55, width=1660, height=740)

    # Global Training Feature Input
    feat_cell = ET.SubElement(
        root, 'mxCell', id="TR_GLOBAL_FEAT",
        value="<b>Training Visual Features &middot; Baidu Video Embeddings</b> &middot; Untrimmed Matches &middot; 1 fps &middot; Dimension = 8576-d (Pre-extracted)",
        style=styles['input'], vertex="1", parent="1"
    )
    add_geometry(feat_cell, x=65, y=95, width=1610, height=32)

    # --- STAGE 01: ACTION CLASSIFICATION PRE-TRAINING ---
    st1_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=24;horizontal=1;"
        "fillColor=#F0FDF4;strokeColor=#16A34A;strokeWidth=1.5;rounded=1;arcSize=4;"
        "fontColor=#14532D;fontSize=11;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    st1_cell = ET.SubElement(root, 'mxCell', id="ST1", value="GIAI ĐOẠN 01 &middot; TIỀN HUẤN LUYỆN BỘ MÃ HÓA THỊ GIÁC (ACTION CLASSIFICATION PRE-TRAINING &middot; 10 EPOCHS)", style=st1_style, vertex="1", parent="1")
    add_geometry(st1_cell, x=65, y=135, width=1610, height=155)

    s1_clip = ET.SubElement(
        root, 'mxCell', id="TR_S1_CLIP",
        value="<b>Action-labeled Segments</b><br/>30-second Clips &middot; 1 fps<br/>17 Soccer Action Classes<br/>Tensor: [B, 30, 8576]",
        style=styles['input'], vertex="1", parent="1"
    )
    add_geometry(s1_clip, x=85, y=175, width=200, height=70)

    s1_proj = ET.SubElement(
        root, 'mxCell', id="TR_S1_PROJ",
        value="<b>Linear Projection Layer</b><br/>Dimension Reduction<br/>8576-d &rarr; 768-d<br/>Tensor: [B, 30, 768]",
        style=styles['feature'], vertex="1", parent="1"
    )
    add_geometry(s1_proj, x=315, y=175, width=200, height=70)

    s1_qform = ET.SubElement(
        root, 'mxCell', id="TR_S1_QFORM",
        value="<b>Q-Former Temporal Aggregator</b><br/>8 Learned Query Tokens [B, 8, 768]<br/>4-layer Transformer Decoder &bull; 8 Heads<br/>Cross-Attention (Queries ➔ 30 Frames)",
        style=styles['spot'], vertex="1", parent="1"
    )
    add_geometry(s1_qform, x=545, y=170, width=260, height=80)

    s1_pool = ET.SubElement(
        root, 'mxCell', id="TR_S1_POOL",
        value="<b>Sequence Mean Pooling</b><br/>Compress 8 Tokens &rarr; Single Vector<br/>Action Representation<br/>Tensor: [B, 768]",
        style=styles['spot'], vertex="1", parent="1"
    )
    add_geometry(s1_pool, x=835, y=175, width=210, height=70)

    s1_head = ET.SubElement(
        root, 'mxCell', id="TR_S1_HEAD",
        value="<b>Action Classification Head</b><br/>Fully Connected (768 &rarr; 17 Classes)<br/>Supervised Cross-Entropy Loss<br/>10 Epochs Pre-training",
        style=styles['spot'], vertex="1", parent="1"
    )
    add_geometry(s1_head, x=1075, y=175, width=230, height=70)

    s1_weights = ET.SubElement(
        root, 'mxCell', id="TR_S1_WEIGHTS",
        value="<b>Pretrained Encoder Weights W<sub>enc</sub></b><br/>Action-aware Spatiotemporal Features<br/><b>Nạp chuyển giao sang Giai đoạn 02 &amp; 03</b>",
        style=styles['output'], vertex="1", parent="1"
    )
    add_geometry(s1_weights, x=1335, y=170, width=320, height=80)

    # --- STAGE 02: CAPTIONING MODEL TRAINING (LEFT COLUMN) ---
    st2_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=24;horizontal=1;"
        "fillColor=#F5F3FF;strokeColor=#8B5CF6;strokeWidth=1.5;rounded=1;arcSize=4;"
        "fontColor=#4C1D95;fontSize=11;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    st2_cell = ET.SubElement(root, 'mxCell', id="ST2", value="GIAI ĐOẠN 02 &middot; HUẤN LUYỆN MÔ HÌNH SINH CÂU BÌNH LUẬN (CAPTIONING MODEL TRAINING &middot; 15 EPOCHS)", style=st2_style, vertex="1", parent="1")
    add_geometry(st2_cell, x=65, y=305, width=790, height=470)

    s2_data = ET.SubElement(
        root, 'mxCell', id="TR_S2_DATA",
        value="<b>Ground-Truth Action Spots</b><br/>30s Context Window [t<sub>GT</sub> &minus; 15s, t<sub>GT</sub> + 15s]<br/>+ Ground-Truth Commentary Text",
        style=styles['input'], vertex="1", parent="1"
    )
    add_geometry(s2_data, x=85, y=345, width=220, height=65)

    s2_enc = ET.SubElement(
        root, 'mxCell', id="TR_S2_ENC",
        value="<b>Visual Encoder (Khởi tạo từ W<sub>enc</sub>)</b><br/>Linear Projection + Q-Former<br/>Output: 8 Visual Tokens [B, 8, 768]",
        style=styles['feature'], vertex="1", parent="1"
    )
    add_geometry(s2_enc, x=330, y=345, width=240, height=65)

    s2_adapt = ET.SubElement(
        root, 'mxCell', id="TR_S2_ADAPT",
        value="<b>Linear Adapter Layer</b><br/>Linear(768 &rarr; 768)<br/>Khớp không gian nhúng GPT-2",
        style=styles['caption'], vertex="1", parent="1"
    )
    add_geometry(s2_adapt, x=595, y=345, width=240, height=65)

    # Sub-Swimlane: Autoregressive nanoGPT Decoder
    s2_dec_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=20;horizontal=1;"
        "fillColor=#FAF5FF;strokeColor=#A855F7;strokeWidth=1.5;rounded=1;arcSize=6;"
        "fontColor=#581C87;fontSize=10;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    s2_dec = ET.SubElement(root, 'mxCell', id="TR_S2_DEC_SWIM", value="BỘ GIẢI MÃ TỰ HỒI QUY nanoGPT (END-TO-END FINE-TUNED GPT-2)", style=s2_dec_style, vertex="1", parent="1")
    add_geometry(s2_dec, x=85, y=425, width=750, height=270)

    s2_prefix = ET.SubElement(
        root, 'mxCell', id="TR_S2_PREFIX",
        value="<b>Visual Prefix Concatenation</b><br/>Ghép 8 Visual Tokens trực tiếp<br/>vào trước chuỗi Text Tokens",
        style=styles['caption_sub'], vertex="1", parent="1"
    )
    add_geometry(s2_prefix, x=105, y=460, width=225, height=60)

    s2_pos = ET.SubElement(
        root, 'mxCell', id="TR_S2_POS",
        value="<b>Learned Positional Encoding</b><br/>Vector vị trí trên toàn chuỗi<br/>[8 Visual Tokens + T Text Tokens]",
        style=styles['caption_sub'], vertex="1", parent="1"
    )
    add_geometry(s2_pos, x=350, y=460, width=225, height=60)

    s2_blocks = ET.SubElement(
        root, 'mxCell', id="TR_S2_BLOCKS",
        value="<b>12 Transformer Decoder Blocks</b><br/>Causal Masked Self-Attention + MLP<br/><b>Fine-Tuning toàn bộ End-to-End</b>",
        style=styles['caption_sub'], vertex="1", parent="1"
    )
    add_geometry(s2_blocks, x=595, y=460, width=225, height=60)

    s2_head = ET.SubElement(
        root, 'mxCell', id="TR_S2_HEAD",
        value="<b>Language Model Head</b><br/>Dự đoán xác suất từ vựng tiếp theo<br/>Teacher Forcing &bull; Cross-Entropy Loss",
        style=styles['caption_sub'], vertex="1", parent="1"
    )
    add_geometry(s2_head, x=225, y=535, width=235, height=55)

    s2_eval = ET.SubElement(
        root, 'mxCell', id="TR_S2_EVAL",
        value="<b>Validation &amp; Checkpointing</b><br/>Đánh giá chất lượng sinh câu trên GT spots<br/>Lưu mô hình tốt nhất qua 15 epochs",
        style=styles['caption_sub'], vertex="1", parent="1"
    )
    add_geometry(s2_eval, x=480, y=535, width=235, height=55)

    s2_ckpt = ET.SubElement(
        root, 'mxCell', id="TR_S2_CKPT",
        value="<b>Trained Captioning Model M<sub>capt</sub> (models/.../caption/model.pth.tar)</b><br/>(Mô hình sinh câu hoàn chỉnh &rarr; <b>Nạp xuống Luồng Thực Nghiệm</b>)",
        style=styles['output'], vertex="1", parent="1"
    )
    add_geometry(s2_ckpt, x=125, y=615, width=670, height=55)

    # --- STAGE 03: ACTION SPOTTING TRAINING (RIGHT COLUMN) ---
    st3_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=24;horizontal=1;"
        "fillColor=#F0F9FF;strokeColor=#0284C7;strokeWidth=1.5;rounded=1;arcSize=4;"
        "fontColor=#0369A1;fontSize=11;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    st3_cell = ET.SubElement(root, 'mxCell', id="ST3", value="GIAI ĐOẠN 03 &middot; HUẤN LUYỆN MÔ HÌNH ĐỊNH VỊ MỐC SỰ KIỆN (ACTION SPOTTING TRAINING &middot; 15 EPOCHS)", style=st3_style, vertex="1", parent="1")
    add_geometry(st3_cell, x=875, y=305, width=800, height=470)

    s3_data = ET.SubElement(
        root, 'mxCell', id="TR_S3_DATA",
        value="<b>Match-wide Sliding Windows</b><br/>Cửa sổ trượt 30s trên toàn bộ trận đấu<br/>Nhãn mốc sự kiện (17 Action Classes)",
        style=styles['input'], vertex="1", parent="1"
    )
    add_geometry(s3_data, x=895, y=345, width=230, height=65)

    s3_enc = ET.SubElement(
        root, 'mxCell', id="TR_S3_ENC",
        value="<b>Visual Encoder (Khởi tạo từ W<sub>enc</sub>)</b><br/>Linear Projection + Q-Former<br/>Output: 8 Visual Tokens [B, 8, 768]",
        style=styles['feature'], vertex="1", parent="1"
    )
    add_geometry(s3_enc, x=1150, y=345, width=240, height=65)

    s3_norm = ET.SubElement(
        root, 'mxCell', id="TR_S3_NORM",
        value="<b>Sequence Pooling &amp; LayerNorm</b><br/>Lấy trung bình 8 tokens &rarr; Vector 768-d<br/>Chuẩn hóa đặc trưng qua LayerNorm",
        style=styles['spot'], vertex="1", parent="1"
    )
    add_geometry(s3_norm, x=1415, y=345, width=240, height=65)

    # Sub-Swimlane: Spotting Classifier Head
    s3_head_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=20;horizontal=1;"
        "fillColor=#F0F9FF;strokeColor=#38BDF8;strokeWidth=1.5;rounded=1;arcSize=6;"
        "fontColor=#0C4A6E;fontSize=10;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    s3_head = ET.SubElement(root, 'mxCell', id="TR_S3_HEAD_SWIM", value="ĐẦU DÒ MỐC THỜI GIAN &amp; PHÂN LOẠI ĐA LỚP (MULTI-CLASS SOFTMAX HEAD)", style=s3_head_style, vertex="1", parent="1")
    add_geometry(s3_head, x=895, y=425, width=760, height=270)

    s3_mlp = ET.SubElement(
        root, 'mxCell', id="TR_S3_MLP",
        value="<b>Hidden Projection MLP</b><br/>Linear(768 &rarr; 32) + ReLU<br/>Rút gọn chiều biểu diễn",
        style=styles['spot_sub'], vertex="1", parent="1"
    )
    add_geometry(s3_mlp, x=915, y=460, width=225, height=60)

    s3_multi = ET.SubElement(
        root, 'mxCell', id="TR_S3_MULTI",
        value="<b>Multi-Class Output Layer</b><br/>Linear(32 &rarr; 18 Classes)<br/>17 Hành động + 1 Lớp nền (Background)",
        style=styles['spot_sub'], vertex="1", parent="1"
    )
    add_geometry(s3_multi, x=1160, y=460, width=225, height=60)

    s3_softmax = ET.SubElement(
        root, 'mxCell', id="TR_S3_SOFTMAX",
        value="<b>Multi-Class Softmax Loss</b><br/>Phân biệt rạch ròi từng loại hành động<br/><b>(Thay thế phân loại nhị phân)</b>",
        style=styles['spot_sub'], vertex="1", parent="1"
    )
    add_geometry(s3_softmax, x=1405, y=460, width=230, height=60)

    s3_eval = ET.SubElement(
        root, 'mxCell', id="TR_S3_EVAL",
        value="<b>Spotting Evaluation &amp; Checkpointing</b><br/>Đánh giá trung bình mAP tại dung sai 5s, 30s, 60s<br/>Lưu mô hình tốt nhất qua 15 epochs",
        style=styles['spot_sub'], vertex="1", parent="1"
    )
    add_geometry(s3_eval, x=1115, y=535, width=320, height=55)

    s3_ckpt = ET.SubElement(
        root, 'mxCell', id="TR_S3_CKPT",
        value="<b>Trained Spotting Model M<sub>spot</sub> (models/.../spotting/model.pth.tar)</b><br/>(Mô hình dò mốc thời gian hoàn chỉnh &rarr; <b>Nạp xuống Luồng Thực Nghiệm</b>)",
        style=styles['output'], vertex="1", parent="1"
    )
    add_geometry(s3_ckpt, x=940, y=615, width=670, height=55)

    # ==========================================
    # SECTION B: END-TO-END INFERENCE & EXPERIMENTAL EVALUATION
    # ==========================================
    sec_inf_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=28;horizontal=1;"
        "fillColor=#FFFBEB;strokeColor=#D97706;strokeWidth=2;rounded=1;arcSize=4;"
        "fontColor=#78350F;fontSize=13;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    sec_inf = ET.SubElement(root, 'mxCell', id="SEC_INF", value="PHẦN B &middot; LUỒNG THỰC NGHIỆM &amp; SUY LUẬN KIỂM THỬ TRÊN TRẬN ĐẤU MỚI (END-TO-END INFERENCE &amp; BENCHMARK EVALUATION)", style=sec_inf_style, vertex="1", parent="1")
    add_geometry(sec_inf, x=40, y=815, width=1660, height=580)

    # Step 1: Test Match Input
    inf_in = ET.SubElement(
        root, 'mxCell', id="INF_INPUT",
        value="<b>Bước 1 &middot; Trận Đấu Kiểm Thử</b><br/>Untrimmed Match Video Features<br/>Baidu Embeddings &middot; 8576-d @ 1 fps<br/><i>(Trận đấu mới chưa hề cắt gọt)</i>",
        style=styles['input'], vertex="1", parent="1"
    )
    add_geometry(inf_in, x=65, y=870, width=210, height=85)

    # Step 2: Temporal Sliding Windows
    inf_slide = ET.SubElement(
        root, 'mxCell', id="INF_SLIDE",
        value="<b>Bước 2 &middot; Cửa Sổ Trượt Thời Gian</b><br/>Quét toàn trận bằng cửa sổ 30s<br/>Bước nhảy trượt = 1 giây (Stride=1s)<br/>Bao phủ toàn bộ 90 phút thi đấu",
        style=styles['input'], vertex="1", parent="1"
    )
    add_geometry(inf_slide, x=300, y=870, width=215, height=85)

    # Step 3: Spotting Inference
    inf_spot = ET.SubElement(
        root, 'mxCell', id="INF_SPOT",
        value="<b>Bước 3 &middot; Định Vị Mốc Sự Kiện</b><br/><b>Mô hình Spotting đã huấn luyện M<sub>spot</sub></b><br/>VideoEncoder + MLP Head<br/>Tính xác suất Multi-Class Softmax",
        style=styles['spot'], vertex="1", parent="1"
    )
    add_geometry(inf_spot, x=540, y=870, width=225, height=85)

    # Step 4: High-Confidence NMS Filter
    inf_nms = ET.SubElement(
        root, 'mxCell', id="INF_NMS",
        value="<b>Bước 4 &middot; Lọc Bỏ Báo Động Giả</b><br/><b>Ngưỡng tin cậy khắt khe: Score &ge; 0.7</b><br/>Non-Maximum Suppression (30s Window)<br/><b>Tập mốc sự kiện chuẩn: P = {t₀, t₁, ..., tₙ}</b>",
        style=styles['proposal'], vertex="1", parent="1"
    )
    add_geometry(inf_nms, x=790, y=870, width=250, height=85)

    # Step 5: Event Context Windowing
    inf_window = ET.SubElement(
        root, 'mxCell', id="INF_WINDOW",
        value="<b>Bước 5 &middot; Cắt Ngữ Cảnh Pha Bóng</b><br/>Trích xuất đoạn đặc trưng 30 giây<br/>quanh từng mốc: [t<sub>i</sub> &minus; 15s, t<sub>i</sub> + 15s]<br/>Cung cấp ngữ cảnh trước &amp; sau",
        style=styles['feature'], vertex="1", parent="1"
    )
    add_geometry(inf_window, x=1065, y=870, width=225, height=85)

    # Step 6: Caption Generation Inference
    inf_capt = ET.SubElement(
        root, 'mxCell', id="INF_CAPT",
        value="<b>Bước 6 &middot; Tự Động Sinh Câu Bình Luận</b><br/><b>Mô hình Captioning đã huấn luyện M<sub>capt</sub></b><br/>8 Visual Prefix Tokens + nanoGPT<br/><b>Greedy Autoregressive Sampling (top-k=1)</b>",
        style=styles['caption'], vertex="1", parent="1"
    )
    add_geometry(inf_capt, x=1315, y=870, width=250, height=85)

    # Step 7: Output Results
    inf_out = ET.SubElement(
        root, 'mxCell', id="INF_OUT",
        value="<b>Bước 7 &middot; Bản Bình Luận Hoàn Chỉnh</b><br/>Danh sách cặp mốc thời gian &amp; lời bình:<br/><i>00:14:22 &rarr; [PLAYER] strikes a shot...</i><br/><i>00:32:05 &rarr; A yellow card is shown...</i>",
        style=styles['output'], vertex="1", parent="1"
    )
    add_geometry(inf_out, x=1315, y=990, width=250, height=90)

    # Step 8: Official Benchmark Evaluation Card
    eval_card = ET.SubElement(
        root, 'mxCell', id="INF_EVAL_CARD",
        value="<b>Bước 8 &middot; Đánh Giá Thực Nghiệm Chính Thức (Official Benchmark Evaluation)</b><br/>"
              "Thư viện chuẩn <code>SoccerNet.Evaluation (evaluate_dvc)</code> đối chiếu với lời bình luận thực tế tại sai số thời gian 30 giây:<br/>"
              "&bull; <b>METEOR@30s = 27.08</b> (Điểm số cao nhất bảng xếp hạng toàn cầu &bull; Vượt Baseline 19.17 và hạng nhì 21.25)<br/>"
              "&bull; <b>BLEU-1 = 44.08</b> &nbsp;|&nbsp; <b>BLEU-2 = 25.13</b> &nbsp;|&nbsp; <b>CIDEr = 28.51</b>",
        style="rounded=1;whiteSpace=wrap;html=1;fontFamily=Segoe UI;fontSize=11;fillColor=#FEF9C3;strokeColor=#CA8A04;fontColor=#713F12;strokeWidth=2;fontStyle=1;",
        vertex="1", parent="1"
    )
    add_geometry(eval_card, x=65, y=995, width=1225, height=85)

    # Winner Gold Ribbon
    winner_ribbon = ET.SubElement(
        root, 'mxCell', id="WINNER_RIBBON",
        value="<b>🏆 WINNER &middot; SOCCERNET 2024 DENSE VIDEO CAPTIONING CHALLENGE (DeLTA Lab)</b><br/>"
              "Giải pháp Vô địch thế giới nhờ kết hợp: Tiền huấn luyện phân loại + BLIP-2 Q-Former Visual Prefix + Fine-tuning End-to-End GPT-2 + Lọc NMS &ge; 0.7",
        style="rounded=1;whiteSpace=wrap;html=1;fontFamily=Segoe UI;fontSize=12;fillColor=#FEF08A;strokeColor=#CA8A04;fontColor=#854D0E;strokeWidth=2.5;fontStyle=1;",
        vertex="1", parent="1"
    )
    add_geometry(winner_ribbon, x=65, y=1115, width=1500, height=50)

    # ==========================================
    # EDGES & CONNECTORS
    # ==========================================
    edge_style = "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;strokeWidth=2;"
    arrow_green = edge_style + "strokeColor=#16A34A;"
    arrow_purple = edge_style + "strokeColor=#8B5CF6;"
    arrow_blue = edge_style + "strokeColor=#0284C7;"
    arrow_amber = edge_style + "strokeColor=#D97706;"
    arrow_interstage = edge_style + "strokeColor=#DC2626;strokeWidth=2.5;"
    arrow_param = "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;strokeWidth=2;dashed=1;dashPattern=6 4;strokeColor=#2563EB;fontFamily=Segoe UI;fontSize=10;fontColor=#1E3A8A;"

    def add_edge(edge_id, source_id, target_id, style_str, value="", points=None):
        attribs = {
            'id': edge_id, 'edge': "1", 'parent': "1",
            'source': source_id, 'target': target_id,
            'style': style_str
        }
        if value:
            attribs['value'] = value
        edge_elem = ET.SubElement(root, 'mxCell', attribs)
        geom = ET.SubElement(edge_elem, 'mxGeometry', {'as': 'geometry', 'relative': "1"})
        if points:
            arr = ET.SubElement(geom, 'Array', {'as': 'points'})
            for px, py in points:
                ET.SubElement(arr, 'mxPoint', {'x': str(px), 'y': str(py)})
        return edge_elem

    # Section A - Global to Stage 1
    add_edge("e_glob_s1", "TR_GLOBAL_FEAT", "TR_S1_CLIP", arrow_green, "Features", points=[(185, 127), (185, 175)])

    # Section A - Stage 01 Pipeline
    add_edge("e1_1", "TR_S1_CLIP", "TR_S1_PROJ", arrow_green, "8576-d")
    add_edge("e1_2", "TR_S1_PROJ", "TR_S1_QFORM", arrow_green, "768-d")
    add_edge("e1_3", "TR_S1_QFORM", "TR_S1_POOL", arrow_green, "8 Tokens")
    add_edge("e1_4", "TR_S1_POOL", "TR_S1_HEAD", arrow_green, "Vector 768-d")
    add_edge("e1_5", "TR_S1_HEAD", "TR_S1_WEIGHTS", arrow_green, "Save Weights")

    # Section A - Parameter transfer lines from Stage 1 Checkpoint to Stage 2 and Stage 3
    add_edge("e_param_s1_s2", "TR_S1_WEIGHTS", "TR_S2_ENC", arrow_param,
             "Nạp weights_encoder W_enc (Transfer Learning)",
             points=[(1495, 250), (1495, 275), (450, 275), (450, 345)])

    add_edge("e_param_s1_s3", "TR_S1_WEIGHTS", "TR_S3_ENC", arrow_param,
             "Nạp weights_encoder W_enc (Transfer Learning)",
             points=[(1495, 250), (1495, 275), (1270, 275), (1270, 345)])

    # Section A - Stage 02 Pipeline
    add_edge("e2_1", "TR_S2_DATA", "TR_S2_ENC", arrow_purple, "GT Clips")
    add_edge("e2_2", "TR_S2_ENC", "TR_S2_ADAPT", arrow_purple, "8 Tokens")
    add_edge("e2_3", "TR_S2_ADAPT", "TR_S2_PREFIX", arrow_purple, "Projected", points=[(715, 410), (715, 440), (217, 440), (217, 460)])
    add_edge("e2_4", "TR_S2_PREFIX", "TR_S2_POS", arrow_purple, "Concat")
    add_edge("e2_5", "TR_S2_POS", "TR_S2_BLOCKS", arrow_purple, "Pos Emb")
    add_edge("e2_6", "TR_S2_BLOCKS", "TR_S2_HEAD", arrow_purple, "Hidden", points=[(707, 520), (707, 528), (342, 528), (342, 535)])
    add_edge("e2_7", "TR_S2_HEAD", "TR_S2_EVAL", arrow_purple, "Logits")
    add_edge("e2_8", "TR_S2_EVAL", "TR_S2_CKPT", arrow_purple, "Save Best Model", points=[(597, 590), (597, 602), (460, 602), (460, 615)])

    # Section A - Stage 03 Pipeline
    add_edge("e3_1", "TR_S3_DATA", "TR_S3_ENC", arrow_blue, "Full Clips")
    add_edge("e3_2", "TR_S3_ENC", "TR_S3_NORM", arrow_blue, "8 Tokens")
    add_edge("e3_3", "TR_S3_NORM", "TR_S3_MLP", arrow_blue, "Normalized", points=[(1535, 410), (1535, 440), (1027, 440), (1027, 460)])
    add_edge("e3_4", "TR_S3_MLP", "TR_S3_MULTI", arrow_blue, "Hidden")
    add_edge("e3_5", "TR_S3_MULTI", "TR_S3_SOFTMAX", arrow_blue, "Logits")
    add_edge("e3_6", "TR_S3_SOFTMAX", "TR_S3_EVAL", arrow_blue, "Loss", points=[(1520, 520), (1520, 528), (1275, 528), (1275, 535)])
    add_edge("e3_7", "TR_S3_EVAL", "TR_S3_CKPT", arrow_blue, "Save Best Model", points=[(1275, 590), (1275, 602), (1275, 615)])

    # ==========================================
    # BRIDGING SECTION A (TRAINED MODELS) DOWN TO SECTION B (INFERENCE STEPS)
    # ==========================================
    # 1. Spotting Checkpoint down to Step 3 Spotting Inference
    add_edge("e_train_spot_to_inf", "TR_S3_CKPT", "INF_SPOT", arrow_interstage,
             "Nạp mô hình Spotting đã huấn luyện M_spot",
             points=[(1275, 670), (1275, 760), (652, 760), (652, 870)])

    # 2. Captioning Checkpoint down to Step 6 Captioning Inference
    add_edge("e_train_capt_to_inf", "TR_S2_CKPT", "INF_CAPT", arrow_interstage,
             "Nạp mô hình Captioning đã huấn luyện M_capt",
             points=[(460, 670), (460, 760), (1440, 760), (1440, 870)])

    # ==========================================
    # SECTION B - INFERENCE PIPELINE STEP BY STEP
    # ==========================================
    add_edge("e_inf_1", "INF_INPUT", "INF_SLIDE", arrow_amber, "90-min Features")
    add_edge("e_inf_2", "INF_SLIDE", "INF_SPOT", arrow_amber, "30s Windows")
    add_edge("e_inf_3", "INF_SPOT", "INF_NMS", arrow_amber, "Softmax Probabilities")
    add_edge("e_inf_4", "INF_NMS", "INF_WINDOW", arrow_amber, "Verified Anchors {t_i}")
    add_edge("e_inf_5", "INF_WINDOW", "INF_CAPT", arrow_amber, "Context Clips")
    add_edge("e_inf_6", "INF_CAPT", "INF_OUT", arrow_amber, "Generated Text")
    add_edge("e_inf_7", "INF_OUT", "INF_EVAL_CARD", arrow_amber, "Evaluate DVC", points=[(1315, 1037), (1290, 1037)])

    # Write output to deltalab.drawio
    output_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "deltalab.drawio"
    )

    xml_str = ET.tostring(mxfile, encoding='utf-8')
    pretty_xml = minidom.parseString(xml_str).toprettyxml(indent="    ")
    cleaned_xml = "\n".join([line for line in pretty_xml.split("\n") if line.strip()])

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(cleaned_xml)

    print(f"Successfully generated: {output_path}")


if __name__ == "__main__":
    build_diagram()
