"""
build_oppo_drawio.py

Generates oppo.drawio representing the OPPO (SoccerNet 2023 Winner)
Dense Video Captioning architecture diagram based strictly on 2411.00882v1.pdf
and the exact visual-language dual-stream decoding pipeline.

Phases:
  PHASE 01: EVENT LOCALIZATION & PROPOSAL GENERATION (Định vị sự kiện trên video 90 phút)
  PHASE 02: DUAL-STREAM FEATURE ENCODING (Luồng thị giác ViT + Perceiver Resampler & Luồng ngôn ngữ BERT)
  PHASE 03: PARALLEL MULTI-MODEL DECODING & CAPTION GENERATION (Causal Masked Self-Attn + Cross-Attn với Visual Latents làm Key/Value)
  PHASE 04: POST-PROCESSING, DUAL FILTERING & LLM FUSION (Central Dedup -> VideoCLIP Threshold 0.875 -> Vicuna-7B Fusion -> Final Commentaries)
"""

import os
import xml.etree.ElementTree as ET
from xml.dom import minidom


def create_drawio_xml(diagram_name="OPPO SoccerNet-Caption Architecture (2023 Winner)", width=1750, height=1280):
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
        'phase1': base_style + "fillColor=#DCFCE7;strokeColor=#16A34A;fontColor=#14532D;strokeWidth=1.5;",
        'phase2_vis': base_style + "fillColor=#DBEAFE;strokeColor=#2563EB;fontColor=#1E3A8A;strokeWidth=1.5;",
        'phase2_res': base_style + "fillColor=#EEF2FF;strokeColor=#6366F1;fontColor=#312E81;strokeWidth=1.5;fontStyle=1;",
        'phase2_txt': base_style + "fillColor=#F1F5F9;strokeColor=#475569;fontColor=#0F172A;strokeWidth=1.5;",
        'phase3_dec': base_style + "fillColor=#FAF5FF;strokeColor=#9333EA;fontColor=#581C87;strokeWidth=1.5;",
        'phase3_cross': base_style + "fillColor=#F3E8FF;strokeColor=#A855F7;fontColor=#4C1D95;strokeWidth=2;fontStyle=1;",
        'phase3_ens': base_style + "fillColor=#FDF4FF;strokeColor=#C026D3;fontColor=#701A75;strokeWidth=1.5;",
        'phase4': base_style + "fillColor=#FEF3C7;strokeColor=#D97706;fontColor=#78350F;strokeWidth=1.5;",
        'output': base_style + "fillColor=#FEF9C3;strokeColor=#CA8A04;fontColor=#713F12;strokeWidth=2;fontStyle=1;fontSize=12;"
    }

    # Main Title
    title_cell = ET.SubElement(
        root, 'mxCell', id="TITLE",
        value="<b>OPPO Dense Video Captioning Architecture (SoccerNet 2023 Winner)</b><br/>"
              "<font style='font-size:11px;font-weight:normal;color:#475569;'>Complete End-to-End Pipeline: "
              "Event Localization &rarr; Dual-Stream Encoding (Perceiver Resampler &amp; BERT) &rarr; Cross-Attention Multi-Model Decoding &rarr; Dual Filtering &amp; LLM Fusion</font>",
        style="text;html=1;align=center;verticalAlign=middle;whiteSpace=wrap;rounded=0;fontSize=15;fontFamily=Segoe UI;fontColor=#0F172A;",
        vertex="1", parent="1"
    )
    add_geometry(title_cell, x=40, y=10, width=1660, height=40)

    # ==========================================
    # PHASE 01: EVENT LOCALIZATION & PROPOSAL GENERATION
    # ==========================================
    p1_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=26;horizontal=1;"
        "fillColor=#F0FDF4;strokeColor=#16A34A;strokeWidth=2;rounded=1;arcSize=4;"
        "fontColor=#14532D;fontSize=12;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    p1_cell = ET.SubElement(root, 'mxCell', id="P1", value="PHASE 01 &middot; EVENT LOCALIZATION &amp; PROPOSAL GENERATION (ĐỊNH VỊ MỐC SỰ KIỆN TR&Ecirc;N VIDEO 90 PH&Uacute;T)", style=p1_style, vertex="1", parent="1")
    add_geometry(p1_cell, x=40, y=60, width=1660, height=170)

    # 1. Untrimmed Video
    v_cell = ET.SubElement(
        root, 'mxCell', id="P1_V",
        value="<b>Untrimmed Soccer Match</b><br/>Full Broadcast Match (90 Mins)<br/>720p @ 25 fps &middot; Continuous Stream",
        style=styles['input'], vertex="1", parent="1"
    )
    add_geometry(v_cell, x=65, y=105, width=220, height=85)

    # 2. Multi-size Sliding Windows
    msw_cell = ET.SubElement(
        root, 'mxCell', id="P1_MSW",
        value="<b>Multi-size Sliding Windows</b><br/>Multi-scale Temporal Scanning<br/>Short bursts (shots) &amp;<br/>extended plays (counter-attacks)",
        style=styles['phase1'], vertex="1", parent="1"
    )
    add_geometry(msw_cell, x=345, y=105, width=240, height=85)

    # 3. Motion / Dynamic Analysis
    mot_cell = ET.SubElement(
        root, 'mxCell', id="P1_MOT",
        value="<b>Temporal Proposal Generation</b><br/>Visual Motion Dynamics Analysis<br/>Detects rapid action scene changes",
        style=styles['phase1'], vertex="1", parent="1"
    )
    add_geometry(mot_cell, x=645, y=105, width=240, height=85)

    # 4. Proposal Classification (Dead-ball removal)
    cls_cell = ET.SubElement(
        root, 'mxCell', id="P1_CLS",
        value="<b>Proposal Classification</b><br/>Binary filter removes dead-ball intervals<br/>(discards player idling &amp; restarts)",
        style=styles['phase1'], vertex="1", parent="1"
    )
    add_geometry(cls_cell, x=945, y=105, width=240, height=85)

    # 5. Candidate Proposal Timestamps
    cand_cell = ET.SubElement(
        root, 'mxCell', id="P1_CAND",
        value="<b>Candidate Event Timestamps</b><br/><b>&Pscr;<sub>prop</sub> = {t&sub1;, t&sub2;, ..., t<sub>M</sub>}</b><br/>Focal Action Anchor Points",
        style=styles['output'], vertex="1", parent="1"
    )
    add_geometry(cand_cell, x=1245, y=105, width=230, height=85)

    # ==========================================
    # PHASE 02: DUAL-STREAM FEATURE ENCODING (VISUAL & LANGUAGE)
    # ==========================================
    p2_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=26;horizontal=1;"
        "fillColor=#F8FAFC;strokeColor=#2563EB;strokeWidth=2;rounded=1;arcSize=4;"
        "fontColor=#1E3A8A;fontSize=12;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    p2_cell = ET.SubElement(root, 'mxCell', id="P2", value="PHASE 02 &middot; DUAL-STREAM FEATURE ENCODING (LUỒNG THỊ GI&Aacute;C &amp; LUỒNG NG&Ocirc;N NGỮ)", style=p2_style, vertex="1", parent="1")
    add_geometry(p2_cell, x=40, y=250, width=1660, height=255)

    # --- Sub-stream 1: Visual Stream (Left) ---
    vis_swim_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=22;horizontal=1;"
        "fillColor=#EFF6FF;strokeColor=#3B82F6;strokeWidth=1.5;rounded=1;arcSize=6;"
        "fontColor=#1E40AF;fontSize=11;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    vis_swim = ET.SubElement(root, 'mxCell', id="P2_VIS_SWIM", value="LUỒNG THỊ GI&Aacute;C (VISUAL STREAM &middot; TR&Iacute;CH XUẤT &amp; N&Eacute;N ĐẶC TRƯNG TỪ 32 KHUNG H&Igrave;NH)", style=vis_swim_style, vertex="1", parent="1")
    add_geometry(vis_swim, x=65, y=285, width=1035, height=205)

    # 1. 32-frame Video Input
    v32_cell = ET.SubElement(
        root, 'mxCell', id="P2_V32",
        value="<b>32-frame Video Input</b><br/>Context Clip [t<sub>i</sub> &minus; 16s, t<sub>i</sub> + 16s]<br/>Sample 32 Frames @ 1 fps<br/>Random Resized Crop (256&times;256)",
        style=styles['input'], vertex="1", parent="1"
    )
    add_geometry(v32_cell, x=85, y=345, width=200, height=85)

    # 2. Vision Encoder (ViT)
    vit_cell = ET.SubElement(
        root, 'mxCell', id="P2_VIT",
        value="<b>Vision Encoder (ViT)</b><br/>Visual Transformer (Base / Large)<br/>Patch Size: 16&times;16 pixels<br/>Tensor: [B &times; 32, 256, D]",
        style=styles['phase2_vis'], vertex="1", parent="1"
    )
    add_geometry(vit_cell, x=315, y=345, width=210, height=85)

    # 3. Temporal Embedding
    te_cell = ET.SubElement(
        root, 'mxCell', id="P2_TE",
        value="<b>Temporal Embedding</b><br/>Injects 1D frame order<br/>Tensor: [B, 32 &times; 256, D]<br/>= <b>8192 visual tokens</b>",
        style=styles['phase2_vis'], vertex="1", parent="1"
    )
    add_geometry(te_cell, x=555, y=345, width=210, height=85)

    # 4. Perceiver Resampler
    res_cell = ET.SubElement(
        root, 'mxCell', id="P2_RES",
        value="<b>Perceiver Resampler</b><br/>Learned Latent Queries &bull; Cross-Attn<br/>Nén 8192 tokens &rarr; <b>N<sub>query</sub> Latents</b><br/>Tensor: [B, N<sub>query</sub>, D]",
        style=styles['phase2_res'], vertex="1", parent="1"
    )
    add_geometry(res_cell, x=795, y=340, width=285, height=95)

    # --- Sub-stream 2: Language Stream (Right) ---
    txt_swim_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=22;horizontal=1;"
        "fillColor=#F1F5F9;strokeColor=#64748B;strokeWidth=1.5;rounded=1;arcSize=6;"
        "fontColor=#0F172A;fontSize=11;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    txt_swim = ET.SubElement(root, 'mxCell', id="P2_TXT_SWIM", value="LUỒNG NG&Ocirc;N NGỮ (LANGUAGE STREAM &middot; MÃ H&Oacute;A PROMPT QUA BERT)", style=txt_swim_style, vertex="1", parent="1")
    add_geometry(txt_swim, x=1130, y=285, width=545, height=205)

    prompt_cell = ET.SubElement(
        root, 'mxCell', id="P2_PROMPT",
        value="<b>Text Prompt (C&acirc;u nhắc)</b><br/><i>&ldquo;a soccer match video showing...&rdquo;</i><br/>Conditioning sports prefix",
        style=styles['phase2_txt'], vertex="1", parent="1"
    )
    add_geometry(prompt_cell, x=1155, y=345, width=225, height=85)

    bert_cell = ET.SubElement(
        root, 'mxCell', id="P2_BERT",
        value="<b>Text Encoder (BERT)</b><br/>Pre-trained BERT-Base Encoder<br/>Mã hóa token ngôn ngữ từ Prompt<br/>Output: <b>Language Feature Tokens</b>",
        style=styles['phase2_txt'], vertex="1", parent="1"
    )
    add_geometry(bert_cell, x=1415, y=345, width=235, height=85)

    # ==========================================
    # PHASE 03: PARALLEL MULTI-MODEL DECODING & CAPTION GENERATION
    # ==========================================
    p3_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=26;horizontal=1;"
        "fillColor=#FAF5FF;strokeColor=#9333EA;strokeWidth=2;rounded=1;arcSize=4;"
        "fontColor=#581C87;fontSize=12;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    p3_cell = ET.SubElement(root, 'mxCell', id="P3", value="PHASE 03 &middot; PARALLEL MULTI-MODEL DECODING &amp; CAPTION GENERATION (BỘ GIẢI MÃ TRANSFORMER ĐA M&Ocirc; H&Igrave;NH SONG SONG)", style=p3_style, vertex="1", parent="1")
    add_geometry(p3_cell, x=40, y=530, width=1660, height=365)

    # Detailed Transformer Decoder Internal Swimlane
    dec_int_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=22;horizontal=1;"
        "fillColor=#FAF5FF;strokeColor=#A855F7;strokeWidth=1.5;rounded=1;arcSize=6;"
        "fontColor=#581C87;fontSize=11;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    dec_int = ET.SubElement(root, 'mxCell', id="P3_DEC_INT", value="KIẾN TR&Uacute;C B&Ecirc;N TRONG CỦA MỖI TẦNG TRANSFORMER DECODER (AUTOREGRESSIVE DECODING)", style=dec_int_style, vertex="1", parent="1")
    add_geometry(dec_int, x=65, y=575, width=720, height=300)

    # 1. Causal Masked Self-Attention
    self_attn_cell = ET.SubElement(
        root, 'mxCell', id="P3_SELF_ATTN",
        value="<b>Causal Masked Self-Attention</b><br/>Chỉ nhìn v&agrave;o c&aacute;c từ ngữ đ&atilde; sinh ra trước đ&oacute; (y<sub>&lt;t</sub>)<br/>&bull; Tự hồi quy (Autoregressive word generation)<br/>&bull; Ngăn nh&igrave;n trộm c&aacute;c từ tương lai",
        style=styles['phase3_dec'], vertex="1", parent="1"
    )
    add_geometry(self_attn_cell, x=95, y=625, width=285, height=85)

    # 2. Cross-Attention Layer (The Key/Value binding)
    cross_attn_cell = ET.SubElement(
        root, 'mxCell', id="P3_CROSS_ATTN",
        value="<b>Multi-Head Cross-Attention Layer</b><br/><b>Key &amp; Value (K, V):</b> Nhận từ <b>Perceiver Resampler</b> (Visual Latents)<br/><b>Query (Q):</b> Nhận từ chuỗi token từ ngữ đang sinh<br/>&rArr; Liên tục &ldquo;soi&rdquo; vào đặc trưng video để mô tả chính xác mắt thấy gì!",
        style=styles['phase3_cross'], vertex="1", parent="1"
    )
    add_geometry(cross_attn_cell, x=420, y=625, width=340, height=85)

    # 3. Feed-Forward & Token Head
    ffn_dec_cell = ET.SubElement(
        root, 'mxCell', id="P3_FFN_DEC",
        value="<b>Feed-Forward &amp; Language Prediction Head</b><br/>Softmax phân phối từ vựng &rarr; Dự đoán từ tiếp theo w<sub>t</sub><br/>kèm theo <b>Confidence Score</b> cho toàn bộ câu",
        style=styles['phase3_dec'], vertex="1", parent="1"
    )
    add_geometry(ffn_dec_cell, x=240, y=745, width=360, height=65)

    # Autoregressive feedback loop annotation
    loop_note = ET.SubElement(
        root, 'mxCell', id="P3_LOOP_NOTE",
        value="<i>[Vòng lặp tự hồi quy: Ghép từ w<sub>t</sub> vào chuỗi y<sub>&lt;t</sub> &rarr; nạp lại Self-Attn cho đến token kết thúc [EOS]]</i>",
        style="text;html=1;align=center;verticalAlign=middle;whiteSpace=wrap;rounded=0;fontSize=10;fontColor=#6B21A8;fontStyle=2;",
        vertex="1", parent="1"
    )
    add_geometry(loop_note, x=150, y=835, width=540, height=25)

    # The 3 Parallel Model Families Swimlane
    models_swim_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=22;horizontal=1;"
        "fillColor=#FDF4FF;strokeColor=#C026D3;strokeWidth=1.5;rounded=1;arcSize=6;"
        "fontColor=#701A75;fontSize=11;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    models_swim = ET.SubElement(root, 'mxCell', id="P3_MODELS_SWIM", value="C&Aacute;C D&Ograve;NG M&Ocirc; H&Igrave;NH HUẤN LUYỆN CHẠY SONG SONG (PARALLEL ENSEMBLE)", style=models_swim_style, vertex="1", parent="1")
    add_geometry(models_swim, x=815, y=575, width=480, height=300)

    # Model 1: BLIP (Base + Large)
    blip_cell = ET.SubElement(
        root, 'mxCell', id="P3_M_BLIP",
        value="<b>1. Modified BLIP (Core Proposed)</b><br/>&bull; Phiên bản <b>ViT-Base</b> + Perceiver Resampler<br/>&bull; Phiên bản <b>ViT-Large</b> + Perceiver Resampler<br/>Xuất: <b>C<sub>i</sub><sup>BLIP-B</sup></b> &amp; <b>C<sub>i</sub><sup>BLIP-L</sup></b> + Confidence Scores",
        style=styles['phase3_ens'], vertex="1", parent="1"
    )
    add_geometry(blip_cell, x=835, y=615, width=440, height=75)

    # Model 2: BLIP-2
    blip2_cell = ET.SubElement(
        root, 'mxCell', id="P3_M_BLIP2",
        value="<b>2. BLIP-2 (ViT-Large Backbone)</b><br/>Tận dụng Q-Former học đa phương thức<br/>Xuất: <b>C<sub>i</sub><sup>BLIP-2</sup></b> + Confidence Score",
        style=styles['phase3_ens'], vertex="1", parent="1"
    )
    add_geometry(blip2_cell, x=835, y=705, width=440, height=70)

    # Model 3: Flamingo
    flam_cell = ET.SubElement(
        root, 'mxCell', id="P3_M_FLAM",
        value="<b>3. Flamingo (Visual-Language Model)</b><br/>Gated Cross-Attention ít mẫu (Few-shot learning)<br/>Xuất: <b>C<sub>i</sub><sup>Flamingo</sup></b> + Confidence Score",
        style=styles['phase3_ens'], vertex="1", parent="1"
    )
    add_geometry(flam_cell, x=835, y=790, width=440, height=70)

    # Multi-Model Candidate Pool Output Box
    pool_cell = ET.SubElement(
        root, 'mxCell', id="P3_POOL",
        value="<b>Multi-Model Candidate Pool</b><br/>Tập hợp các câu ứng viên kèm Confidence Score tại mốc t<sub>i</sub>:<br/>"
              "&bull; C<sub>i</sub><sup>BLIP-B</sup> (Score<sub>1</sub>)<br/>"
              "&bull; C<sub>i</sub><sup>BLIP-L</sup> (Score<sub>2</sub>)<br/>"
              "&bull; C<sub>i</sub><sup>BLIP-2</sup> (Score<sub>3</sub>)<br/>"
              "&bull; C<sub>i</sub><sup>Flamingo</sup> (Score<sub>4</sub>)",
        style=styles['output'], vertex="1", parent="1"
    )
    add_geometry(pool_cell, x=1330, y=640, width=340, height=160)

    # ==========================================
    # PHASE 04: POST-PROCESSING, DUAL FILTERING & LLM FUSION
    # ==========================================
    p4_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=26;horizontal=1;"
        "fillColor=#FFFBEB;strokeColor=#D97706;strokeWidth=2;rounded=1;arcSize=4;"
        "fontColor=#78350F;fontSize=12;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    p4_cell = ET.SubElement(root, 'mxCell', id="P4", value="PHASE 04 &middot; POST-PROCESSING, DUAL FILTERING &amp; LLM FUSION (HẬU XỬ L&Yacute;, LỌC PH&Ocirc;NG NỀN &amp; HỢP NHẤT LLM)", style=p4_style, vertex="1", parent="1")
    add_geometry(p4_cell, x=40, y=925, width=1660, height=275)

    # 1. Central De-duplication
    dedup_cell = ET.SubElement(
        root, 'mxCell', id="P4_DEDUP",
        value="<b>Central De-duplication</b><br/>Đếm số câu lặp liên tiếp ở các giây kề cận<br/>Chọn <b>middle sentence</b> (mốc trung vị)<br/>để ghim đúng tâm điểm của hành động",
        style=styles['phase4'], vertex="1", parent="1"
    )
    add_geometry(dedup_cell, x=65, y=985, width=250, height=95)

    # 2. VideoCLIP Background Filtering Sub-Swimlane
    vclip_swim_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=22;horizontal=1;"
        "fillColor=#FEF3C7;strokeColor=#D97706;strokeWidth=1.5;rounded=1;arcSize=6;"
        "fontColor=#78350F;fontSize=11;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    vclip_swim = ET.SubElement(root, 'mxCell', id="P4_VCLIP_SWIM", value="VIDEOCLIP BACKGROUND FILTERING (3 MODELS &amp; NGƯỠNG CHẶN 0.875)", style=vclip_swim_style, vertex="1", parent="1")
    add_geometry(vclip_swim, x=355, y=960, width=470, height=145)

    vclip_ens_cell = ET.SubElement(
        root, 'mxCell', id="P4_VCLIP_ENS",
        value="<b>3&times; VideoCLIP Models</b><br/>(Patch Emb, Pos Emb, Both)<br/>Tính độ tương đồng Video &ndash; Chữ",
        style=styles['phase4'], vertex="1", parent="1"
    )
    add_geometry(vclip_ens_cell, x=375, y=995, width=200, height=65)

    vclip_th_cell = ET.SubElement(
        root, 'mxCell', id="P4_VCLIP_TH",
        value="<b>Ngưỡng chặn Score &ge; 0.875</b><br/>Nếu Score &lt; 0.875 &rarr; <b>XÓA SỔ HOÀN TOÀN</b><br/>(Quét sạch bóng chết; +6.12% METEOR)",
        style=styles['phase4'], vertex="1", parent="1"
    )
    add_geometry(vclip_th_cell, x=605, y=995, width=205, height=65)

    # 3. Model Combination Strategy
    comb_cell = ET.SubElement(
        root, 'mxCell', id="P4_COMB",
        value="<b>Candidate Aggregation</b><br/>Tập hợp các câu đạt chuẩn<br/>Cân bằng điểm tin cậy qua Grid Search<br/>(Weights w&sub1;, w&sub2;, w&sub3;)",
        style=styles['phase4'], vertex="1", parent="1"
    )
    add_geometry(comb_cell, x=875, y=985, width=220, height=95)

    # 4. LLM Semantic Fusion: Vicuna-7B
    vicuna_cell = ET.SubElement(
        root, 'mxCell', id="P4_VICUNA",
        value="<b>Vicuna-7B LLM Semantic Fusion</b><br/>Đóng vai trò <b>Biên tập viên thể thao</b>:<br/>Đọc tất cả các câu ứng viên, gộp chi tiết đúng<br/>(ví dụ: phạt góc + thay người), viết lại câu duy nhất",
        style=styles['phase4'], vertex="1", parent="1"
    )
    add_geometry(vicuna_cell, x=1145, y=985, width=260, height=95)

    # 5. Final Output
    final_cell = ET.SubElement(
        root, 'mxCell', id="P4_FINAL",
        value="<b>Final Dense Commentaries</b><br/><b>&Cscr; = {(t&sub1;, C&sub1;), (t&sub2;, C&sub2;), ...}</b><br/>Quán quân SoccerNet 2023 DVC<br/>(METEOR: 26.66 &middot; CIDEr: 69.73)",
        style=styles['output'], vertex="1", parent="1"
    )
    add_geometry(final_cell, x=1445, y=985, width=220, height=95)

    # ==========================================
    # EDGES & CONNECTORS (HOÀN CHỈNH 100% CÁC LIÊN KẾT)
    # ==========================================
    edge_style = "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;strokeWidth=2;"
    arrow_green = edge_style + "strokeColor=#16A34A;"
    arrow_blue = edge_style + "strokeColor=#2563EB;"
    arrow_purple = edge_style + "strokeColor=#9333EA;"
    arrow_amber = edge_style + "strokeColor=#D97706;"
    arrow_interstage = edge_style + "strokeColor=#DC2626;strokeWidth=2.5;"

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

    # Phase 01 Internal
    add_edge("e1_1", "P1_V", "P1_MSW", arrow_green, "Stream")
    add_edge("e1_2", "P1_MSW", "P1_MOT", arrow_green, "Windows")
    add_edge("e1_3", "P1_MOT", "P1_CLS", arrow_green, "Proposals")
    add_edge("e1_4", "P1_CLS", "P1_CAND", arrow_green, "Active spots")

    # Inter-phase 01 -> 02: Candidate Timestamps trigger 32s clipping
    add_edge("e_p1_p2", "P1_CAND", "P2_V32", arrow_interstage,
             "Mốc thời gian {t_i}",
             points=[(1360, 240), (185, 240)])

    # Phase 02: Visual Stream
    add_edge("e2_vis_1", "P2_V32", "P2_VIT", arrow_blue, "32 Frames")
    add_edge("e2_vis_2", "P2_VIT", "P2_TE", arrow_blue, "Patch Tokens")
    add_edge("e2_vis_3", "P2_TE", "P2_RES", arrow_blue, "8192 Tokens")

    # Phase 02: Language Stream
    add_edge("e2_txt_1", "P2_PROMPT", "P2_BERT", arrow_purple, "Text Prompt")

    # Inter-phase 02 -> 03:
    # 1. Visual Latents from Perceiver Resampler -> Cross-Attention (Keys/Values)
    add_edge("e_vis_to_cross", "P2_RES", "P3_CROSS_ATTN", arrow_interstage,
             "Visual Latents (K, V)",
             points=[(937, 435), (937, 515), (590, 515), (590, 625)])

    # 2. Language Tokens from BERT -> Self-Attention & Decoder input
    add_edge("e_txt_to_self", "P2_BERT", "P3_SELF_ATTN", arrow_interstage,
             "Language Tokens (Prompt)",
             points=[(1532, 430), (1532, 515), (237, 515), (237, 625)])

    # 3. Visual Latents also feed to parallel models
    add_edge("e_vis_to_models", "P2_RES", "P3_MODELS_SWIM", "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;strokeWidth=1.5;strokeColor=#2563EB;dashed=1;",
             "Visual Latents",
             points=[(937, 435), (937, 515), (1055, 515), (1055, 575)])

    # Phase 03 Internal Decoder Pipeline:
    # Self-Attn -> Cross-Attn -> FFN Head
    add_edge("e3_dec_1", "P3_SELF_ATTN", "P3_CROSS_ATTN", arrow_purple, "Self-Attended")
    add_edge("e3_dec_2", "P3_CROSS_ATTN", "P3_FFN_DEC", arrow_purple, "Visual-Grounded",
             points=[(590, 710), (590, 725), (420, 725), (420, 745)])

    # Decoder internal connects into Models
    add_edge("e3_dec_to_models", "P3_DEC_INT", "P3_MODELS_SWIM", arrow_purple, "Decoder Architecture Applied")

    # All 3 model rows connect into Candidate Pool
    add_edge("e3_m1_pool", "P3_M_BLIP", "P3_POOL", arrow_purple, "BLIP-B & BLIP-L Captions", points=[(1275, 652), (1330, 652)])
    add_edge("e3_m2_pool", "P3_M_BLIP2", "P3_POOL", arrow_purple, "BLIP-2 Captions", points=[(1275, 740), (1330, 740)])
    add_edge("e3_m3_pool", "P3_M_FLAM", "P3_POOL", arrow_purple, "Flamingo Captions", points=[(1275, 825), (1330, 825)])

    # Inter-phase 03 -> 04: Candidate Pool feeds into Phase 04 Post-Processing
    add_edge("e_p3_p4", "P3_POOL", "P4_DEDUP", arrow_interstage,
             "Multi-Model Candidate Captions & Scores",
             points=[(1500, 800), (1500, 910), (190, 910), (190, 985)])

    # Phase 04 Internal
    add_edge("e4_1", "P4_DEDUP", "P4_VCLIP_ENS", arrow_amber, "Deduplicated Sentences")
    add_edge("e4_2", "P4_VCLIP_ENS", "P4_VCLIP_TH", arrow_amber, "Similarity Score")
    add_edge("e4_3", "P4_VCLIP_TH", "P4_COMB", arrow_amber, "Verified Pass")
    add_edge("e4_4", "P4_COMB", "P4_VICUNA", arrow_amber, "Candidates")
    add_edge("e4_5", "P4_VICUNA", "P4_FINAL", arrow_amber, "Fused Final Text")

    # Reference video feed from P2_V32 to VideoCLIP in Phase 04
    add_edge("e_v32_vclip", "P2_V32", "P4_VCLIP_ENS", "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;strokeWidth=1.5;strokeColor=#64748B;dashed=1;",
             "32s Video Clip",
             points=[(185, 430), (185, 495), (55, 495), (55, 915), (475, 915), (475, 995)])

    # Write output to oppo.drawio
    output_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "oppo.drawio"
    )

    xml_str = ET.tostring(mxfile, encoding='utf-8')
    pretty_xml = minidom.parseString(xml_str).toprettyxml(indent="    ")
    cleaned_xml = "\n".join([line for line in pretty_xml.split("\n") if line.strip()])

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(cleaned_xml)

    print(f"Successfully generated: {output_path}")


if __name__ == "__main__":
    build_diagram()
