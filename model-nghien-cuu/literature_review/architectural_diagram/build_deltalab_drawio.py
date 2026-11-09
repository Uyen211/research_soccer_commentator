"""
build_deltalab_drawio.py

Generates deltalab.drawio representing the DeLTA Lab (SoccerNet 2024 Winner)
Dense Video Captioning architecture diagram.

Strictly follows:
  1. 2304.drawio: Perfect visual symmetry between Spotting (01) and Captioning (02),
     explicit ES / EC (Feature Encoders), explicit AS / AC (Temporal Aggregators),
     PROJECTION sub-swimlane, DECODER sub-swimlane, and parameter transfer lines.
  2. deltalab/soccernet-caption-deltalab code:
     - Baidu pre-extracted 8576d features (NO raw video decoding)
     - Linear projection 8576d -> 768d
     - Q-Former pooling (4-layer Decoder, 8 query tokens)
     - Multi-class Softmax + NMS >= 0.7
     - End-to-End GPT-2 decoder with Visual Prefix Concatenation
"""

import os
import xml.etree.ElementTree as ET
from xml.dom import minidom


def create_drawio_xml(diagram_name="DeLTA Lab SoccerNet-Caption Architecture (2024 Winner)", width=1700, height=950):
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

    # 1. Base Styles identical to 2304.drawio
    base_style = "rounded=1;whiteSpace=wrap;html=1;fontFamily=Segoe UI;fontSize=11;arcSize=10;"
    styles = {
        'input': base_style + "fillColor=#E2E8F0;strokeColor=#64748B;fontColor=#1E293B;strokeWidth=1.5;",
        'feature': base_style + "fillColor=#DBEAFE;strokeColor=#2563EB;fontColor=#1E3A8A;strokeWidth=1.5;",
        'spot': base_style + "fillColor=#DCFCE7;strokeColor=#16A34A;fontColor=#14532D;strokeWidth=1.5;",
        'caption': base_style + "fillColor=#EDE9FE;strokeColor=#8B5CF6;fontColor=#4C1D95;strokeWidth=1.5;",
        'proposal': base_style + "fillColor=#FEF3C7;strokeColor=#D97706;fontColor=#78350F;strokeWidth=1.5;fontStyle=1;",
        'decoder': base_style + "fillColor=#F3E8FF;strokeColor=#9333EA;fontColor=#581C87;strokeWidth=1.5;"
    }

    # 2. Main Swimlanes (Strictly matching 2304.drawio)
    # SP: 01 · COMMENTARY SPOTTING
    sp_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=32;horizontal=1;"
        "fillColor=#F0FDF4;strokeColor=#16A34A;strokeWidth=2;rounded=1;arcSize=4;"
        "fontColor=#14532D;fontSize=13;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    sp_cell = ET.SubElement(root, 'mxCell', id="SP", value="01 · MULTI-CLASS COMMENTARY SPOTTING &amp; FILTERING", style=sp_style, vertex="1", parent="1")
    add_geometry(sp_cell, x=40, y=130, width=1580, height=190)

    # CP: 02 · COMMENTARY CAPTIONING
    cp_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=32;horizontal=1;"
        "fillColor=#F5F3FF;strokeColor=#8B5CF6;strokeWidth=2;rounded=1;arcSize=4;"
        "fontColor=#4C1D95;fontSize=13;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    cp_cell = ET.SubElement(root, 'mxCell', id="CP", value="02 · BLIP-2 Q-FORMER &amp; END-TO-END GPT-2 CAPTIONING", style=cp_style, vertex="1", parent="1")
    add_geometry(cp_cell, x=40, y=370, width=1580, height=520)

    # Sub-Swimlane: VIDEO-TO-LANGUAGE PROJECTION
    proj_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=26;horizontal=1;"
        "fillColor=#EFF6FF;strokeColor=#60A5FA;strokeWidth=1.5;rounded=1;arcSize=6;"
        "fontColor=#1E3A8A;fontSize=11;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    proj_cell = ET.SubElement(root, 'mxCell', id="PROJECTION", value="VIDEO-TO-LANGUAGE PROJECTION", style=proj_style, vertex="1", parent="1")
    add_geometry(proj_cell, x=725, y=430, width=180, height=260)

    # Sub-Swimlane: AUTOREGRESSIVE GPT-2 DECODER
    dec_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=26;horizontal=1;"
        "fillColor=#FAF5FF;strokeColor=#A78BFA;strokeWidth=1.5;rounded=1;arcSize=6;"
        "fontColor=#581C87;fontSize=11;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    dec_cell = ET.SubElement(root, 'mxCell', id="DECODER", value="AUTOREGRESSIVE GPT-2 DECODER (END-TO-END)", style=dec_style, vertex="1", parent="1")
    add_geometry(dec_cell, x=945, y=430, width=485, height=430)

    # 3. Node Definitions
    nodes = [
        # GLOBAL INPUT: Strictly Baidu Video Features (No raw video)
        ("FEAT", "<b>Pre-extracted Baidu Video Features</b><br/>Untrimmed Match · 1 fps · 8576-d<br/>(baidu_soccer_embeddings.npy)", "input", 60, 35, 250, 60),

        # ==========================================
        # SPOTTING BRANCH (01)
        # ==========================================
        ("VCLIP", "<b>Sliding Feature Windows</b><br/>30-second Windows · 1 fps<br/>Tensor: [B, 30, 8576]", "input", 70, 195, 170, 65),
        ("ES", "<b>Feature Encoder Eₛ</b><br/>Linear Projection (8576-d → 768-d)<br/>Frame Features · [B, 30, 768]", "feature", 280, 190, 180, 75),
        ("AS", "<b>Temporal Aggregator Aₛ</b><br/>Q-Former Pooling (Pre-trained)<br/>8 Queries · [B, 8, 768]", "spot", 500, 190, 180, 75),
        ("SH", "<b>Spotting Head S</b><br/>Linear Classifier Head<br/>17 Classes + 1 Background", "spot", 720, 195, 170, 65),
        ("PROB", "<b>Multi-Class Probabilities</b><br/>Softmax Normalization<br/>Action Confidences", "spot", 930, 195, 170, 65),
        ("LOC", "<b>Temporal Localization</b><br/>High-confidence NMS ≥ 0.7<br/>Window = 30 seconds", "spot", 1140, 190, 180, 75),
        ("PROP", "<b>Temporal Proposals</b><br/>Verified Anchors: t₀, t₁, ..., tₙ", "proposal", 1360, 195, 160, 65),

        # ==========================================
        # CAPTIONING BRANCH (02) - Perfectly Symmetric to 01
        # ==========================================
        ("CCLIP", "<b>Proposal-centered Clips</b><br/>30-second Context Window<br/>[B, 30, 8576] · Centered at tᵢ", "input", 70, 525, 170, 65),
        ("EC", "<b>Feature Encoder E꜀</b><br/>Linear Projection (8576-d → 768-d)<br/>Frame Features · [B, 30, 768]", "feature", 280, 520, 180, 75),
        ("AC", "<b>Temporal Aggregator A꜀</b><br/>Q-Former (BLIP-2)<br/>8 Queries · [B, 8, 768]<br/>Cross-Attn (Queries ➔ Video)", "caption", 500, 520, 180, 75),

        # INSIDE PROJECTION SUB-SWIMLANE
        ("PROJ_LLM", "<b>Linear Adapter Layer</b><br/>Linear(768, 768)<br/>Matches LLM Token Space", "caption", 735, 475, 160, 60),
        ("PREFIX", "<b>Visual Prefix Tokens</b><br/>8 Latent Soft Prompts<br/>Tensor: [B, 8, 768]", "caption", 735, 575, 160, 60),

        # INSIDE DECODER SUB-SWIMLANE
        ("PRMPT", "<b>Prompt &amp; Text Tokens</b><br/>Prefix ':' + tiktoken BPE tokens", "decoder", 965, 475, 230, 45),
        ("WTE", "<b>Word Token Embedding (wte)</b><br/>Vocab 50,257 → 768-d", "decoder", 965, 545, 230, 45),
        ("CAT", "<b>Multimodal Prefix Concat</b><br/>torch.cat([Visual, Text], dim=1)<br/>Length: [B, 8 + L_text, 768]", "decoder", 965, 615, 230, 55),
        ("WPE", "<b>Learned Position Emb (wpe)</b><br/>Context Length 1024", "decoder", 965, 695, 230, 45),
        ("TRANS", "<b>12 Transformer Decoder Blocks</b><br/>Causal Self-Attention + MLP<br/><b>🔥 End-to-End Fine-Tuned (AdamW)</b>", "decoder", 960, 765, 240, 65),

        ("GT", "<b>Ground-truth Previous Token</b><br/>(Teacher Forcing · End-to-End)", "decoder", 1245, 475, 165, 55),
        ("LM_HEAD", "<b>Language Model Head</b><br/>Linear(768, 50257) · Weight Tied", "decoder", 1245, 615, 165, 55),
        ("PRED", "<b>Next Token Prediction</b><br/>Autoregressive Sampling (top-k=1)", "decoder", 1245, 745, 165, 55),

        # FINAL OUTPUT
        ("OUT", "<b>Generated Commentary</b><br/>Caption + Anchor Timestamp<br/><i>[PLAYER] plays a terrific cross...</i>", "proposal", 1460, 580, 145, 75)
    ]

    for nid, val, skey, x, y, w, h in nodes:
        c = ET.SubElement(root, 'mxCell', id=nid, value=val, style=styles[skey], vertex="1", parent="1")
        add_geometry(c, x=x, y=y, width=w, height=h)

    # 4. Edge Styles
    edge_style_solid = (
        "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;"
        "strokeColor=#334155;strokeWidth=1.5;fontFamily=Segoe UI;fontSize=11;fontColor=#1E293B;"
    )
    edge_style_amber = (
        "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;"
        "strokeColor=#D97706;strokeWidth=2;fontFamily=Segoe UI;fontSize=11;fontColor=#78350F;fontStyle=1;"
    )
    edge_style_decoder = (
        "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;"
        "strokeColor=#9333EA;strokeWidth=1.5;fontFamily=Segoe UI;fontSize=10;fontColor=#581C87;"
    )
    edge_style_param_encoder = (
        "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;"
        "dashed=1;dashPattern=6 4;strokeColor=#2563EB;strokeWidth=1.5;fontFamily=Segoe UI;fontSize=10;fontColor=#1E3A8A;"
    )
    edge_style_param_aggregator = (
        "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;"
        "dashed=1;dashPattern=6 4;strokeColor=#16A34A;strokeWidth=1.5;fontFamily=Segoe UI;fontSize=10;fontColor=#14532D;"
    )

    edges = [
        # GLOBAL FEATURE INPUT TO SPOTTING
        ("e_feat_vclip", "", edge_style_solid, "FEAT", "VCLIP", None),

        # SPOTTING INTERNAL PIPELINE
        ("e_vclip_es", "", edge_style_solid, "VCLIP", "ES", None),
        ("e_es_as", "", edge_style_solid, "ES", "AS", None),
        ("e_as_sh", "", edge_style_solid, "AS", "SH", None),
        ("e_sh_prob", "", edge_style_solid, "SH", "PROB", None),
        ("e_prob_loc", "", edge_style_solid, "PROB", "LOC", None),
        ("e_loc_prop", "", edge_style_solid, "LOC", "PROP", None),

        # CROSS-BRANCH DATA DEPENDENCY (ANCHOR TIMESTAMPS)
        ("e_prop_cclip", "Anchor timestamps tᵢ", edge_style_amber, "PROP", "CCLIP", [(1440, 345), (155, 345)]),

        # CAPTIONING FRONT PIPELINE
        ("e_cclip_ec", "", edge_style_solid, "CCLIP", "EC", None),
        ("e_ec_ac", "", edge_style_solid, "EC", "AC", None),

        # AGGREGATOR AC TO PROJECTION
        ("e_ac_projllm", "8 Visual Queries [B, 8, 768]", edge_style_solid, "AC", "PROJ_LLM", None),
        ("e_projllm_prefix", "", edge_style_solid, "PROJ_LLM", "PREFIX", None),

        # PROJECTION TO MULTIMODAL CONCAT IN DECODER
        ("e_prefix_cat", "8 Visual Prefix Tokens", edge_style_decoder, "PREFIX", "CAT", None),

        # DECODER INTERNAL FLOW
        ("e_prmpt_wte", "", edge_style_decoder, "PRMPT", "WTE", None),
        ("e_wte_cat", "Text Tokens", edge_style_decoder, "WTE", "CAT", None),
        ("e_cat_wpe", "", edge_style_decoder, "CAT", "WPE", None),
        ("e_wpe_trans", "", edge_style_decoder, "WPE", "TRANS", None),
        ("e_trans_lmhead", "", edge_style_decoder, "TRANS", "LM_HEAD", [(1205, 797), (1220, 797), (1220, 642)]),
        ("e_lmhead_pred", "", edge_style_decoder, "LM_HEAD", "PRED", None),

        # RECURRENT FEEDBACK (AUTOREGRESSIVE INFERENCE)
        ("e_pred_prmpt", "Predicted token · Inference", edge_style_decoder, "PRED", "PRMPT", [(1410, 772), (1430, 772), (1430, 497), (1195, 497)]),

        # TRAINING LOSS (TEACHER FORCING)
        ("e_gt_lmhead", "Ground-truth token · Training", edge_style_decoder, "GT", "LM_HEAD", None),

        # FINAL OUTPUT
        ("e_pred_out", "", edge_style_amber, "PRED", "OUT", None),

        # ==========================================
        # PARAMETER RELATIONSHIPS & WEIGHT TRANSFER
        # ==========================================
        # 1. Shared Encoder Architecture (Linear 8576d -> 768d) - Directly vertical from ES to EC
        ("e_param_es_ec", "Shared encoder parameters (Linear 8576-d → 768-d)", edge_style_param_encoder, "ES", "EC", None),

        # 2. Aggregator Weight Transfer (Q-Former pre-trained on classifying.py) - Directly vertical from AS to AC
        ("e_param_as_ac", "Aggregator weight transfer (Pre-trained on classifying.py)", edge_style_param_aggregator, "AS", "AC", None)
    ]

    for eid, label, estyle, src, tgt, pts in edges:
        e = ET.SubElement(root, 'mxCell', id=eid, value=label, style=estyle, edge="1", parent="1", source=src, target=tgt)
        add_geometry(e, relative=1, points=pts)

    return mxfile


def save_xml(mxfile, output_path):
    raw_str = ET.tostring(mxfile, encoding='utf-8')
    parsed = minidom.parseString(raw_str)
    pretty_str = parsed.toprettyxml(indent="    ", encoding='utf-8')
    with open(output_path, 'wb') as f:
        f.write(pretty_str)
    print(f"Successfully generated: {output_path}")


if __name__ == '__main__':
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_file = os.path.join(out_dir, "deltalab.drawio")
    mxfile = build_diagram()
    save_xml(mxfile, out_file)
