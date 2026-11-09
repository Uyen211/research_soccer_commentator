"""
build_oppo_drawio.py

Generates oppo.drawio representing the OPPO (SoccerNet 2023 Winner)
Dense Video Captioning architecture diagram.

Strictly follows:
  1. tuduykientrucmohinh.md (6-step architectural decomposition)
  2. 2304.drawio & deltalab.drawio: Perfect visual symmetry, swimlanes,
     color palette, and orthogonal layout.
  3. 2411.00882v1.pdf & 2309.06006v1.md:
     - 32-frame video input with ViT + Temporal Embedding
     - Perceiver Resampler with Learned Latent Queries
     - Image-Grounded Text Decoder (BLIP) + BERT Text Encoder
     - Multi-stage Filtering: Central De-duplication + VideoCLIP Background Filtering + Threshold 0.875
     - Multi-Model Ensemble + Vicuna-7B LLM Semantic Fusion
"""

import os
import xml.etree.ElementTree as ET
from xml.dom import minidom


def create_drawio_xml(diagram_name="OPPO SoccerNet-Caption Architecture (2023 Winner)", width=1750, height=1000):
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

    # 1. Base Styles identical to 2304.drawio & deltalab.drawio
    base_style = "rounded=1;whiteSpace=wrap;html=1;fontFamily=Segoe UI;fontSize=11;arcSize=10;"
    styles = {
        'input': base_style + "fillColor=#E2E8F0;strokeColor=#64748B;fontColor=#1E293B;strokeWidth=1.5;",
        'feature': base_style + "fillColor=#DBEAFE;strokeColor=#2563EB;fontColor=#1E3A8A;strokeWidth=1.5;",
        'spot': base_style + "fillColor=#DCFCE7;strokeColor=#16A34A;fontColor=#14532D;strokeWidth=1.5;",
        'caption': base_style + "fillColor=#EDE9FE;strokeColor=#8B5CF6;fontColor=#4C1D95;strokeWidth=1.5;",
        'proposal': base_style + "fillColor=#FEF3C7;strokeColor=#D97706;fontColor=#78350F;strokeWidth=1.5;fontStyle=1;",
        'qformer': base_style + "fillColor=#EEF2FF;strokeColor=#6366F1;fontColor=#312E81;strokeWidth=1.5;",
        'adapter': base_style + "fillColor=#EFF6FF;strokeColor=#3B82F6;fontColor=#1E40AF;strokeWidth=1.5;",
        'decoder': base_style + "fillColor=#F3E8FF;strokeColor=#9333EA;fontColor=#581C87;strokeWidth=1.5;"
    }

    # 2. Main Swimlanes
    # SP: 01 · TEMPORAL PROPOSAL LOCALIZATION & DUAL FILTERING
    sp_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=32;horizontal=1;"
        "fillColor=#F0FDF4;strokeColor=#16A34A;strokeWidth=2;rounded=1;arcSize=4;"
        "fontColor=#14532D;fontSize=13;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    sp_cell = ET.SubElement(root, 'mxCell', id="SP", value="01 · TEMPORAL PROPOSAL LOCALIZATION &amp; DUAL FILTERING", style=sp_style, vertex="1", parent="1")
    add_geometry(sp_cell, x=40, y=130, width=1660, height=200)

    # CP: 02 · PERCEIVER-RESAMPLER BLIP CAPTIONING & LLM FUSION
    cp_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=32;horizontal=1;"
        "fillColor=#F5F3FF;strokeColor=#8B5CF6;strokeWidth=2;rounded=1;arcSize=4;"
        "fontColor=#4C1D95;fontSize=13;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    cp_cell = ET.SubElement(root, 'mxCell', id="CP", value="02 · PERCEIVER-RESAMPLER BLIP CAPTIONING &amp; LLM FUSION", style=cp_style, vertex="1", parent="1")
    add_geometry(cp_cell, x=40, y=370, width=1660, height=580)

    # Sub-Swimlane 1 in CP: TEMPORAL AGGREGATOR A · PERCEIVER RESAMPLER
    res_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=26;horizontal=1;"
        "fillColor=#EEF2FF;strokeColor=#6366F1;strokeWidth=1.5;rounded=1;arcSize=6;"
        "fontColor=#312E81;fontSize=11;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    res_cell = ET.SubElement(root, 'mxCell', id="RESAMPLER", value="TEMPORAL AGGREGATOR A · PERCEIVER RESAMPLER", style=res_style, vertex="1", parent="1")
    add_geometry(res_cell, x=725, y=420, width=225, height=485)

    # Sub-Swimlane 2 in CP: TEXT ENCODER & PROMPT
    txt_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=26;horizontal=1;"
        "fillColor=#EFF6FF;strokeColor=#3B82F6;strokeWidth=1.5;rounded=1;arcSize=6;"
        "fontColor=#1E40AF;fontSize=11;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    txt_cell = ET.SubElement(root, 'mxCell', id="TEXT_BLOCK", value="TEXT ENCODER &amp; PROMPT", style=txt_style, vertex="1", parent="1")
    add_geometry(txt_cell, x=975, y=650, width=165, height=155)

    # Sub-Swimlane 3 in CP: IMAGE-GROUNDED TEXT DECODER & LLM REFINEMENT
    dec_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=26;horizontal=1;"
        "fillColor=#FAF5FF;strokeColor=#A855F7;strokeWidth=1.5;rounded=1;arcSize=6;"
        "fontColor=#581C87;fontSize=11;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    dec_cell = ET.SubElement(root, 'mxCell', id="DECODER", value="IMAGE-GROUNDED TEXT DECODER (BLIP) &amp; LLM FUSION", style=dec_style, vertex="1", parent="1")
    add_geometry(dec_cell, x=1165, y=420, width=295, height=505)

    # 3. Node Definitions
    nodes = [
        # GLOBAL INPUT
        ("V", "<b>Soccer Broadcast Video</b><br/>Untrimmed Match · 90 Minutes · 720p @ 25 fps<br/>(32-frame Context Window Sampling · 1 fps)", "input", 60, 35, 280, 60),

        # ==========================================
        # SPOTTING BRANCH (01)
        # ==========================================
        ("VCLIP", "<b>Sliding Video Windows</b><br/>Multi-size Sliding Windows (32s)<br/>Step = 10s · 32 Frames [B, 32, 3, 256, 256]", "input", 65, 190, 185, 75),
        ("GEN_S", "<b>Dense Candidate Generator</b><br/>Video-Adapted BLIP Captioner<br/>Generate Candidate Captions + Scores", "spot", 285, 190, 190, 75),
        ("DEDUP", "<b>Central De-duplication</b><br/>Neighbor Duplicate Sentence Counting<br/>Select Central Median Timestamp", "spot", 510, 190, 195, 75),
        ("VCLIP_FILT", "<b>VideoCLIP Background Filter</b><br/>3 Ensemble Models (Patch &amp; Pos Emb)<br/>Weighted Mean Foreground Scoring", "spot", 740, 190, 200, 75),
        ("CONF", "<b>Confidence Thresholding</b><br/>Threshold Filter: Score ≥ 0.875<br/>(+6.12% METEOR / CIDEr: 70.12)", "spot", 975, 190, 190, 75),
        ("TOP1", "<b>Multi-Model Candidate Scorer</b><br/>BLIP, BLIP-2, Flamingo Weighted Rank<br/>Select Top-1 High-Confidence Score", "spot", 1195, 190, 190, 75),
        ("PROP", "<b>Verified Anchor Proposals</b><br/>Timestamps: t₀, t₁, ..., tₙ<br/>(Background-filtered Action Spots)", "proposal", 1415, 190, 185, 75),

        # ==========================================
        # CAPTIONING BRANCH (02) - Left Area
        # ==========================================
        ("CCLIP", "<b>Proposal-centered Clips</b><br/>32-second Context Window<br/>[tᵢ - 16s, tᵢ + 16s] · 32 Frames", "input", 65, 570, 185, 70),
        ("EV", "<b>Vision Encoder E (ViT)</b><br/>Visual Transformer (Base / Large)<br/>Patch Projection: [B × 32, 256, D]", "feature", 285, 570, 190, 70),
        ("TE", "<b>Temporal Embedding Layer</b><br/>Learn Temporal Video Order<br/>Tensor: [B, 32 × 256, D]", "feature", 510, 570, 185, 70),

        # PERCEIVER RESAMPLER SUBGRAPH
        ("QTOK", "<b>Learned Latent Queries</b><br/>Fixed-length Latent Query Tokens<br/>Tensor: [B, N_query, D]", "qformer", 740, 465, 195, 55),
        ("ATTN_RES", "<b>Multi-Head Cross-Attention</b><br/>Queries ➔ Spatiotemporal Video<br/>Compress 8192 tokens → N_query", "qformer", 730, 560, 215, 75),
        ("LATENT_OUT", "<b>Unified Visual Latents</b><br/>Compact Spatiotemporal Bottleneck<br/>Tensor: [B, N_query, D]", "qformer", 740, 685, 195, 55),

        # TEXT ENCODER SUBGRAPH
        ("PROMPT", "<b>Text Prompt Input</b><br/>'Describe the soccer action:'", "input", 985, 690, 145, 45),
        ("BERT", "<b>Text Encoder (BERT)</b><br/>Bidirectional Self-Attention<br/>Language Feature Tokens", "feature", 985, 745, 145, 50),

        # DECODER & LLM FUSION SUBGRAPH
        ("CROSS_ATTN", "<b>Visual Cross-Attention</b><br/>Text Tokens ➔ Latent Visual Queries<br/>Grounding on Perceiver Output", "caption", 1185, 465, 255, 60),
        ("CAUSAL_DEC", "<b>Causal Transformer Decoder</b><br/>Autoregressive Masked Generation<br/>Feedforward &amp; LayerNorm", "caption", 1185, 555, 255, 60),
        ("VICUNA", "<b>Vicuna-7B LLM Semantic Fusion</b><br/>Merge Multi-Model Sentences<br/>(e.g., Substitution + Corner Kick Refine)", "decoder", 1180, 655, 265, 75),
        ("PRED", "<b>Next Word / Sentence Prediction</b><br/>Confidence-Weighted Generation", "decoder", 1200, 770, 225, 45),
        ("GT", "<b>Ground-truth Training Targets</b><br/>AdamW (lr=2e-4, Cosine Decay, Warmup 200)", "decoder", 1185, 845, 255, 35),

        # FINAL OUTPUT
        ("OUT", "<b>Generated Soccer Commentary</b><br/>Caption + Timestamp<br/><i>[PLAYER] ([TEAM]) sends a long ball...</i>", "proposal", 1485, 645, 190, 75)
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
    edge_style_qformer = (
        "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;"
        "strokeColor=#6366F1;strokeWidth=1.5;fontFamily=Segoe UI;fontSize=10;fontColor=#312E81;"
    )
    edge_style_decoder = (
        "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;"
        "strokeColor=#9333EA;strokeWidth=1.5;fontFamily=Segoe UI;fontSize=10;fontColor=#581C87;"
    )
    edge_style_param = (
        "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;"
        "dashed=1;dashPattern=6 4;strokeColor=#16A34A;strokeWidth=1.5;fontFamily=Segoe UI;fontSize=10;fontColor=#14532D;"
    )

    edges = [
        # GLOBAL INPUT TO SPOTTING
        ("e_v_vclip", "", edge_style_solid, "V", "VCLIP", None),

        # SPOTTING INTERNAL PIPELINE
        ("e_vclip_gens", "", edge_style_solid, "VCLIP", "GEN_S", None),
        ("e_gens_dedup", "", edge_style_solid, "GEN_S", "DEDUP", None),
        ("e_dedup_vclipfilt", "", edge_style_solid, "DEDUP", "VCLIP_FILT", None),
        ("e_vclipfilt_conf", "", edge_style_solid, "VCLIP_FILT", "CONF", None),
        ("e_conf_top1", "", edge_style_solid, "CONF", "TOP1", None),
        ("e_top1_prop", "", edge_style_solid, "TOP1", "PROP", None),

        # CROSS-BRANCH DATA DEPENDENCY (ANCHOR TIMESTAMPS)
        ("e_prop_cclip", "Anchor timestamps tᵢ", edge_style_amber, "PROP", "CCLIP", [(1507, 345), (157, 345)]),

        # CAPTIONING FRONT PIPELINE
        ("e_cclip_ev", "", edge_style_solid, "CCLIP", "EV", None),
        ("e_ev_te", "", edge_style_solid, "EV", "TE", None),

        # VISION TO RESAMPLER CROSS-ATTENTION
        ("e_te_attnres", "Spatiotemporal video tokens [B, 32×256, D]", edge_style_qformer, "TE", "ATTN_RES", None),

        # RESAMPLER INTERNAL FLOW
        ("e_qtok_attnres", "Latent Queries", edge_style_qformer, "QTOK", "ATTN_RES", None),
        ("e_attnres_latentout", "", edge_style_qformer, "ATTN_RES", "LATENT_OUT", None),

        # RESAMPLER TO CROSS-ATTENTION DECODER
        ("e_latentout_crossattn", "Unified visual latents", edge_style_decoder, "LATENT_OUT", "CROSS_ATTN", [(837, 790), (1150, 790), (1150, 495)]),

        # TEXT ENCODER TO DECODER
        ("e_prompt_bert", "", edge_style_solid, "PROMPT", "BERT", None),
        ("e_bert_crossattn", "Language features", edge_style_decoder, "BERT", "CROSS_ATTN", [(1150, 770), (1150, 515)]),

        # DECODER INTERNAL FLOW
        ("e_crossattn_causaldec", "", edge_style_decoder, "CROSS_ATTN", "CAUSAL_DEC", None),
        ("e_causaldec_vicuna", "Multi-model candidate sentences", edge_style_decoder, "CAUSAL_DEC", "VICUNA", None),
        ("e_vicuna_pred", "Refined sentence", edge_style_decoder, "VICUNA", "PRED", None),

        # RECURRENT INFERENCE LOOP
        ("e_pred_prompt", "Autoregressive generation loop", edge_style_decoder, "PRED", "PROMPT", [(1312, 825), (1057, 825)]),

        # TRAINING LOSS
        ("e_gt_causaldec", "Cross-entropy loss", edge_style_decoder, "GT", "CAUSAL_DEC", [(1170, 862), (1170, 585)]),

        # FINAL OUTPUT
        ("e_pred_out", "Final Verified Commentary", edge_style_amber, "PRED", "OUT", [(1425, 792), (1455, 792), (1455, 682)]),

        # ARCHITECTURAL RELATIONSHIP (Candidate Generation powered by identical BLIP architecture)
        ("e_param_gen_dec", "Candidate generation powered by identical BLIP architecture", edge_style_param, "GEN_S", "EV", None)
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
    out_file = os.path.join(out_dir, "oppo.drawio")
    mxfile = build_diagram()
    save_xml(mxfile, out_file)

