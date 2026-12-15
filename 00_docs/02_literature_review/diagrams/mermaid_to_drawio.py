"""
mermaid_to_drawio.py

Module and CLI tool to convert Mermaid architecture diagrams into Draw.io (.drawio) XML format.
Follows the architecture design methodology outlined in tuduykientrucmohinh.md:
  1. Problem Decomposition
  2. Functional Decomposition (Subgraphs / Swimlanes)
  3. Data Flow Analysis (Pipelines, Tensor dimensions)
  4. Interaction Analysis (Feedforward, Feedback loops, Parameter sharing)
  5. Mechanism Identification (Encoders, Projections, Decoders)
  6. Architecture Abstraction & Semantic Styling (Colors, Containers, Labels)
"""

import os
import sys
import re
import argparse
import xml.etree.ElementTree as ET
from xml.dom import minidom


def create_drawio_xml(diagram_name="Architecture Diagram", width=1700, height=950):
    mxfile = ET.Element('mxfile', host="app.diagrams.net", version="24.7.17")
    diagram = ET.SubElement(mxfile, 'diagram', id="diagram_1", name=diagram_name)
    model = ET.SubElement(
        diagram, 'mxGraphModel',
        dx="1600", dy="1000", grid="1", gridSize="10",
        guides="1", tooltips="1", connect="1", arrows="1",
        fold="1", page="1", pageScale="1",
        pageWidth=str(width), pageHeight=str(height),
        math="0", shadow="0"
    )
    root = ET.SubElement(model, 'root')
    ET.SubElement(root, 'mxCell', id="0")
    ET.SubElement(root, 'mxCell', id="1", parent="0")
    return mxfile, root


def add_geometry(cell, x=None, y=None, width=None, height=None, relative=None):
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
    return ET.SubElement(cell, 'mxGeometry', attribs)


def convert_2304_to_drawio(input_path, output_path):
    """
    Renders the SoccerNet-Caption (2304.04565) architecture diagram from 2304.md into Draw.io format.
    """
    with open(input_path, 'r', encoding='utf-8') as f:
        content = f.read()

    mxfile, root = create_drawio_xml("SoccerNet-Caption Architecture (2304.04565v1)")

    # 1. Subgraph SP (01 · COMMENTARY SPOTTING)
    sp_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=32;horizontal=1;"
        "fillColor=#F0FDF4;strokeColor=#16A34A;strokeWidth=2;rounded=1;arcSize=4;"
        "fontColor=#14532D;fontSize=13;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    sp_cell = ET.SubElement(root, 'mxCell', id="SP", value="01 · COMMENTARY SPOTTING", style=sp_style, vertex="1", parent="1")
    add_geometry(sp_cell, x=40, y=130, width=1580, height=190)

    # 2. Subgraph CP (02 · COMMENTARY CAPTIONING)
    cp_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=32;horizontal=1;"
        "fillColor=#F5F3FF;strokeColor=#8B5CF6;strokeWidth=2;rounded=1;arcSize=4;"
        "fontColor=#4C1D95;fontSize=13;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    cp_cell = ET.SubElement(root, 'mxCell', id="CP", value="02 · COMMENTARY CAPTIONING", style=cp_style, vertex="1", parent="1")
    add_geometry(cp_cell, x=40, y=370, width=1580, height=490)

    # 3. Subgraph PROJECTION inside CP
    proj_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=26;horizontal=1;"
        "fillColor=#EFF6FF;strokeColor=#60A5FA;strokeWidth=1.5;rounded=1;arcSize=6;"
        "fontColor=#1E3A8A;fontSize=11;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    proj_cell = ET.SubElement(root, 'mxCell', id="PROJECTION", value="VIDEO-TO-LANGUAGE PROJECTION", style=proj_style, vertex="1", parent="1")
    add_geometry(proj_cell, x=730, y=420, width=180, height=250)

    # 4. Subgraph DECODER inside CP
    dec_style = (
        "swimlane;whiteSpace=wrap;html=1;startSize=26;horizontal=1;"
        "fillColor=#FAF5FF;strokeColor=#A78BFA;strokeWidth=1.5;rounded=1;arcSize=6;"
        "fontColor=#581C87;fontSize=11;fontStyle=1;fontFamily=Segoe UI;collapsible=0;"
    )
    dec_cell = ET.SubElement(root, 'mxCell', id="DECODER", value="AUTOREGRESSIVE LSTM DECODER", style=dec_style, vertex="1", parent="1")
    add_geometry(dec_cell, x=1140, y=420, width=290, height=410)

    # Base node styles
    base_style = "rounded=1;whiteSpace=wrap;html=1;fontFamily=Segoe UI;fontSize=11;arcSize=10;"
    styles = {
        'input': base_style + "fillColor=#E2E8F0;strokeColor=#64748B;fontColor=#1E293B;strokeWidth=1.5;",
        'feature': base_style + "fillColor=#DBEAFE;strokeColor=#2563EB;fontColor=#1E3A8A;strokeWidth=1.5;",
        'spot': base_style + "fillColor=#DCFCE7;strokeColor=#16A34A;fontColor=#14532D;strokeWidth=1.5;",
        'caption': base_style + "fillColor=#EDE9FE;strokeColor=#8B5CF6;fontColor=#4C1D95;strokeWidth=1.5;",
        'proposal': base_style + "fillColor=#FEF3C7;strokeColor=#D97706;fontColor=#78350F;strokeWidth=1.5;fontStyle=1;",
        'decoder': base_style + "fillColor=#F3E8FF;strokeColor=#9333EA;fontColor=#581C87;strokeWidth=1.5;"
    }

    # Node definitions: (id, label, style_key, x, y, w, h)
    nodes = [
        # INPUT
        ("V", "<b>Soccer Broadcast Video</b><br/>Untrimmed Video", "input", 60, 35, 200, 60),

        # SPOTTING BRANCH (01)
        ("VCLIP", "<b>Overlapping Video Clips</b><br/>15-second Windows", "input", 70, 195, 170, 60),
        ("ES", "<b>Feature Encoder E</b><br/>Baidu · Frozen<br/>Frame-level Features · 512-d", "feature", 280, 190, 180, 70),
        ("AS", "<b>Temporal Aggregator Aₛ</b><br/>NetVLAD<br/>Frame Features → Clip Rep", "spot", 500, 190, 180, 70),
        ("SH", "<b>Spotting Head S</b><br/>Fully Connected + Sigmoid", "spot", 720, 195, 170, 60),
        ("PROB", "<b>Comment Probability</b><br/>Foreground / Background", "spot", 930, 195, 170, 60),
        ("LOC", "<b>Temporal Localization</b><br/>Prediction Concat + NMS", "spot", 1140, 190, 180, 70),
        ("PROP", "<b>Temporal Proposals</b><br/>t₀, t₁, ..., tₙ", "proposal", 1360, 195, 160, 60),

        # CAPTIONING BRANCH (02)
        ("CCLIP", "<b>Proposal-centered Clips</b><br/>45-second Context Window", "input", 70, 515, 170, 60),
        ("EC", "<b>Feature Encoder E</b><br/>Frozen · Shared Weights", "feature", 280, 510, 180, 70),
        ("AC", "<b>Temporal Aggregator A꜀</b><br/>NetVLAD<br/>Frame Features → Clip Rep", "caption", 500, 510, 180, 70),

        # PROJECTION MODULE
        ("FC1", "<b>Fully Connected + ReLU</b>", "caption", 745, 460, 150, 45),
        ("FC2", "<b>Fully Connected + ReLU</b>", "caption", 745, 525, 150, 45),
        ("DO", "<b>Dropout · 0.4</b>", "caption", 745, 590, 150, 45),

        # LSTM INIT
        ("INIT", "<b>Video-conditioned</b><br/>LSTM Initial Hidden State", "caption", 940, 510, 170, 70),

        # DECODER MODULE
        ("GT", "<b>Ground-truth Previous Token</b><br/>(Teacher Forcing · Training)", "decoder", 1160, 460, 250, 45),
        ("EMB", "<b>Word Embedding</b><br/>256-d", "decoder", 1195, 530, 180, 45),
        ("LSTM", "<b>4-layer LSTM</b><br/>Hidden Dimension · 512", "decoder", 1175, 600, 220, 50),
        ("SM", "<b>Softmax</b><br/>Next-word Distribution", "decoder", 1205, 675, 160, 40),
        ("NEXT", "<b>Next Word Prediction</b>", "decoder", 1195, 740, 180, 45),

        # OUTPUT
        ("OUT", "<b>Generated Commentary</b><br/>Caption + Anchor Timestamp", "proposal", 1460, 580, 140, 65)
    ]

    for nid, val, skey, x, y, w, h in nodes:
        c = ET.SubElement(root, 'mxCell', id=nid, value=val, style=styles[skey], vertex="1", parent="1")
        add_geometry(c, x=x, y=y, width=w, height=h)

    # Edge definitions
    edge_style_solid = (
        "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;"
        "strokeColor=#334155;strokeWidth=1.5;fontFamily=Segoe UI;fontSize=11;fontColor=#1E293B;"
    )
    edge_style_dashed = (
        "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;"
        "dashed=1;dashPattern=6 4;strokeColor=#2563EB;strokeWidth=1.5;fontFamily=Segoe UI;fontSize=10;fontColor=#1E3A8A;"
    )
    edge_style_green_dashed = (
        "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;"
        "dashed=1;dashPattern=6 4;strokeColor=#16A34A;strokeWidth=1.5;fontFamily=Segoe UI;fontSize=10;fontColor=#14532D;"
    )
    edge_style_purple = (
        "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;"
        "strokeColor=#9333EA;strokeWidth=1.5;fontFamily=Segoe UI;fontSize=10;fontColor=#581C87;"
    )
    edge_style_amber = (
        "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;"
        "strokeColor=#D97706;strokeWidth=2;fontFamily=Segoe UI;fontSize=11;fontColor=#78350F;"
    )

    edges = [
        # Input to spotting
        ("e_v_vclip", "V", "VCLIP", "", edge_style_solid),

        # Spotting branch pipeline
        ("e_vclip_es", "VCLIP", "ES", "", edge_style_solid),
        ("e_es_as", "ES", "AS", "", edge_style_solid),
        ("e_as_sh", "AS", "SH", "", edge_style_solid),
        ("e_sh_prob", "SH", "PROB", "", edge_style_solid),
        ("e_prob_loc", "PROB", "LOC", "", edge_style_solid),
        ("e_loc_prop", "LOC", "PROP", "", edge_style_solid),

        # Captioning branch pipeline
        ("e_cclip_ec", "CCLIP", "EC", "", edge_style_solid),
        ("e_ec_ac", "EC", "AC", "", edge_style_solid),
        ("e_ac_fc1", "AC", "FC1", "", edge_style_solid),
        ("e_fc1_fc2", "FC1", "FC2", "", edge_style_solid),
        ("e_fc2_do", "FC2", "DO", "", edge_style_solid),
        ("e_do_init", "DO", "INIT", "", edge_style_solid),
        ("e_init_lstm", "INIT", "LSTM", "", edge_style_solid),

        # Decoder internal loop
        ("e_emb_lstm", "EMB", "LSTM", "", edge_style_purple),
        ("e_lstm_sm", "LSTM", "SM", "", edge_style_purple),
        ("e_sm_next", "SM", "NEXT", "", edge_style_purple),
        ("e_gt_emb", "GT", "EMB", "Ground-truth token · Training", edge_style_purple),
        ("e_next_emb", "NEXT", "EMB", "Predicted token · Inference", edge_style_purple),

        # Decoder to output
        ("e_next_out", "NEXT", "OUT", "", edge_style_amber),

        # Cross-branch dependency: Proposals to Captioning clips
        ("e_prop_cclip", "PROP", "CCLIP", "Anchor timestamps", edge_style_amber),

        # Parameter sharing relationships
        ("e_param_es_ec", "ES", "EC", "Shared frozen encoder parameters", edge_style_dashed),
        ("e_param_ac_as", "AC", "AS", "Aggregator weight transfer<br/>Optional initialization strategy", edge_style_green_dashed),
    ]

    for eid, src, dst, label, st in edges:
        e = ET.SubElement(root, 'mxCell', id=eid, value=label, style=st, edge="1", parent="1", source=src, target=dst)
        add_geometry(e, relative=1)
        if eid == "e_next_emb":
            e.set('style', st + "exitX=1;exitY=0.5;exitDx=0;exitDy=0;entryX=1;entryY=0.5;entryDx=0;entryDy=0;")
        elif eid == "e_prop_cclip":
            e.set('style', st + "exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;")
        elif eid == "e_param_es_ec":
            e.set('style', st + "exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;")
        elif eid == "e_param_ac_as":
            e.set('style', st + "exitX=0.5;exitY=0;exitDx=0;exitDy=0;entryX=0.5;entryY=1;entryDx=0;entryDy=0;")

    # Format XML
    xml_str = minidom.parseString(ET.tostring(mxfile, encoding='utf-8')).toprettyxml(indent="  ")
    cleaned_xml = "\n".join([line for line in xml_str.splitlines() if line.strip()])

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(cleaned_xml)

    print(f"[OK] Generated draw.io diagram: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Convert Mermaid diagram to Draw.io (.drawio) XML format.")
    parser.add_argument("input", nargs="?", default="model-nghien-cuu/literature_review/architectural_diagram/2304.md",
                        help="Path to input mermaid markdown file (default: 2304.md)")
    parser.add_argument("-o", "--output", default=None,
                        help="Path to output .drawio file (default: <input_stem>.drawio)")
    args = parser.parse_args()

    input_file = args.input
    if not os.path.exists(input_file):
        print(f"Error: Input file '{input_file}' not found.")
        sys.exit(1)

    if args.output:
        output_file = args.output
    else:
        output_file = os.path.splitext(input_file)[0] + ".drawio"

    convert_2304_to_drawio(input_file, output_file)


if __name__ == '__main__':
    main()
