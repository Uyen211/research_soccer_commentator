import os
import json
from collections import defaultdict, Counter

def parse_time_to_ms(time_str):
    try:
        parts = time_str.split(' - ')
        half = int(parts[0])
        m, s = map(int, parts[1].split(':'))
        return half, (m * 60 + s) * 1000
    except Exception:
        return 1, 0

def process_model(model_name, pred_dir, gt_dir, tolerance_sec=30.0, tight_sec=5.0):
    print(f"\n=======================================================")
    print(f"🚀 Đang xử lý mô hình: [{model_name}]")
    print(f"=======================================================")
    
    # Tìm tất cả các trận đấu có kết quả dự đoán
    game_list = []
    for root, dirs, files in os.walk(pred_dir):
        if 'results_dense_captioning.json' in files:
            rel = os.path.relpath(root, pred_dir).replace('\\', '/')
            game_list.append(rel)
    game_list.sort()
    
    print(f"   • Đã tìm thấy: {len(game_list)} trận test.")
    
    total_gt_all = 0
    total_pred_all = 0
    total_matched_30s_all = 0
    total_matched_5s_all = 0
    
    league_stats = defaultdict(lambda: {"gt": 0, "pred": 0, "matched_30s": 0, "matched_5s": 0})
    label_stats = defaultdict(lambda: {"gt": 0, "matched_30s": 0, "matched_5s": 0})
    
    matches_output = []
    
    for g_idx, game in enumerate(game_list, 1):
        p_pred = os.path.join(pred_dir, game.replace('/', os.sep), 'results_dense_captioning.json')
        p_gt = os.path.join(gt_dir, game.replace('/', os.sep), 'Labels-caption.json')
        
        if not os.path.exists(p_gt):
            continue
            
        with open(p_pred, 'r', encoding='utf-8') as f:
            pred_data = json.load(f)
        with open(p_gt, 'r', encoding='utf-8') as f:
            gt_data = json.load(f)
            
        preds = pred_data.get('predictions', [])
        gts = gt_data.get('annotations', [])
        
        league = game.split('/')[0]
        
        # Chuẩn hóa GT items
        gt_items = []
        for ann in gts:
            pos_ms = int(ann.get('position', 0))
            h = 1
            if 'gameTime' in ann and ' - ' in str(ann['gameTime']):
                h = int(str(ann['gameTime']).split(' - ')[0])
            lbl = ann.get('label', '')
            txt = ann.get('anonymized', '') or ann.get('description', '')
            gt_items.append({
                "half": h,
                "position_ms": pos_ms,
                "gameTime": ann.get('gameTime', ''),
                "label": lbl if lbl else "commentary",
                "caption": txt
            })
            
        # Chuẩn hóa Pred items
        pred_items = []
        for p in preds:
            pos_ms = int(p.get('position', 0))
            h = int(p.get('half', 1))
            conf = float(p.get('confidence', 0.0))
            comm = p.get('comment', '')
            pred_items.append({
                "half": h,
                "position_ms": pos_ms,
                "gameTime": p.get('gameTime', ''),
                "confidence": round(conf, 4),
                "caption": comm
            })
            
        total_gt_all += len(gt_items)
        total_pred_all += len(pred_items)
        league_stats[league]["gt"] += len(gt_items)
        league_stats[league]["pred"] += len(pred_items)
        
        for item in gt_items:
            label_stats[item["label"]]["gt"] += 1
            
        # Thuật toán Greedy Matching theo khoảng cách thời gian nhỏ nhất trong cùng hiệp
        used_gt_indices = set()
        matched_pairs = []
        false_alarms = []
        
        for p in pred_items:
            best_gt_idx = None
            best_diff = 999999.0
            
            for gt_idx, g in enumerate(gt_items):
                if gt_idx in used_gt_indices:
                    continue
                if p["half"] != g["half"]:
                    continue
                diff_sec = abs(p["position_ms"] - g["position_ms"]) / 1000.0
                if diff_sec <= tolerance_sec and diff_sec < best_diff:
                    best_diff = diff_sec
                    best_gt_idx = gt_idx
                    
            if best_gt_idx is not None:
                used_gt_indices.add(best_gt_idx)
                g_match = gt_items[best_gt_idx]
                is_tight = (best_diff <= tight_sec)
                
                matched_pairs.append({
                    "status": "MATCHED",
                    "diff_seconds": round(best_diff, 2),
                    "is_tight_5s": is_tight,
                    "spotting_pred": {
                        "gameTime": p["gameTime"],
                        "half": p["half"],
                        "confidence": p["confidence"]
                    },
                    "caption_pred": p["caption"],
                    "ground_truth": {
                        "gameTime": g_match["gameTime"],
                        "label": g_match["label"],
                        "caption": g_match["caption"]
                    }
                })
                
                total_matched_30s_all += 1
                league_stats[league]["matched_30s"] += 1
                label_stats[g_match["label"]]["matched_30s"] += 1
                if is_tight:
                    total_matched_5s_all += 1
                    league_stats[league]["matched_5s"] += 1
                    label_stats[g_match["label"]]["matched_5s"] += 1
            else:
                false_alarms.append({
                    "status": "FALSE_ALARM",
                    "spotting_pred": {
                        "gameTime": p["gameTime"],
                        "half": p["half"],
                        "confidence": p["confidence"]
                    },
                    "caption_pred": p["caption"]
                })
                
        missed_events = []
        for gt_idx, g in enumerate(gt_items):
            if gt_idx not in used_gt_indices:
                missed_events.append({
                    "status": "MISSED",
                    "ground_truth": {
                        "gameTime": g["gameTime"],
                        "half": g["half"],
                        "label": g["label"],
                        "caption": g["caption"]
                    }
                })
                
        # Sắp xếp các sự kiện theo thời gian
        matched_pairs.sort(key=lambda x: (x["spotting_pred"]["half"], x["spotting_pred"]["gameTime"]))
        
        matches_output.append({
            "match": game,
            "league": league,
            "statistics": {
                "total_gt": len(gt_items),
                "total_pred": len(pred_items),
                "matched_30s": len(matched_pairs),
                "matched_5s": sum(1 for m in matched_pairs if m["is_tight_5s"]),
                "missed": len(missed_events),
                "false_alarms": len(false_alarms),
                "precision_30s": round(len(matched_pairs) / len(pred_items), 4) if pred_items else 0.0,
                "recall_30s": round(len(matched_pairs) / len(gt_items), 4) if gt_items else 0.0
            },
            "matched_events": matched_pairs,
            "missed_events": missed_events[:15], # Lưu tối đa 15 mẫu bỏ sót tiêu biểu để file không quá phình
            "false_alarms": false_alarms[:15]     # Lưu tối đa 15 mẫu đoán thừa tiêu biểu
        })

    # Tổng hợp toàn bộ
    prec_30s = round(total_matched_30s_all / total_pred_all, 4) if total_pred_all else 0.0
    rec_30s = round(total_matched_30s_all / total_gt_all, 4) if total_gt_all else 0.0
    f1_30s = round(2 * prec_30s * rec_30s / (prec_30s + rec_30s), 4) if (prec_30s + rec_30s) else 0.0
    
    prec_5s = round(total_matched_5s_all / total_pred_all, 4) if total_pred_all else 0.0
    rec_5s = round(total_matched_5s_all / total_gt_all, 4) if total_gt_all else 0.0
    f1_5s = round(2 * prec_5s * rec_5s / (prec_5s + rec_5s), 4) if (prec_5s + rec_5s) else 0.0

    summary_data = {
        "model_name": model_name,
        "total_test_matches": len(matches_output),
        "overall_metrics": {
            "total_ground_truth_events": total_gt_all,
            "total_predicted_events": total_pred_all,
            "window_30s": {
                "matched_events": total_matched_30s_all,
                "precision": prec_30s,
                "recall": rec_30s,
                "f1_score": f1_30s
            },
            "window_5s": {
                "matched_events": total_matched_5s_all,
                "precision": prec_5s,
                "recall": rec_5s,
                "f1_score": f1_5s
            }
        },
        "by_league": {
            lg: {
                "matches": sum(1 for m in matches_output if m["league"] == lg),
                "total_gt": st["gt"],
                "total_pred": st["pred"],
                "matched_30s": st["matched_30s"],
                "precision_30s": round(st["matched_30s"] / st["pred"], 4) if st["pred"] else 0.0,
                "recall_30s": round(st["matched_30s"] / st["gt"], 4) if st["gt"] else 0.0
            } for lg, st in league_stats.items()
        },
        "by_event_type": {
            lbl: {
                "total_gt": st["gt"],
                "matched_30s": st["matched_30s"],
                "recall_30s": round(st["matched_30s"] / st["gt"], 4) if st["gt"] else 0.0
            } for lbl, st in sorted(label_stats.items(), key=lambda x: -x[1]["gt"]) if st["gt"] > 20
        },
        "matches": matches_output
    }
    
    return summary_data

def generate_markdown_report(data, out_path):
    m = data["overall_metrics"]
    w30 = m["window_30s"]
    w5 = m["window_5s"]
    
    md = f"""# Báo Cáo Thống Kê Chi Tiết: Mô Hình {data['model_name']}

*Tập kiểm thử: **{data['total_test_matches']} trận đấu chính thức** thuộc tập test của SoccerNet-Caption.*

---

## 1. Bảng Chỉ Số Toàn Cục (Overall Performance)

| Chỉ số đánh giá | Ngưỡng Dung Sai 30 Giây (Chuẩn Paper) | Ngưỡng Dung Sai 5 Giây (Khắt khe) |
| :--- | :---: | :---: |
| **Tổng số sự kiện thực tế (Ground Truth)** | **{m['total_ground_truth_events']:,}** sự kiện | **{m['total_ground_truth_events']:,}** sự kiện |
| **Tổng số sự kiện mô hình dự đoán** | **{m['total_predicted_events']:,}** đề xuất | **{m['total_predicted_events']:,}** đề xuất |
| **Số sự kiện ghép khớp thành công (True Positive)** | **{w30['matched_events']:,}** | **{w5['matched_events']:,}** |
| **Độ chính xác (Precision)** | **{w30['precision']*100:.2f}%** | **{w5['precision']*100:.2f}%** |
| **Độ bao phủ (Recall)** | **{w30['recall']*100:.2f}%** | **{w5['recall']*100:.2f}%** |
| **Điểm cân bằng F1-Score** | **{w30['f1_score']*100:.2f}%** | **{w5['f1_score']*100:.2f}%** |

---

## 2. Thống Kê Phân Bổ Theo 5 Giải Đấu Lớn

| Giải đấu | Số trận test | Tổng GT | Dự đoán | Khớp (30s) | Precision@30s | Recall@30s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for lg, st in data["by_league"].items():
        lg_name = lg.replace('_', ' ').title()
        md += f"| **{lg_name}** | {st['matches']} | {st['total_gt']:,} | {st['total_pred']:,} | {st['matched_30s']:,} | {st['precision_30s']*100:.2f}% | {st['recall_30s']*100:.2f}% |\n"

    md += """
---

## 3. Thống Kê Khả Năng Bắt Từng Loại Sự Kiện (Action Categories)

| Loại sự kiện | Số lượng Ground Truth | Mô hình bắt trúng (<= 30s) | Tỷ lệ bắt trúng (Recall) |
| :--- | :---: | :---: | :---: |
"""
    for lbl, st in data["by_event_type"].items():
        lbl_display = lbl if lbl != "commentary" else "Bình luận chung (Action/Pass/Shot)"
        md += f"| `{lbl_display}` | {st['total_gt']:,} | {st['matched_30s']:,} | **{st['recall_30s']*100:.2f}%** |\n"

    md += """
---

## 4. Các Ví Dụ Đối Chiếu Điển Hình (Trực quan hóa Thực tế)

Dưới đây là một số mẫu đối chiếu trực tiếp giữa dự đoán của mô hình và nhãn thực tế trích xuất từ 98 trận test:

"""
    sample_count = 0
    for match in data["matches"][:5]:
        if sample_count >= 6:
            break
        for ev in match["matched_events"][:2]:
            sample_count += 1
            md += f"""### Ví dụ {sample_count} · Trận: `{match['match']}`
- **Thời điểm:** Hiệp {ev['spotting_pred']['half']} | Mốc dự đoán: `{ev['spotting_pred']['gameTime']}` | Mốc thực tế: `{ev['ground_truth']['gameTime']}` (Lệch: **{ev['diff_seconds']}s**)
- **Độ tự tin mô hình:** `{ev['spotting_pred']['confidence']}` | Loại hành động: `{ev['ground_truth']['label']}`
- 🤖 **Mô hình sinh câu:**
  > "{ev['caption_pred']}"
- 🎯 **Ground Truth thực tế:**
  > "{ev['ground_truth']['caption']}"

"""

    md += """---
*File JSON chi tiết chứa đầy đủ toàn bộ 98 trận đấu đã được lưu kèm cùng thư mục.*
"""
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(md)
    print(f"   📄 Đã ghi xong báo cáo Markdown: {out_path}")

if __name__ == '__main__':
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    if os.path.basename(CURRENT_DIR) == "benchmark_comparison":
        REPO_ROOT = os.path.dirname(CURRENT_DIR)
        out_dir = CURRENT_DIR
    else:
        REPO_ROOT = CURRENT_DIR
        out_dir = os.path.join(REPO_ROOT, "benchmark_comparison")
        
    gt_dir = os.path.join(REPO_ROOT, "model-nghien-cuu", "src", "eda", "output", "soccernet_caption", "soccernet_caption_all_annotations")
    baseline_pred_dir = os.path.join(REPO_ROOT, "Temporally_Aware_Pooling", "result", "SoccerNet_DVC_baidu-NetVlad-scratch_Full_Submission", "submissions", "results_dense_captioning_test")
    deltalab_pred_dir = os.path.join(REPO_ROOT, "deltalab", "SoccerNet_DVC_DeLTA_Submission_and_Results", "deltalab_gpt2", "results_dense_captioning_test")
    
    os.makedirs(out_dir, exist_ok=True)
    
    # 1. Xử lý Baseline
    baseline_data = process_model("Baseline (Temporally-Aware Pooling)", baseline_pred_dir, gt_dir)
    p_json_base = os.path.join(out_dir, "baseline_comparison.json")
    with open(p_json_base, 'w', encoding='utf-8') as f:
        json.dump(baseline_data, f, indent=2, ensure_ascii=False)
    print(f"   💾 Đã xuất file JSON Baseline: {p_json_base}")
    generate_markdown_report(baseline_data, os.path.join(out_dir, "thong_ke_baseline.md"))
    
    # 2. Xử lý DeLTA Lab
    deltalab_data = process_model("DeLTA Lab (BLIP-2 Q-Former + GPT-2)", deltalab_pred_dir, gt_dir)
    p_json_delta = os.path.join(out_dir, "deltalab_comparison.json")
    with open(p_json_delta, 'w', encoding='utf-8') as f:
        json.dump(deltalab_data, f, indent=2, ensure_ascii=False)
    print(f"   💾 Đã xuất file JSON DeLTA Lab: {p_json_delta}")
    generate_markdown_report(deltalab_data, os.path.join(out_dir, "thong_ke_deltalab.md"))
    
    print("\n🎉 HOÀN THÀNH TẤT CẢ TÁC VỤ THÀNH CÔNG RỰC RỠ!")

