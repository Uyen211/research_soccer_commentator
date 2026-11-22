🚀 Bắt đầu Stage 1: Action Classification Pre-training trên 2x Tesla T4 (Batch=64, 10 Epochs)...
180.2s	44	Epoch 01/10 [34.4s] | Train Loss: 1.2987 | Val Loss: 1.2106
180.2s	45	☁️ [HF-SYNC] Đang tải lên Hub: v5_clean_e2e/weights/best_encoder_pretrained_v5.pth.tar (123.38 MB)...
182.7s	46	✅ [HF-SYNC] Đã tải lên thành công: v5_clean_e2e/weights/best_encoder_pretrained_v5.pth.tar
223.7s	47	Epoch 02/10 [32.1s] | Train Loss: 1.2211 | Val Loss: 1.1642
223.7s	48	☁️ [HF-SYNC] Đang tải lên Hub: v5_clean_e2e/weights/best_encoder_pretrained_v5.pth.tar (123.38 MB)...
226.1s	49	✅ [HF-SYNC] Đã tải lên thành công: v5_clean_e2e/weights/best_encoder_pretrained_v5.pth.tar
267.4s	50	Epoch 03/10 [32.3s] | Train Loss: 1.1854 | Val Loss: 1.1323
267.4s	51	☁️ [HF-SYNC] Đang tải lên Hub: v5_clean_e2e/weights/best_encoder_pretrained_v5.pth.tar (123.38 MB)...
269.8s	52	✅ [HF-SYNC] Đã tải lên thành công: v5_clean_e2e/weights/best_encoder_pretrained_v5.pth.tar
311.0s	53	Epoch 04/10 [32.5s] | Train Loss: 1.1665 | Val Loss: 1.1258
311.0s	54	☁️ [HF-SYNC] Đang tải lên Hub: v5_clean_e2e/weights/best_encoder_pretrained_v5.pth.tar (123.38 MB)...
313.5s	55	✅ [HF-SYNC] Đã tải lên thành công: v5_clean_e2e/weights/best_encoder_pretrained_v5.pth.tar
354.5s	56	Epoch 05/10 [32.2s] | Train Loss: 1.1508 | Val Loss: 1.1080
354.5s	57	☁️ [HF-SYNC] Đang tải lên Hub: v5_clean_e2e/weights/best_encoder_pretrained_v5.pth.tar (123.38 MB)...
356.8s	58	✅ [HF-SYNC] Đã tải lên thành công: v5_clean_e2e/weights/best_encoder_pretrained_v5.pth.tar
397.7s	59	Epoch 06/10 [32.1s] | Train Loss: 1.1324 | Val Loss: 1.0906
397.7s	60	☁️ [HF-SYNC] Đang tải lên Hub: v5_clean_e2e/weights/best_encoder_pretrained_v5.pth.tar (123.38 MB)...
400.2s	61	✅ [HF-SYNC] Đã tải lên thành công: v5_clean_e2e/weights/best_encoder_pretrained_v5.pth.tar
441.1s	62	Epoch 07/10 [32.1s] | Train Loss: 1.1182 | Val Loss: 1.0767
441.1s	63	☁️ [HF-SYNC] Đang tải lên Hub: v5_clean_e2e/weights/best_encoder_pretrained_v5.pth.tar (123.38 MB)...
443.7s	64	✅ [HF-SYNC] Đã tải lên thành công: v5_clean_e2e/weights/best_encoder_pretrained_v5.pth.tar
484.5s	65	Epoch 08/10 [32.2s] | Train Loss: 1.1067 | Val Loss: 1.0781
525.2s	66	Epoch 09/10 [32.1s] | Train Loss: 1.0975 | Val Loss: 1.0671
525.2s	67	☁️ [HF-SYNC] Đang tải lên Hub: v5_clean_e2e/weights/best_encoder_pretrained_v5.pth.tar (123.38 MB)...
527.7s	68	✅ [HF-SYNC] Đã tải lên thành công: v5_clean_e2e/weights/best_encoder_pretrained_v5.pth.tar
568.7s	69	Epoch 10/10 [32.1s] | Train Loss: 1.0918 | Val Loss: 1.0667
568.7s	70	☁️ [HF-SYNC] Đang tải lên Hub: v5_clean_e2e/weights/best_encoder_pretrained_v5.pth.tar (123.38 MB)...
571.6s	71	✅ [HF-SYNC] Đã tải lên thành công: v5_clean_e2e/weights/best_encoder_pretrained_v5.pth.tar
571.6s	72	📊 [VRAM Sau khi hoàn tất Stage 1 Action Classification] GPU_0: Alloc=512.7MB, Res=628.0MB | GPU_1: Alloc=18.2MB, Res=44.0MB
582.7s	73	01:42:45 [INFO] NumExpr defaulting to 4 threads.
584.8s	74	📥 Đang tải trọng số gốc GPT-2 (gpt2)...
590.4s	75	✅ Đã nạp thành công trọng số gốc GPT-2 Base!
590.4s	76	🔄 Đang chuyển giao trọng số Visual Encoder từ: /tmp/checkpoints/best_encoder_pretrained_v5.pth.tar...
590.4s	77	   ✅ Đã nạp thành công trọng số Adapter!
590.4s	78	   ✅ Đã nạp thành công trọng số Q-Former!
590.4s	79	🎯 Hoàn tất chuyển giao trọng số thị giác sang Captioning Model!
590.4s	80	✅ Đã thiết lập xong mô hình Captioning và phân tầng tốc độ học: Visual=1e-4, GPT-2=1e-5!
590.5s	81	ℹ️ Chưa có checkpoint Captioning v5 trên HF Hub. Bắt đầu huấn luyện Stage 2...
590.5s	82	🚀 Bắt đầu huấn luyện Stage 2: Dense Captioning trên 2x Tesla T4 (Batch=16, Grad Accum=2)...
907.1s	83	Epoch 01/10 [278.6s] | Train Loss: 1.4704 | Val Loss: 0.9667
907.6s	84	☁️ [HF-SYNC] Đang tải lên Hub: v5_clean_e2e/weights/best_captioning_engine_v5.pth.tar (599.62 MB)...
915.1s	85	✅ [HF-SYNC] Đã tải lên thành công: v5_clean_e2e/weights/best_captioning_engine_v5.pth.tar
1232.1s	86	Epoch 02/10 [278.9s] | Train Loss: 0.7586 | Val Loss: 0.6594
1232.6s	87	☁️ [HF-SYNC] Đang tải lên Hub: v5_clean_e2e/weights/best_captioning_engine_v5.pth.tar (599.62 MB)...
1239.3s	88	✅ [HF-SYNC] Đã tải lên thành công: v5_clean_e2e/weights/best_captioning_engine_v5.pth.tar
1556.6s	89	Epoch 03/10 [279.0s] | Train Loss: 0.5513 | Val Loss: 0.5431
1557.1s	90	☁️ [HF-SYNC] Đang tải lên Hub: v5_clean_e2e/weights/best_captioning_engine_v5.pth.tar (599.62 MB)...
1563.7s	91	✅ [HF-SYNC] Đã tải lên thành công: v5_clean_e2e/weights/best_captioning_engine_v5.pth.tar
1880.3s	92	Epoch 04/10 [278.4s] | Train Loss: 0.4549 | Val Loss: 0.4931
1880.9s	93	☁️ [HF-SYNC] Đang tải lên Hub: v5_clean_e2e/weights/best_captioning_engine_v5.pth.tar (599.62 MB)...
1887.3s	94	✅ [HF-SYNC] Đã tải lên thành công: v5_clean_e2e/weights/best_captioning_engine_v5.pth.tar
2204.4s	95	Epoch 05/10 [278.7s] | Train Loss: 0.4022 | Val Loss: 0.4611
2205.1s	96	☁️ [HF-SYNC] Đang tải lên Hub: v5_clean_e2e/weights/best_captioning_engine_v5.pth.tar (599.62 MB)...
2211.6s	97	✅ [HF-SYNC] Đã tải lên thành công: v5_clean_e2e/weights/best_captioning_engine_v5.pth.tar
2528.5s	98	Epoch 06/10 [278.8s] | Train Loss: 0.3692 | Val Loss: 0.4437
2529.0s	99	☁️ [HF-SYNC] Đang tải lên Hub: v5_clean_e2e/weights/best_captioning_engine_v5.pth.tar (599.62 MB)...
2535.6s	100	✅ [HF-SYNC] Đã tải lên thành công: v5_clean_e2e/weights/best_captioning_engine_v5.pth.tar
2852.6s	101	Epoch 07/10 [278.5s] | Train Loss: 0.3476 | Val Loss: 0.4337
2853.2s	102	☁️ [HF-SYNC] Đang tải lên Hub: v5_clean_e2e/weights/best_captioning_engine_v5.pth.tar (599.62 MB)...
2859.7s	103	✅ [HF-SYNC] Đã tải lên thành công: v5_clean_e2e/weights/best_captioning_engine_v5.pth.tar
3176.9s	104	Epoch 08/10 [278.9s] | Train Loss: 0.3326 | Val Loss: 0.4259
3177.6s	105	☁️ [HF-SYNC] Đang tải lên Hub: v5_clean_e2e/weights/best_captioning_engine_v5.pth.tar (599.62 MB)...
3184.0s	106	✅ [HF-SYNC] Đã tải lên thành công: v5_clean_e2e/weights/best_captioning_engine_v5.pth.tar
3501.8s	107	Epoch 09/10 [279.1s] | Train Loss: 0.3224 | Val Loss: 0.4230
3502.3s	108	☁️ [HF-SYNC] Đang tải lên Hub: v5_clean_e2e/weights/best_captioning_engine_v5.pth.tar (599.62 MB)...
3508.8s	109	✅ [HF-SYNC] Đã tải lên thành công: v5_clean_e2e/weights/best_captioning_engine_v5.pth.tar
3825.8s	110	Epoch 10/10 [278.7s] | Train Loss: 0.3160 | Val Loss: 0.4200
3826.4s	111	☁️ [HF-SYNC] Đang tải lên Hub: v5_clean_e2e/weights/best_captioning_engine_v5.pth.tar (599.62 MB)...
3833.4s	112	✅ [HF-SYNC] Đã tải lên thành công: v5_clean_e2e/weights/best_captioning_engine_v5.pth.tar
3833.4s	113	📊 [VRAM Sau khi hoàn tất Stage 2 Captioning] GPU_0: Alloc=2344.5MB, Res=2470.0MB | GPU_1: Alloc=18.2MB, Res=44.0MB
3833.7s	114	🔄 Đang chuyển giao trọng số Visual Encoder sang Spotting Model từ: /tmp/checkpoints/best_encoder_pretrained_v5.pth.tar...
3833.7s	115	   ✅ Đã nạp thành công trọng số Adapter sang Spotting Engine!
3833.7s	116	   ✅ Đã nạp thành công trọng số Q-Former sang Spotting Engine!
3833.7s	117	ℹ️ Chưa có checkpoint Spotting v5 trên HF Hub. Bắt đầu huấn luyện Stage 3 từ đầu...
3833.7s	118	🚀 Bắt đầu huấn luyện Stage 3: Spotting Grid Training trên 2x Tesla T4 (Batch=64, 15 Epochs)...
3906.3s	119	Epoch 01/15 [64.2s] | Train Loss: 0.4427 | Val Loss: 0.4204
3906.3s	120	☁️ [HF-SYNC] Đang tải lên Hub: v5_clean_e2e/weights/best_spotting_engine_v5.pth.tar (134.65 MB)...
3908.9s	121	✅ [HF-SYNC] Đã tải lên thành công: v5_clean_e2e/weights/best_spotting_engine_v5.pth.tar
3982.0s	122	Epoch 02/15 [64.3s] | Train Loss: 0.4231 | Val Loss: 0.4135
3982.0s	123	☁️ [HF-SYNC] Đang tải lên Hub: v5_clean_e2e/weights/best_spotting_engine_v5.pth.tar (134.65 MB)...
3984.4s	124	✅ [HF-SYNC] Đã tải lên thành công: v5_clean_e2e/weights/best_spotting_engine_v5.pth.tar
4057.5s	125	Epoch 03/15 [64.7s] | Train Loss: 0.4135 | Val Loss: 0.4196
4130.5s	126	Epoch 04/15 [64.5s] | Train Loss: 0.4098 | Val Loss: 0.4094
4130.5s	127	☁️ [HF-SYNC] Đang tải lên Hub: v5_clean_e2e/weights/best_spotting_engine_v5.pth.tar (134.65 MB)...
4133.1s	128	✅ [HF-SYNC] Đã tải lên thành công: v5_clean_e2e/weights/best_spotting_engine_v5.pth.tar
4206.2s	129	Epoch 05/15 [64.6s] | Train Loss: 0.4071 | Val Loss: 0.4040
4206.2s	130	☁️ [HF-SYNC] Đang tải lên Hub: v5_clean_e2e/weights/best_spotting_engine_v5.pth.tar (134.65 MB)...
4208.7s	131	✅ [HF-SYNC] Đã tải lên thành công: v5_clean_e2e/weights/best_spotting_engine_v5.pth.tar
4281.0s	132	Epoch 06/15 [64.1s] | Train Loss: 0.4056 | Val Loss: 0.4068
4353.8s	133	Epoch 07/15 [64.6s] | Train Loss: 0.4025 | Val Loss: 0.4093
4426.2s	134	Epoch 08/15 [64.1s] | Train Loss: 0.4013 | Val Loss: 0.4050
4498.6s	135	Epoch 09/15 [64.0s] | Train Loss: 0.3982 | Val Loss: 0.4025
4498.6s	136	☁️ [HF-SYNC] Đang tải lên Hub: v5_clean_e2e/weights/best_spotting_engine_v5.pth.tar (134.65 MB)...
4501.3s	137	✅ [HF-SYNC] Đã tải lên thành công: v5_clean_e2e/weights/best_spotting_engine_v5.pth.tar
4573.6s	138	Epoch 10/15 [63.9s] | Train Loss: 0.3965 | Val Loss: 0.4092
4646.4s	139	Epoch 11/15 [64.2s] | Train Loss: 0.3939 | Val Loss: 0.4023
4646.4s	140	☁️ [HF-SYNC] Đang tải lên Hub: v5_clean_e2e/weights/best_spotting_engine_v5.pth.tar (134.65 MB)...
4649.0s	141	✅ [HF-SYNC] Đã tải lên thành công: v5_clean_e2e/weights/best_spotting_engine_v5.pth.tar
4721.1s	142	Epoch 12/15 [63.8s] | Train Loss: 0.3918 | Val Loss: 0.4002
4721.1s	143	☁️ [HF-SYNC] Đang tải lên Hub: v5_clean_e2e/weights/best_spotting_engine_v5.pth.tar (134.65 MB)...
4723.6s	144	✅ [HF-SYNC] Đã tải lên thành công: v5_clean_e2e/weights/best_spotting_engine_v5.pth.tar
4795.8s	145	Epoch 13/15 [63.9s] | Train Loss: 0.3896 | Val Loss: 0.4002
4868.4s	146	Epoch 14/15 [64.2s] | Train Loss: 0.3880 | Val Loss: 0.3995
4868.4s	147	☁️ [HF-SYNC] Đang tải lên Hub: v5_clean_e2e/weights/best_spotting_engine_v5.pth.tar (134.65 MB)...
4870.9s	148	✅ [HF-SYNC] Đã tải lên thành công: v5_clean_e2e/weights/best_spotting_engine_v5.pth.tar
4943.4s	149	Epoch 15/15 [64.1s] | Train Loss: 0.3870 | Val Loss: 0.3993
4943.4s	150	☁️ [HF-SYNC] Đang tải lên Hub: v5_clean_e2e/weights/best_spotting_engine_v5.pth.tar (134.65 MB)...
4946.2s	151	✅ [HF-SYNC] Đã tải lên thành công: v5_clean_e2e/weights/best_spotting_engine_v5.pth.tar
4946.2s	152	📊 [VRAM Sau khi hoàn tất Stage 3 Spotting] GPU_0: Alloc=2849.2MB, Res=2972.0MB | GPU_1: Alloc=18.2MB, Res=44.0MB


1189.8s	79	========================================================================================
1189.8s	80	Ngưỡng (Threshold)   | Precision@30s    | Recall@30s       | F1-Score       | Số pha/trận 
1189.8s	81	========================================================================================
1189.8s	82	tau = 0.20           | 26.12          % | 95.50          % | 41.02        % | 293.8     
1189.8s	83	tau = 0.25           | 26.15          % | 95.50          % | 41.05        % | 293.5     
1189.8s	84	tau = 0.30           | 26.38          % | 95.47          % | 41.34        % | 290.9     
1189.8s	85	tau = 0.35           | 27.00          % | 94.79          % | 42.03        % | 282.2     
1189.8s	86	tau = 0.40           | 28.37          % | 85.93          % | 42.65        % | 243.5     
1189.8s	87	tau = 0.45           | 30.92          % | 71.49          % | 43.17        % | 185.8     
1189.8s	88	tau = 0.46           | 32.83          % | 65.55          % | 43.75        % | 160.5     
1189.8s	89	tau = 0.47           | 35.86          % | 56.52          % | 43.88        % | 126.7     
1189.8s	90	tau = 0.48           | 41.45          % | 42.58          % | 42.00        % | 82.6      
1189.8s	91	tau = 0.49           | 50.86          % | 7.20           % | 12.61        % | 11.4      
1189.8s	92	tau = 0.50           | 53.74          % | 1.07           % | 2.10         % | 1.6       
1189.8s	93	tau = 0.55           | 57.58          % | 0.51           % | 1.02         % | 0.7       
1189.8s	94	tau = 0.60           | 60.00          % | 0.16           % | 0.32         % | 0.2       
1189.8s	95	tau = 0.65           | 100.00         % | 0.05           % | 0.11         % | 0.0       
1189.8s	96	tau = 0.70           | 0.00           % | 0.00           % | 0.00         % | 0.0       
1189.8s	97	========================================================================================
1189.8s	98	
1189.8s	99	🎯 [NGƯỠNG TỐI ƯU TỰ NHIÊN]: tau* = 0.47 (F1: 43.88%, Precision: 35.86%, ~126.7 pha/trận)