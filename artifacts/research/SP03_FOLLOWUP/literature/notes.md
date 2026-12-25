# SP03 follow-up, Phase F literature notes (working file; verified sources only)

Each entry was located by web search on 2026-12-25. "Read" means the full method section was
read (directly or by a fetch agent quoting the paper). "Abstract/record" means only the abstract
or a bibliographic record was seen; those entries carry no methodological claims beyond that.

## Read (full methodology)

### T4PdM — Nascimento, Liang, Figueiredo, Guarieiro (2022), arXiv:2204.03725 (preprint)
- URL: https://arxiv.org/abs/2204.03725
- Data: MaFaulDa (overhang bearing data discarded; 7 classes in its Table 2), CWRU 48 kHz drive
  end (4 classes). MaFaulDa channels: "three unidirectional accelerometers". The sampling rate
  for MaFaulDa and the segment length are not stated.
- Input: FFT per segment, then PCA from 7,500 to 4,500 components (no raw time series).
- Split: "randomly split into three disjoint sets: training, validation, and test" (57.6 / 18 /
  24.6%), stratified by fault. The paper does not state whether segments or recordings were
  split. **It reports using the test data during model development** ("using the test data for
  assessment").
- Model: 4 Transformer encoder blocks, no positional encoding ("unnecessary" after FFT), global
  average pooling. d_model, number of heads and parameter count are not stated.
- Results: MaFaulDa accuracy 99.98% (plain Transformer 98.80%); CWRU 98.00%.
- Baselines are copied from earlier work, not retrained: PdM-CNN (Souza et al. 2021, FFT +
  1D-CNN) 99.58% on MaFaulDa. Same protocol not stated.
- No noise, unseen-condition or hardware evaluation.
- Leakage-risk flags (methodological, no accusation): the split granularity is unstated, so
  windows of one recording may sit in train and test; the test set was used for model
  selection. The 0.4 pp Transformer-over-CNN margin is compared across different protocols.

## Abstract / record level

### Ding, Jia, Miao, Cao (2022) "A novel time-frequency Transformer based on self-attention mechanism and its application in fault diagnosis of rolling bearings", MSSP 168, 108616 — READ
- DOI 10.1016/j.ymssp.2021.108616; arXiv:2104.09079
- Data: the authors' own ABLT-1A rig, zero load. 6308: 7 classes, 1 channel at 12.8 kHz, one
  speed. 6205: 6 classes, 3 channels at 12 kHz, 4 speeds. Segments of 1,024 samples (~80 ms);
  stride and overlap not stated.
- Input: synchrosqueezed wavelet transform, 1280x2560 resized to 224x224; each time column is one
  token, with a learnable 1D position encoding and a class token.
- Split: random 60/20/20 over segments ("randomly divided"), within each speed subset. The
  "different conditions" test mixes all speeds in train and test.
- Model: 6 layers, d=64, 8 heads, d_ff=256; 335k params. Tuned on its validation split.
- Baselines (same SWT input): DNN, ResNet18, GRU with "standardized" settings (no comparable
  search described). Results: TFT 99.94 / 99.97%, ResNet18 92.56 / 92.65%.
- Its own sweeps: no position encoding 97.77% vs 99.94% (1D learned); d=16 / 32 gives 99.1–99.2%;
  1 head 94.5%. No attention-removal ablation.
- Noise shown only as a figure; no cross-condition, latency or hardware results; the SWT cost is
  not counted.
- Reading: the Transformer advantage sits under (a) random segment splits within recordings,
  (b) a heavy time-frequency front end, (c) a tuned Transformer vs baselines run at fixed
  settings, and (d) 30-40x more parameters than our T1.

### Foumani, Tan, Webb, Salehi (2024) "Improving position encoding of transformers for multivariate time series classification" (ConvTran), Data Min. Knowl. Discov. 38
- DOI 10.1007/s10618-023-00948-2; arXiv:2305.16642
- tAPE (absolute) + eRPE (relative) position encodings + convolutional input encoding; better than
  CNN and Transformer baselines on 32 UEA multivariate datasets. Relevant to the requirement-5
  question (relative positions, conv embedding).

### Zeng, Chen, Zhang, Xu (2023) "Are Transformers Effective for Time Series Forecasting?", AAAI 37(9)
- DOI 10.1609/aaai.v37i9.26317; arXiv:2205.13504
- One-layer linear models (DLinear) beat Transformer forecasters on 9 datasets; argues
  permutation-invariant self-attention loses temporal order. Forecasting, not classification:
  cited only as evidence that Transformer gains in time series often come from other design
  choices.

### Zhao et al. (2020) "Deep learning algorithms for rotating machinery intelligent diagnosis: an open source benchmark study", ISA Transactions (volume/pages to verify)
- arXiv:2003.03315; code github.com/ZhaoZhibin/DL-based-Intelligent-Diagnosis-Benchmark
- Unified benchmark of MLP / CNN / RNN / AE families under two split strategies and several input
  formats; argues cross-paper comparisons are unreliable because of differing data and
  hyperparameters.

### Hendriks, Dumond, Knox (2022) "Towards better benchmarking using the CWRU bearing fault dataset", MSSP 169
- British Library record (2022-04-15). Identifies that common CWRU domain-shift splits reuse the
  same physical bearings; proposes splits by independent bearings. DOI to verify.

### Wheat, Mohrenschildt, Habibi, Al-Ani (2024) "Impact of data leakage in vibration signals used for bearing fault diagnosis", IEEE Access 12, 169879-169895
- DOI 10.1109/ACCESS.2024.3497716 (McMaster repository)
- Six methods, two datasets, three splitting methods: > 40% accuracy drop depending on the split;
  of 55 Paderborn papers, 10 likely affected and only 6 handle it properly.

### Vieira, Bauler, Rosa, Silva (2025/2026) "Towards a more realistic evaluation of machine learning models for bearing fault diagnosis", arXiv:2509.22267 (v3, 3 Mar 2026; preprint) — READ
- Code github.com/gama-ufsc/bearing-data-leakage. Datasets UORED-VAFCLS, Paderborn, CWRU.
- Leakage taxonomy: segmentation-level (segments of one signal on both sides) and bearing-level
  (the same physical bearing on both sides, via condition-wise or, worse, repetition-wise splits).
- WDCNN (1D CNN, ~172k params) with a fixed training set, macro AUROC, time-domain input:
  - Paderborn: 54.2 (no leakage), 84.8 (condition-wise), 99.65 (repetition-wise), 99.65 (segmentation).
  - CWRU: 63.2 (no leakage), 100.0 (condition-wise), 100 (segmentation).
- After tuning, leakage-free: RF beats WDCNN on CWRU (84.3 vs 63.2–74.5 AUROC) and on Paderborn (time
  domain). No Transformer is evaluated.
- Survey: none of 18 sampled 2025 papers used a bearing-wise split (8 random, 9 condition-wise).
- Recommendations: bearing-wise splits, hyperparameters chosen without the evaluation set,
  shallow baselines, shared splits.
- Relevance to MAFAULDA: one test rig, and each fault setup is one physical configuration
  recorded at ~49 speeds. Our random split is the analogue of their condition-wise (speed) split.
  Our grouped severity hold-outs are closer to a "new fault instance" split, but bearing faults
  still share the same physical defective bearings across the 0/6/20/35 g mass levels, so even
  sev_max_nmid is not bearing-wise for the bearing class. This is a disclosed limitation.

### Rosa et al. (2024) "Benchmarking deep learning models for bearing fault diagnosis using the CWRU dataset: a multi-label approach", arXiv:2407.14625
- Notes the single healthy-bearing configuration of CWRU: multiclass formulations cannot fully
  remove healthy-class leakage; accuracy unrealistic under imbalance.

### BearingPGA-Net (2023), arXiv:2307.16363
- Compact CNN with decoupled knowledge distillation, Verilog on FPGA; > 200x faster than CPU,
  < 0.4% F1 drop (own bearing data). The FPGA deployments found are CNN / SVM; no
  Transformer-on-FPGA fault diagnosis paper was found in this search.

### Ahmed & Nandi (2023) "Convolutional-Transformer model with long-range temporal dependencies for bearing fault diagnosis using vibration signals", Machines 11(7) 746 — READ
- DOI 10.3390/machines11070746
- Data: in-house rig (6 classes, 48 kHz, 2 accelerometers, 16 speeds, 6,000-point segments) and
  CWRU drive end at a single 3 HP load (10 classes, 2,400-point segments). Raw 1D input.
- Split: "training sets were randomly selected from the data, and the remaining portions were
  used for testing" (60/70/80%, 30 trials); no split by load, speed or condition; segment overlap
  not discussed.
- Model: 2-layer CNN + 6-layer Transformer (hidden 128, 8 heads); parameters chosen by "iterative
  experimentation" without a described validation set.
- Results 99.43-100% (in-house), 99.18-100% (CWRU). The baselines are literature numbers, not
  retrained. No pure-Transformer or CNN-only baseline, no attention ablation, no noise or
  condition-shift test.
- **Correction:** a search snippet attributed a "pure Transformer 64.72% under changing
  operating conditions" result to this paper; the full text contains no such number. The claim
  is not used in the report.

### Other MaFaulDa results seen (search snippets only; protocols unknown)
- Souza et al. 2021 PdM-CNN (FFT + 1D-CNN) 99.58% (as quoted in T4PdM).
- Marins et al. 2017 SBM + RF 98.5%; Nath 2021 GRU 98.3% (as quoted in T4PdM).

### Souza, Nascimento, Miranda, Silva, Lepikson (2021) "Deep learning for diagnosis and classification of faults in industrial rotating machinery", Computers & Industrial Engineering 153, 107060 — record level
- PdM-CNN: FFT + 1D-CNN; MaFaulDa and CWRU; 99.58% on MaFaulDa (as quoted by T4PdM). One sensor
  set. Split protocol not verified (full text not read); DOI to verify.

### Nie, Nguyen, Sinthong, Kalagnanam (2023) "A time series is worth 64 words: long-term forecasting with Transformers" (PatchTST), ICLR 2023 — abstract level
- arXiv:2211.14730. Patching sub-series into tokens keeps local semantics and cuts attention cost
  quadratically; channel independence. Supports the stem / patch-tokenization arm (H1) of our
  study: Transformers in time series work best when tokens already carry local structure.

### Limited-data evidence (search level; not read in full)
- FaultFormer (arXiv:2312.02380): Transformers without pretraining do poorly in low-data settings,
  attributed to missing inductive bias; self-supervised pretraining narrows the gap.
- arXiv:2509.11053 (advanced CNN under limited data): a Siamese ViT overfits to near-random
  validation accuracy at about 20 samples per class.
- No Transformer-on-FPGA machinery fault-diagnosis implementation was found. BearingPGA-Net
  (arXiv:2307.16363, CNN) and a 1D depthwise-separable CNN (Sensors 2024, PMC11644920) are the
  FPGA deployments found.
