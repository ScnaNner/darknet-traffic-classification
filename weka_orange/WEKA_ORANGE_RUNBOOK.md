# WEKA & Orange 3 Execution Runbook & Live Demo Protocol

This runbook connects the frozen Python preprocessing pipeline to **WEKA 3.8.6+** and **Orange Data Mining 3.x** so every team member can reproduce feature selection, leak-free SMOTE modeling, paired statistical significance tests, and the **<60-second live class demo**.

---

## 1. Synchronized Datasets (Zero `NaN`, Zero `Infinity`, Validated ARFF)

| Dataset File | Rows | Features | Target | Purpose |
| :--- | :---: | :---: | :--- | :--- |
| `data/processed/darknet_all_features_label1.arff` | 119,483 | 64 | `Label_1` (4 classes) | WEKA full-feature benchmark (Anonymity) |
| `data/processed/darknet_selected18_label1.arff` | 119,483 | 18 | `Label_1` (4 classes) | WEKA 18-feature benchmark (Anonymity) |
| `data/processed/darknet_all_features_label2.arff` | 119,483 | 64 | `Label_2` (8 classes) | WEKA full-feature benchmark (Application) |
| `data/processed/darknet_selected18_label2.arff` | 119,483 | 18 | `Label_2` (8 classes) | WEKA 18-feature benchmark (Application) |
| `data/processed/darknet_selected18.csv` | 119,483 | 18 | Both + `fold_id` | Orange 3 full dataset import |
| `weka_orange/demo_sample_stratified_label1.arff` | 5,000 | 18 | `Label_1` (4 classes) | Instant live demo slice (held-out Fold 0) |
| `weka_orange/demo_sample_stratified_label2.arff` | 5,000 | 18 | `Label_2` (8 classes) | Instant live demo slice (held-out Fold 0) |
| `weka_orange/demo_sample_stratified_selected18.csv` | 5,000 | 18 | Both | Orange 3 live demo CSV |

### Consensus 18 Features (Locked via `fold_id > 0` Borda Consensus)
`Idle Max`, `Idle Min`, `Flow IAT Min`, `Dst Port`, `Fwd Header Length`, `Total Length of Fwd Packet`, `Fwd Packet Length Max`, `Flow Bytes/s`, `Fwd Seg Size Min`, `Fwd Packets/s`, `Bwd Packet Length Min`, `Fwd Packet Length Min`, `Packet Length Max`, `Packet Length Min`, `FWD Init Win Bytes`, `Flow IAT Max`, `Bwd Packets/s`, `Packet Length Mean`.

---

## 2. WEKA Setup & Anti-Leakage Configuration

1. **JVM Heap Size:** Launch WEKA with at least `-Xmx8g` (e.g., edit `Info.plist` on macOS or run `java -Xmx8g -jar weka.jar`).
2. **Install SMOTE Package:** Open *Tools -> Package manager*, install **`SMOTE`**, and restart WEKA.
3. **Feature Selection Verification (*Select attributes* tab):**
   - `InfoGainAttributeEval` + `Ranker`
   - `GainRatioAttributeEval` + `Ranker`
   - `CfsSubsetEval` + `BestFirst` (Direction: Forward)
4. **Leak-Free Classification (*Classify* tab — NEVER apply SMOTE before CV):**
   - Choose `meta -> FilteredClassifier`.
   - Set `filter` to `MultiFilter` containing:
     1. `unsupervised.attribute.Standardize`
     2. `supervised.instance.SMOTE` (`nearestNeighbors = 5`, `percentage = 100.0` or targeted minority boost; `randomSeed = 42`)
   - Set `classifier` to:
     - **C4.5:** `trees.J48` (`confidenceFactor = 0.25`, `minNumObj = 2`)
     - **Random Forest:** `trees.RandomForest` (`numIterations = 150`)
     - **k-NN:** `lazy.IBk` (`KNN = 3` or `5`, `nearestNeighbourSearchAlgorithm = KDTree` for speed!)
     - **SVM:** `functions.SMO` (`kernel = RBFKernel`, `c = 10.0`)
   - Under *Test options*, select **Cross-validation Folds: 10**.

### WEKA Experimenter Paired Corrected t-Test
1. Open **WEKA Experimenter -> New**:
   - Experiment Type: `Cross-validation` (`10` folds, `1` or `10` repetitions).
   - Datasets: Add `darknet_all_features_label1.arff` and `darknet_selected18_label1.arff` (or `label2`).
   - Algorithms: Add `ZeroR`, `FilteredClassifier(J48)`, `FilteredClassifier(RandomForest)`, `FilteredClassifier(IBk-KDTree)`, `FilteredClassifier(SMO)`.
2. Run experiment, open **Analyse** tab, choose **Test base: Selected-18 or RandomForest**, **Test: Paired T-Tester (corrected)** (`alpha = 0.05`). Look for `v` (statistically significant improvement), `*` (significant degradation), or blank (no significant difference).

---

## 3. Fail-Safe `<60s` Live Class Demo Script

1. **Orange 3 Live Execution (~25 seconds):**
   - Open `weka_orange/demo_sample_stratified_selected18.csv` (or `orange_pipeline_demo.ows`) in Orange Canvas.
   - Use **Select Columns** to set `Label_1` (or `Label_2`) as Target and ignore the other label.
   - Connect **Test & Score** (10-fold CV) to **Tree**, **Random Forest**, **Gradient Boosting**, and **kNN**.
   - Open **Test & Score** + **Confusion Matrix** + **Tree Viewer** live to show macro-F1, runtime, and interpretable flow rules in under 30 seconds.
2. **WEKA Live Tree & Evaluation (~20 seconds):**
   - Open `weka_orange/demo_sample_stratified_label1.arff` in WEKA Explorer.
   - Run `FilteredClassifier(Standardize+SMOTE, J48)` with 10-fold CV -> right-click result list -> **Visualize tree** to display human-readable darknet flow thresholds (`Idle Max`, `Flow IAT Min`, `FWD Init Win Bytes`, `Fwd Seg Size Min`) live in class.
