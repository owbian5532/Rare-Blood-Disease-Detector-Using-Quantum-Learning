# Quantum Machine Learning for Anemia-Type Classification from Blood Counts

A small variational quantum classifier (a quantum circuit with trainable settings) that predicts anemia type from routine complete blood count (CBC) measurements. The model is trained on a classical simulator and then run on a real superconducting quantum chip (IQM Garnet) through qBraid-QUEST (referred to as simply qBraid throughout the rest of this file).

> **Research prototype. Not for clinical use.** Nothing here is medical advice or a diagnostic tool.

**Team:** Jacob Belenkiy, Owen Bianchi, Parth Jain, Gurucharan Mannur  **Course:** PHYS 323, Department of Physics and Astronomy, Purdue University  **Instructor:** Andreas Jung  **TA:** Noah Charles Singer

---

## 1. What this project does

1. Takes 14 CBC measurements per patient (WBC, RBC, HGB, HCT, MCV, MCH, MCHC, PLT, and others).
2. Compresses them to **4 numbers** with Linear Discriminant Analysis (LDA), one number per qubit.
3. Feeds those 4 numbers into a **4-qubit circuit** whose rotation angles are learned from data.
4. Reads out the circuit, passes the result through a small classical scoring layer, and picks one of **9 diagnoses**.
5. Trains on a simulator, then runs the trained circuit on **real quantum hardware** and compares the two.

**Data:** [Anemia Types Classification (Kaggle)](https://www.kaggle.com/datasets/ehababoelnaga/anemia-types-classification). The raw file is `diagnosed_cbc_data_v4.csv` (1,281 rows, 14 numeric columns plus a diagnosis). The cleaned version, `diagnosed_cbc_data_clean.csv`, has 1,207 rows (74 fewer; any impossible values like negatives or percentages over 100 and duplicates). Cleaning the data raised every score and roughly halved the noise (This doesn't prove the models got better). After an 80/20 stratified split of the cleaned data, the files used for modelling are `cbc_train_lda.csv` (965 rows) and `cbc_test_lda.csv` (242 rows).

Related work (not reproduced here): a paper attempting a similar task with a pretrained ResNet50, https://arxiv.org/abs/2605.23324. Our model is built from scratch instead.

## 2. The model

Per patient, with `x` = the 4 scaled LDA features (scaled into [0, π]):

```
for block r = 0, 1, 2:
    for each qubit q:
        RY(a[r,q] * x[q] + theta[r,q])      # the patient's number is re-entered in every block
        RZ(rz[r,q])                          # all blocks except the last
    if r < 2:
        CNOT(0,1), CNOT(1,2), CNOT(2,3)      # linking gates in a chain
measure all 4 qubits  ->  16 probabilities p
logits = (16 * p) @ W + bias                 # classical scoring layer, 9 outputs
prediction = argmax(logits)
```

- Re-entering the data in every block is known as *data re-uploading*.
- **185 trainable parameters** in total: 12 `a` + 12 `theta` + 8 `rz` + 144 `W` (16 x 9) + 9 `bias`.
- Qubit 0 is the least significant bit, matching Qiskit's convention.

**Training** (`final_train.py`): L-BFGS-B with exact gradients, 10 random restarts (best chosen on a validation set, then refit), class weights proportional to count^-0.5, label smoothing 0.05, L2 penalty 1e-3 on the scoring weights. The 965 training rows are split into 675 train / 145 validation / **145 fresh test** (stratified, seed 0). The fresh test set is never used for any choice.

## 3. Repository layout

Everything lives in one flat folder, so every script finds its CSV files without any path changes.

```
.
├── diagnosed_cbc_data_v4.csv                   raw Kaggle data
├── diagnosed_cbc_data_clean.csv                cleaned data
├── cbc_train_lda.csv                           LDA-compressed training set (965 rows)
├── cbc_test_lda.csv                            LDA-compressed test set (242 rows)
├── cbc_reduced.csv                             50-row reduction of the raw data (early approach)
├── cbc_reduced_clean.csv                       50-row reduction of the cleaned data (early approach)
├── LDA split.py
├── Qubit_Pattern_Comparison_VQC_v2.py
├── final_train.py
├── run_on_qpu.py
├── qpu_batch.py
├── get_results.py
├── Encoding Comparison.py
├── Encoding_Comparison_QNN.py
├── Encoding_And_Row_Quantity_Comparison_QNN.py
└── CBC Project VQC ZZ.py
```

**Pipeline used for the final results**

| File | Purpose |
|---|---|
| `LDA split.py` | Reads `diagnosed_cbc_data_clean.csv` and makes `cbc_train_lda.csv` / `cbc_test_lda.csv` (80/20 stratified split, seed 0; scaler and LDA fit on train only) |
| `Qubit_Pattern_Comparison_VQC_v2.py` | The simulator, the circuit, the exact gradients, and the loss. Run directly, it compares link patterns (chain, ring, full, star) and gates (CNOT, CZ, CRY, RZZ) |
| `final_train.py` | Trains the chain/CNOT model, scores it on the fresh test set, runs the noise study, saves `final_model/` |
| `run_on_qpu.py` | Rebuilds the trained circuit in Qiskit; `--list`, `--check`, `--run` modes. Holds the `DEVICE_ID` and `SHOTS` settings |
| `qpu_batch.py` | Sends the 145 fresh-test patients to a chip without waiting (`--submit N`), then fetches results (`--collect`) |
| `get_results.py` | Recovers the result of one finished qBraid job by its ID |

**Earlier experiments**

| File | Purpose |
|---|---|
| `Encoding Comparison.py` | Angle vs ZZ quantum-kernel SVM vs classical RBF SVM |
| `Encoding_Comparison_QNN.py` | Angle and ZZ encodings feeding a trainable circuit, vs a classical neural network |
| `Encoding_And_Row_Quantity_Comparison_QNN.py` | Angle vs ZZ encodings feeding a trainable circuit, compared with a classical neural network, as the number of training rows grows (25 to 200 rows, 10 random seeds) |
| `CBC Project VQC ZZ.py` | Qiskit `VQC` with a ZZ feature map, trained with COBYLA |
| `cbc_reduced.csv`, `cbc_reduced_clean.csv` | Output of an early PCA + k-means reduction to 50 rows (not used for the final model) |

**Files created when you run things:** `final_model/` (saved model, metrics, noise study), `results*.csv`, `qpu_jobs*.csv` (job IDs), `qpu_batch_results*.csv` and `qpu_results.csv` (hardware results).

## 4. Setup

```
pip install pandas numpy scipy scikit-learn matplotlib qiskit qbraid
```

(`qiskit-machine-learning` and `qiskit-algorithms` are only needed for `CBC Project VQC ZZ.py`.) Developed with Python 3.12 and Qiskit 2.x on qBraid Lab.

## 5. How to reproduce

```
# 1. Make the train/test files (skip if you already have them)
python "LDA split.py"

# 2. Train, evaluate and noise-test on the simulator (use --quick for a short check)
python final_train.py

# 3. Check that the rebuilt Qiskit circuit matches the trained model (no hardware, no cost)
python run_on_qpu.py --check

# 4. List the devices your qBraid account can use
python run_on_qpu.py --list
```

**Running on hardware.** Edit `DEVICE_ID` and `SHOTS` near the top of `run_on_qpu.py` (or use `sed`), then:

```
python qpu_batch.py --submit 10     # pilot; sends the next 10 unsent patients and returns immediately
python qpu_batch.py --collect       # later: fetch finished jobs and print scores
python qpu_batch.py --submit 135    # the rest
```

Jobs are recorded in a jobs CSV as soon as they are sent, so a timed-out session loses nothing. Queue times on real chips can be long. Always run the 1-patient or 10-patient pilot first and watch your credit balance.

## 6. Results

All scores below are on the **145-patient fresh test set** (never used for any choice).

### 6.1 Simulator (`final_train.py`)

| Model | Accuracy | Macro F1 | Macro F1 95% bootstrap range |
|---|---|---|---|
| Quantum, chain + CNOT | 0.779 | 0.582 | 0.460 to 0.703 |
| Quantum, no linking gates | 0.772 | 0.594 | 0.474 to 0.717 |
| Classical neural network (MLP) | 0.821 | 0.664 | 0.535 to 0.805 |

- Macro F1 averages the F1 score of each diagnosis equally, so rare diagnoses count as much as common ones.
- The linking gates did not clearly help: chain/CNOT and no-link are statistically indistinguishable here.
- The neural network is slightly ahead, but the ranges overlap.
- The original 242-row test file gives higher numbers (chain/CNOT 0.826 accuracy, 0.766 macro F1), but that file was used to choose the chain/CNOT design, so those numbers are optimistic and are not our headline.

**Noise study (simulated).** Under simulated depolarizing gate error (up to 2% per two-qubit gate), 1% readout error, and 1,024 to 16,384 shots, macro F1 stayed between about 0.55 and 0.61. The simulation is simplified, and differences of a few hundredths are within the noise of a 145-patient test set.

### 6.2 Real quantum hardware (IQM Garnet via qBraid)

Setup: all 145 fresh-test patients, 500 shots each, one job per patient, one pass.

| | Accuracy | Macro F1 |
|---|---|---|
| Real chip (IQM Garnet) | 0.779 | 0.570 |
| Perfect simulator, same patients | 0.779 | 0.582 |

- The chip and the simulator gave the same diagnosis for **134 of 145 patients (92%)**. They disagreed on 11: the chip was right where the simulator was wrong for 4, the reverse for 4, and both were wrong (differently) for 3. The equal accuracy is therefore partly a coincidence of these cancelling out.
- Average distance between the chip's outcome distribution and the ideal one: **0.077** (0 = identical, 1 = completely different).

Per-diagnosis results on the chip (counts, because several classes are tiny):

| Diagnosis | Test patients | Correct | Training patients (full file) |
|---|---|---|---|
| Healthy | 39 | 33 | 257 |
| Normocytic hypochromic anemia | 32 | 25 | 209 |
| Normocytic normochromic anemia | 30 | 26 | 201 |
| Iron deficiency anemia | 22 | 20 | 145 |
| Thrombocytopenia | 8 | 4 | 55 |
| Other microcytic anemia | 6 | 2 | 41 |
| Leukemia | 5 | 2 | 35 |
| Macrocytic anemia | 2 | 1 | 13 |
| Leukemia with thrombocytopenia | 1 | 0 | 9 |

### 6.3 Why rare diagnoses perform poorly

Diagnoses with at least about 145 training patients were classified correctly 78% to 91% of the time; those with 55 or fewer, 50% of the time or less. This is consistent with insufficient training examples. A second possible contributor is that compressing 14 measurements into 4 LDA components blurs the patterns of rare diseases with those of similar ones. We have not separated these two explanations. Most errors fall between clinically similar diagnoses (the small-cell anemias with each other, and the two normocytic types with each other).

## 7. Cost and practical notes (qBraid, as observed)

- IQM Garnet: about **30 credits per job plus about 0.145 credits per shot**, so about 102.5 credits per patient at 500 shots (100 credits = $1). The full 145-patient run is therefore roughly 14,900 credits. This was derived from two test runs; check current pricing.
- IonQ Forte was quoted at 8,030 credits for a single patient at 1,000 shots, so only a handful of patients are affordable. `ionq:ionq:qpu:forte-1` was offline when we tried. **We did not run IonQ.**
- A transient network timeout can interrupt a long `--submit`. Rerunning the same command resumes where it stopped and skips patients already recorded.
- qBraid sessions can restart and drop installed packages; reinstall with the `pip` line above.

## 8. Limitations

- **Small test set.** 145 patients, with 1 to 8 patients in each of the five rarest diagnoses. Single patients swing those scores, so we report counts for them.
- **One chip, one pass.** Hardware results come from a single run on one device, at one point in time. Chip calibration changes over time, so a repeat could differ.
- **No clear quantum advantage.** The classical neural network scored as well or slightly better on the same data. This project demonstrates that a trained circuit runs on real hardware with essentially no loss of accuracy relative to a noiseless simulation, not that it outperforms classical methods.
- **Design choice reuse.** The chain/CNOT design was selected using the original 242-row test file, which is why we report the fresh test set instead.
- **Not clinical.** The dataset is a public Kaggle dataset, the model is a prototype, and its outputs must not be used for diagnosis.

## 9. Acknowledgements

Simulator and circuit code are our own. Hardware access through qBraid-QUEST; Qiskit used for circuit construction. Credits for the hardware runs were provided by Professor Andreas Jung's grant for qBraid-QUEST.
