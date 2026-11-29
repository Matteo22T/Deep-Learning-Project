```python
import os, glob, json
import numpy as np

print("CWD files:", os.listdir("."))
for root, dirs, files in os.walk("."):
    for f in files:
        print(os.path.join(root, f))

# Verify baseline metrics and exact arithmetic from summary_report.json
n_patients = 50
os_pos, os_neg = 30, 20
pfs_pos, pfs_neg = 28, 22

os_prev = os_pos / n_patients
pfs_prev = pfs_pos / n_patients

# Constant-probability Brier score baseline = p * (1 - p)
os_brier_base = os_prev * (1 - os_prev)
pfs_brier_base = pfs_prev * (1 - pfs_prev)

# Majority-class accuracy baseline = max(p, 1-p)
os_maj_acc = max(os_prev, 1 - os_prev)
pfs_maj_acc = max(pfs_prev, 1 - pfs_prev)

# Majority-class F1 baseline = 2*p / (1 + p)
os_maj_f1 = 2 * os_prev / (1 + os_prev)
pfs_maj_f1 = 2 * pfs_prev / (1 + pfs_prev)

print(
    f"OS prevalence: {os_prev:.2f}, Brier baseline: {os_brier_base:.4f}, Maj Acc: {os_maj_acc:.2f}, Maj F1: {os_maj_f1:.4f}"
)
print(
    f"PFS prevalence: {pfs_prev:.2f}, Brier baseline: {pfs_brier_base:.4f}, Maj Acc: {pfs_maj_acc:.2f}, Maj F1: {pfs_maj_f1:.4f}"
)

# Check difference between fold mean and pooled OOF ROC-AUC
os_fold_auc, os_oof_auc = 0.5, 0.49166666666666664
pfs_fold_auc, pfs_oof_auc = 0.477, 0.4366883116883117
print(f"OS AUC diff (fold - oof): {os_fold_auc - os_oof_auc:.4f}")
print(f"PFS AUC diff (fold - oof): {pfs_fold_auc - pfs_oof_auc:.4f}")

# Check epochs across folds
fold_epochs = {
    0: [3, 25, 1, 17],
    1: [4, 11, 17, 3],
    2: [1, 1, 2, 1],
    3: [2, 2, 5, 12],
    4: [1, 31, 2, 4],
}
medians = [10, 8, 1, 4, 3]
for k, eps in fold_epochs.items():
    print(
        f"Fold {k}: inner={eps}, raw_median={np.median(eps)}, min={min(eps)}, max={max(eps)}"
    )
print(
    f"Outer median epochs: {medians}, mean={np.mean(medians):.2f}, median={np.median(medians):.1f}"
)

# Check clinical consistency violation rates
print(f"Prob violations: 26/50 = {26 / 50 * 100:.1f}%")
print(f"Binary violations: 4/50 = {4 / 50 * 100:.1f}%")

# Check loss decomposition (total loss - OS_loss - PFS_loss = L2 penalty term)
fold_losses = {
    0: (
        3.3021512031555176,
        0.8526425957679749,
        1.0077309608459473,
        2.828871250152588,
        0.5991899371147156,
        0.7233157753944397,
    ),
    1: (
        2.374401330947876,
        0.9243292212486267,
        0.8003999590873718,
        1.8442891836166382,
        0.6643204689025879,
        0.5518196821212769,
    ),
    2: (
        2.643653631210327,
        1.288795828819275,
        1.1755343675613403,
        2.643653631210327,
        1.288795828819275,
        1.1755343675613403,
    ),
    3: (
        1.8409545421600342,
        0.8211881518363953,
        0.8261966705322266,
        1.77716064453125,
        0.929882824420929,
        0.7522401809692383,
    ),
    4: (
        1.6969236135482788,
        0.8108537793159485,
        0.8209459185600281,
        1.3472594022750854,
        0.5924362540245056,
        0.6897575259208679,
    ),
}
for k, (l_start, os_s, pfs_s, l_end, os_e, pfs_e) in fold_losses.items():
    reg_s = l_start - (os_s + pfs_s)
    reg_e = l_end - (os_e + pfs_e)
    print(
        f"Fold {k}: start total={l_start:.3f} (OS+PFS={os_s + pfs_s:.3f}, L2_reg={reg_s:.3f}) -> end total={l_end:.3f} (OS+PFS={os_e + pfs_e:.3f}, L2_reg={reg_e:.3f})"
    )
```

```text
CWD files: ['training_histories.json', 'summary_report.json', 'summary_metrics.csv', 'outer_fold_metrics.csv', 'oof_predictions.csv', 'inner_cv_candidates.csv', 'canonical_m6_selection.csv', 'canonical_m6_config.yaml', 'input_file_2.png', 'input_file_1.png', 'input_file_0.png', 'nested_cv_real_only.zip', 'experiment_config.yaml', 'metrics.py', 'bootstrap_ci.py', 'reproducibility.py', 'trainer.py', 'model.py', 'test_preprocessing.py', 'test_evaluation.py', 'config_preprocessing.yaml', 'config.py', 'scaler.py', 'aggregator.py', 'loader.py', 'splitter.py']
./training_histories.json
./summary_report.json
./summary_metrics.csv
./outer_fold_metrics.csv
./oof_predictions.csv
./inner_cv_candidates.csv
./canonical_m6_selection.csv
./canonical_m6_config.yaml
./input_file_2.png
./input_file_1.png
./input_file_0.png
./nested_cv_real_only.zip
./experiment_config.yaml
./metrics.py
./bootstrap_ci.py
./reproducibility.py
./trainer.py
./model.py
./test_preprocessing.py
./test_evaluation.py
./config_preprocessing.yaml
./config.py
./scaler.py
./aggregator.py
./loader.py
./splitter.py
OS prevalence: 0.60, Brier baseline: 0.2400, Maj Acc: 0.60, Maj F1: 0.7500
PFS prevalence: 0.56, Brier baseline: 0.2464, Maj Acc: 0.56, Maj F1: 0.7179
OS AUC diff (fold - oof): 0.0083
PFS AUC diff (fold - oof): 0.0403
Fold 0: inner=[3, 25, 1, 17], raw_median=10.0, min=1, max=25
Fold 1: inner=[4, 11, 17, 3], raw_median=7.5, min=3, max=17
Fold 2: inner=[1, 1, 2, 1], raw_median=1.0, min=1, max=2
Fold 3: inner=[2, 2, 5, 12], raw_median=3.5, min=2, max=12
Fold 4: inner=[1, 31, 2, 4], raw_median=3.0, min=1, max=31
Outer median epochs: [10, 8, 1, 4, 3], mean=5.20, median=4.0
Prob violations: 26/50 = 52.0%
Binary violations: 4/50 = 8.0%
Fold 0: start total=3.302 (OS+PFS=1.860, L2_reg=1.442) -> end total=2.829 (OS+PFS=1.323, L2_reg=1.506)
Fold 1: start total=2.374 (OS+PFS=1.725, L2_reg=0.650) -> end total=1.844 (OS+PFS=1.216, L2_reg=0.628)
Fold 2: start total=2.644 (OS+PFS=2.464, L2_reg=0.179) -> end total=2.644 (OS+PFS=2.464, L2_reg=0.179)
Fold 3: start total=1.841 (OS+PFS=1.647, L2_reg=0.194) -> end total=1.777 (OS+PFS=1.682, L2_reg=0.095)
Fold 4: start total=1.697 (OS+PFS=1.632, L2_reg=0.065) -> end total=1.347 (OS+PFS=1.282, L2_reg=0.065)


```

```python
import pandas as pd
import numpy as np

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 100)

print("=== outer_fold_metrics.csv ===")
df_outer = pd.read_csv("outer_fold_metrics.csv")
print(df_outer)

print("\n=== canonical_m6_selection.csv ===")
df_m6 = pd.read_csv("canonical_m6_selection.csv")
print(df_m6.sort_values("macro_roc_auc", ascending=False))

print("\n=== summary_metrics.csv ===")
df_sum = pd.read_csv("summary_metrics.csv")
print(df_sum)

print("\n=== oof_predictions.csv summary ===")
df_oof = pd.read_csv("oof_predictions.csv")
print(f"Shape: {df_oof.shape}, unique patients: {df_oof['base_patient_id'].nunique()}")
print(
    df_oof[
        [
            "timepoint_count",
            "y_true_OS_1y",
            "y_prob_OS_1y",
            "y_true_PFS_1y",
            "y_prob_PFS_1y",
        ]
    ].describe()
)

print("\n=== Per-outer-fold probability distribution (calibration shift check) ===")
print(
    df_oof.groupby("outer_fold_idx")[["y_prob_OS_1y", "y_prob_PFS_1y"]].agg(
        ["mean", "std", "min", "max"]
    )
)

print("\n=== Single vs Dual timepoint OOF accuracy ===")
df_oof["os_correct"] = (
    (df_oof["y_prob_OS_1y"] >= 0.5).astype(int) == df_oof["y_true_OS_1y"]
).astype(int)
df_oof["pfs_correct"] = (
    (df_oof["y_prob_PFS_1y"] >= 0.5).astype(int) == df_oof["y_true_PFS_1y"]
).astype(int)
print(
    df_oof.groupby("timepoint_count")[
        ["os_correct", "pfs_correct", "y_prob_OS_1y", "y_prob_PFS_1y"]
    ].agg(["count", "mean"])
)

print("\n=== Inner CV candidates: mean vs concat comparison ===")
print(
    df_m6.groupby("aggregation_strategy")[
        [
            "macro_roc_auc",
            "OS_1y_roc_auc",
            "PFS_1y_roc_auc",
            "macro_pr_auc",
            "macro_brier_score",
            "median_best_epoch_20_inner",
        ]
    ].agg(["mean", "std", "min", "max"])
)

print("\n=== Inner CV candidates: top 5 vs bottom 5 ===")
cols_show = [
    "candidate_id",
    "aggregation_strategy",
    "override_hidden_units",
    "override_dropout",
    "override_l2",
    "outer_fold_wins",
    "median_best_epoch_20_inner",
    "macro_roc_auc",
    "OS_1y_roc_auc",
    "PFS_1y_roc_auc",
    "macro_pr_auc",
    "macro_brier_score",
]
print(
    df_m6.sort_values("macro_roc_auc", ascending=False)[cols_show].to_string(
        index=False
    )
)
```

```text
=== outer_fold_metrics.csv ===
   outer_fold_idx  target selected_candidate_id selected_strategy  selected_median_epoch  n_patients  n_positive  n_negative  tp  tn  fp  fn   roc_auc    pr_auc        f1  accuracy  sensitivity   
0               0   OS_1y             c007_mean              mean                     10          10           6           4   6   2   2   0  0.750000  0.800000  0.857143       0.8     1.000000  \
1               0  PFS_1y             c007_mean              mean                     10          10           6           4   4   3   1   2  0.708333  0.786111  0.727273       0.7     0.666667   
2               1   OS_1y             c005_mean              mean                      8          10           6           4   4   1   3   2  0.500000  0.634722  0.615385       0.5     0.666667   
3               1  PFS_1y             c005_mean              mean                      8          10           6           4   4   1   3   2  0.708333  0.870833  0.615385       0.5     0.666667   
4               2   OS_1y           c009_concat            concat                      1          10           6           4   3   1   3   3  0.208333  0.493386  0.500000       0.4     0.500000   
5               2  PFS_1y           c009_concat            concat                      1          10           6           4   0   2   2   6  0.208333  0.491071  0.000000       0.2     0.000000   
6               3   OS_1y             c006_mean              mean                      4          10           6           4   4   2   2   2  0.666667  0.837500  0.666667       0.6     0.666667   
7               3  PFS_1y             c006_mean              mean                      4          10           5           5   3   1   4   2  0.360000  0.574603  0.500000       0.4     0.600000   
8               4   OS_1y             c004_mean              mean                      3          10           6           4   2   2   2   4  0.375000  0.560516  0.400000       0.4     0.333333   
9               4  PFS_1y             c004_mean              mean                      3          10           5           5   3   2   3   2  0.400000  0.588889  0.545455       0.5     0.600000   

   specificity  brier_score  
0         0.50     0.207836  
1         0.75     0.229868  
2         0.25     0.271505  
3         0.25     0.242502  
4         0.25     0.477822  
5         0.50     0.471269  
6         0.50     0.211570  
7         0.20     0.348996  
8         0.50     0.298707  
9         0.40     0.287935  

=== canonical_m6_selection.csv ===
   candidate_id  candidate_idx aggregation_strategy  override_dropout override_hidden_units  override_l2  outer_fold_wins  n_inner_folds_total  median_best_epoch_20_inner  macro_roc_auc   
5     c005_mean              5                 mean               0.5                  [32]        0.010                1                   20                           3       0.617417  \
4     c004_mean              4                 mean               0.5                  [32]        0.001                1                   20                           1       0.614792   
6     c006_mean              6                 mean               0.5              [64, 32]        0.001                1                   20                           5       0.577167   
15  c015_concat             15               concat               0.5              [64, 32]        0.010                0                   20                           1       0.576750   
7     c007_mean              7                 mean               0.5              [64, 32]        0.010                1                   20                           9       0.574375   
3     c003_mean              3                 mean               0.3              [64, 32]        0.010                0                   20                           3       0.571083   
0     c000_mean              0                 mean               0.3                  [32]        0.001                0                   20                           2       0.569208   
1     c001_mean              1                 mean               0.3                  [32]        0.010                0                   20                           1       0.567625   
11  c011_concat             11               concat               0.3              [64, 32]        0.010                0                   20                           1       0.557792   
8   c008_concat              8               concat               0.3                  [32]        0.001                0                   20                           1       0.548917   
14  c014_concat             14               concat               0.5              [64, 32]        0.001                0                   20                           1       0.544000   
12  c012_concat             12               concat               0.5                  [32]        0.001                0                   20                           1       0.530042   
13  c013_concat             13               concat               0.5                  [32]        0.010                0                   20                           1       0.524875   
9   c009_concat              9               concat               0.3                  [32]        0.010                1                   20                           1       0.522417   
2     c002_mean              2                 mean               0.3              [64, 32]        0.001                0                   20                           2       0.522125   
10  c010_concat             10               concat               0.3              [64, 32]        0.001                0                   20                           1       0.513792   

    OS_1y_roc_auc  PFS_1y_roc_auc  macro_pr_auc  OS_1y_pr_auc  PFS_1y_pr_auc  macro_f1  OS_1y_f1  PFS_1y_f1  macro_accuracy  OS_1y_accuracy  PFS_1y_accuracy  macro_sensitivity  OS_1y_sensitivity   
5        0.602083        0.632750      0.730256      0.740198       0.720313  0.616105  0.623091   0.609119          0.5775           0.580            0.575           0.660000           0.666667  \
4        0.583333        0.646250      0.749855      0.751888       0.747821  0.611383  0.632556   0.590209          0.5700           0.580            0.560           0.652500           0.675000   
6        0.600000        0.554333      0.705756      0.735681       0.675831  0.684467  0.701155   0.667779          0.6050           0.625            0.585           0.770833           0.775000   
15       0.583333        0.570167      0.722685      0.743548       0.701821  0.575290  0.581461   0.569118          0.5675           0.570            0.565           0.614167           0.625000   
7        0.579167        0.569583      0.707810      0.722791       0.692829  0.628507  0.659417   0.597598          0.5675           0.570            0.565           0.682500           0.741667   
3        0.591667        0.550500      0.713129      0.741042       0.685217  0.612720  0.599983   0.625456          0.5575           0.545            0.570           0.658333           0.641667   
0        0.583333        0.555083      0.704778      0.729593       0.679962  0.607148  0.664590   0.549705          0.5500           0.580            0.520           0.653333           0.733333   
1        0.581250        0.554000      0.698901      0.719497       0.678306  0.586540  0.616066   0.557014          0.5550           0.565            0.545           0.630000           0.641667   
11       0.587500        0.528083      0.690500      0.723211       0.657789  0.576027  0.568497   0.583557          0.5425           0.540            0.545           0.644167           0.625000   
8        0.527083        0.570750      0.689923      0.683409       0.696437  0.601784  0.609323   0.594244          0.5550           0.545            0.565           0.611667           0.616667   
14       0.520833        0.567167      0.684532      0.688125       0.680938  0.563392  0.581153   0.545631          0.5400           0.530            0.550           0.597500           0.608333   
12       0.535417        0.524667      0.684148      0.709474       0.658823  0.590756  0.597973   0.583540          0.5450           0.560            0.530           0.634167           0.616667   
13       0.529167        0.520583      0.668641      0.696184       0.641097  0.625542  0.668287   0.582797          0.5700           0.605            0.535           0.655833           0.691667   
9        0.489583        0.555250      0.687197      0.690155       0.684238  0.538186  0.567588   0.508785          0.5225           0.535            0.510           0.537500           0.575000   
2        0.520833        0.523417      0.672154      0.687103       0.657206  0.600868  0.627410   0.574326          0.5475           0.575            0.520           0.672500           0.675000   
10       0.516667        0.510917      0.675808      0.690747       0.660869  0.535574  0.547673   0.523476          0.5075           0.510            0.505           0.559167           0.566667   

    PFS_1y_sensitivity  macro_specificity  OS_1y_specificity  PFS_1y_specificity  macro_brier_score  OS_1y_brier_score  PFS_1y_brier_score  
5             0.653333            0.46125             0.4500              0.4725           0.246090           0.245727            0.246452  
4             0.630000            0.46000             0.4375              0.4825           0.240915           0.241557            0.240273  
6             0.766667            0.37625             0.4000              0.3525           0.244164           0.239468            0.248860  
15            0.603333            0.49625             0.4875              0.5050           0.283924           0.285702            0.282146  
7             0.623333            0.39875             0.3125              0.4850           0.248808           0.249241            0.248375  
3             0.675000            0.42500             0.4000              0.4500           0.240895           0.233551            0.248240  
0             0.573333            0.40250             0.3500              0.4550           0.253104           0.248569            0.257638  
1             0.618333            0.46000             0.4500              0.4700           0.252552           0.243892            0.261212  
11            0.663333            0.40375             0.4125              0.3950           0.300717           0.290792            0.310642  
8             0.606667            0.47375             0.4375              0.5100           0.308426           0.320892            0.295959  
14            0.586667            0.45375             0.4125              0.4950           0.297065           0.300721            0.293410  
12            0.651667            0.42875             0.4750              0.3825           0.314064           0.314579            0.313549  
13            0.620000            0.45375             0.4750              0.4325           0.315830           0.296682            0.334977  
9             0.500000            0.50125             0.4750              0.5275           0.328362           0.338898            0.317827  
2             0.670000            0.38000             0.4250              0.3350           0.259691           0.254472            0.264909  
10            0.551667            0.43750             0.4250              0.4500           0.305425           0.302743            0.308107  

=== summary_metrics.csv ===
    target       metric  fold_mean  fold_student_t_ci_low  fold_student_t_ci_high  fold_n_valid  fold_n_invalid  oof_point_estimate  oof_bootstrap_ci_low  oof_bootstrap_ci_high   
0    OS_1y      roc_auc   0.500000               0.228694                0.771306             5               0            0.491667              0.328292               0.665042  \
1    OS_1y       pr_auc   0.665225               0.479736                0.850713             5               0            0.591807              0.515035               0.755933   
2    OS_1y           f1   0.607839               0.392332                0.823346             5               0            0.622951              0.483871               0.738462   
3    OS_1y     accuracy   0.540000               0.332230                0.747770             5               0            0.540000              0.400000               0.680000   
4    OS_1y  sensitivity   0.633333               0.326386                0.940281             5               0            0.633333              0.466667               0.800000   
5    OS_1y  specificity   0.400000               0.229978                0.570022             5               0            0.400000              0.200000               0.650000   
6    OS_1y  brier_score   0.293488               0.156713                0.430263             5               0            0.293488              0.233979               0.362868   
7   PFS_1y      roc_auc   0.477000               0.200169                0.753831             5               0            0.436688              0.274351               0.597403   
8   PFS_1y       pr_auc   0.662302               0.464789                0.859814             5               0            0.573296              0.476350               0.735484   
9   PFS_1y           f1   0.477622               0.129442                0.825803             5               0            0.509091              0.352941               0.642857   
10  PFS_1y     accuracy   0.460000               0.234441                0.685559             5               0            0.460000              0.320000               0.600000   
11  PFS_1y  sensitivity   0.506667               0.152557                0.860777             5               0            0.500000              0.321429               0.714286   
12  PFS_1y  specificity   0.420000               0.147258                0.692742             5               0            0.409091              0.226136               0.590909   
13  PFS_1y  brier_score   0.316114               0.193816                0.438412             5               0            0.316114              0.256422               0.377700   

    oof_bootstrap_n_valid  oof_bootstrap_n_invalid  
0                    2000                        0  
1                    2000                        0  
2                    2000                        0  
3                    2000                        0  
4                    2000                        0  
5                    2000                        0  
6                    2000                        0  
7                    2000                        0  
8                    2000                        0  
9                    2000                        0  
10                   2000                        0  
11                   2000                        0  
12                   2000                        0  
13                   2000                        0  

=== oof_predictions.csv summary ===
Shape: (50, 8), unique patients: 50
       timepoint_count  y_true_OS_1y  y_prob_OS_1y  y_true_PFS_1y  y_prob_PFS_1y
count        50.000000     50.000000     50.000000      50.000000      50.000000
mean          1.260000      0.600000      0.571761       0.560000       0.529263
std           0.443087      0.494872      0.214889       0.501427       0.207675
min           1.000000      0.000000      0.039253       0.000000       0.007214
25%           1.000000      0.000000      0.409447       0.000000       0.415928
50%           1.000000      1.000000      0.619117       1.000000       0.537320
75%           1.750000      1.000000      0.724667       1.000000       0.699307
max           2.000000      1.000000      0.996771       1.000000       0.884537

=== Per-outer-fold probability distribution (calibration shift check) ===
               y_prob_OS_1y                               y_prob_PFS_1y                              
                       mean       std       min       max          mean       std       min       max
outer_fold_idx                                                                                       
0                  0.639487  0.194315  0.274418  0.927398      0.578118  0.198670  0.361971  0.884537
1                  0.604287  0.186671  0.293448  0.797254      0.605747  0.161612  0.323381  0.803806
2                  0.529906  0.335361  0.039253  0.996771      0.334856  0.249683  0.007214  0.822336
3                  0.584410  0.152468  0.400696  0.800545      0.537757  0.193673  0.142733  0.730993
4                  0.500717  0.170553  0.288655  0.730376      0.589838  0.118623  0.424653  0.759162

=== Single vs Dual timepoint OOF accuracy ===
                os_correct           pfs_correct           y_prob_OS_1y           y_prob_PFS_1y          
                     count      mean       count      mean        count      mean         count      mean
timepoint_count                                                                                          
1                       37  0.621622          37  0.459459           37  0.592916            37  0.519706
2                       13  0.307692          13  0.461538           13  0.511553            13  0.556464

=== Inner CV candidates: mean vs concat comparison ===
                     macro_roc_auc                               OS_1y_roc_auc                               PFS_1y_roc_auc                              macro_pr_auc                                 
                              mean       std       min       max          mean       std       min       max           mean       std       min      max         mean       std       min       max   
aggregation_strategy                                                                                                                                                                                  
concat                    0.539823  0.020998  0.513792  0.576750      0.536198  0.033332  0.489583  0.587500       0.543448  0.024874  0.510917  0.57075     0.687929  0.015874  0.668641  0.722685  \
mean                      0.576724  0.029912  0.522125  0.617417      0.580208  0.025491  0.520833  0.602083       0.573240  0.042998  0.523417  0.64625     0.710330  0.022719  0.672154  0.749855   

                     macro_brier_score                               median_best_epoch_20_inner                    
                                  mean       std       min       max                       mean       std min max  
aggregation_strategy                                                                                               
concat                        0.306727  0.013410  0.283924  0.328362                       1.00  0.000000   1   1  
mean                          0.248277  0.006574  0.240895  0.259691                       3.25  2.659216   1   9  

=== Inner CV candidates: top 5 vs bottom 5 ===
candidate_id aggregation_strategy override_hidden_units  override_dropout  override_l2  outer_fold_wins  median_best_epoch_20_inner  macro_roc_auc  OS_1y_roc_auc  PFS_1y_roc_auc  macro_pr_auc  macro_brier_score
   c005_mean                 mean                  [32]               0.5        0.010                1                           3       0.617417       0.602083        0.632750      0.730256           0.246090
   c004_mean                 mean                  [32]               0.5        0.001                1                           1       0.614792       0.583333        0.646250      0.749855           0.240915
   c006_mean                 mean              [64, 32]               0.5        0.001                1                           5       0.577167       0.600000        0.554333      0.705756           0.244164
 c015_concat               concat              [64, 32]               0.5        0.010                0                           1       0.576750       0.583333        0.570167      0.722685           0.283924
   c007_mean                 mean              [64, 32]               0.5        0.010                1                           9       0.574375       0.579167        0.569583      0.707810           0.248808
   c003_mean                 mean              [64, 32]               0.3        0.010                0                           3       0.571083       0.591667        0.550500      0.713129           0.240895
   c000_mean                 mean                  [32]               0.3        0.001                0                           2       0.569208       0.583333        0.555083      0.704778           0.253104
   c001_mean                 mean                  [32]               0.3        0.010                0                           1       0.567625       0.581250        0.554000      0.698901           0.252552
 c011_concat               concat              [64, 32]               0.3        0.010                0                           1       0.557792       0.587500        0.528083      0.690500           0.300717
 c008_concat               concat                  [32]               0.3        0.001                0                           1       0.548917       0.527083        0.570750      0.689923           0.308426
 c014_concat               concat              [64, 32]               0.5        0.001                0                           1       0.544000       0.520833        0.567167      0.684532           0.297065
 c012_concat               concat                  [32]               0.5        0.001                0                           1       0.530042       0.535417        0.524667      0.684148           0.314064
 c013_concat               concat                  [32]               0.5        0.010                0                           1       0.524875       0.529167        0.520583      0.668641           0.315830
 c009_concat               concat                  [32]               0.3        0.010                1                           1       0.522417       0.489583        0.555250      0.687197           0.328362
   c002_mean                 mean              [64, 32]               0.3        0.001                0                           2       0.522125       0.520833        0.523417      0.672154           0.259691
 c010_concat               concat              [64, 32]               0.3        0.001                0                           1       0.513792       0.516667        0.510917      0.675808           0.305425


```

```python
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

df_inner = pd.read_csv("inner_cv_candidates.csv")
print("=== Winning candidates per outer fold (from inner_cv_candidates.csv) ===")
winners = df_inner[df_inner["selected_for_outer_fold"] == True]
print(
    winners[
        [
            "outer_fold_idx",
            "candidate_id",
            "aggregation_strategy",
            "override_hidden_units",
            "override_dropout",
            "override_l2",
            "median_best_epoch",
            "inner_best_epochs",
            "macro_roc_auc",
            "OS_1y_roc_auc",
            "PFS_1y_roc_auc",
            "macro_brier_score",
        ]
    ].to_string(index=False)
)

print("\n=== Top 3 candidates in Outer Fold 2 ===")
f2 = df_inner[df_inner["outer_fold_idx"] == 2].sort_values(
    "macro_roc_auc", ascending=False
)
print(
    f2[
        [
            "candidate_id",
            "aggregation_strategy",
            "override_hidden_units",
            "override_dropout",
            "override_l2",
            "median_best_epoch",
            "macro_roc_auc",
            "OS_1y_roc_auc",
            "PFS_1y_roc_auc",
            "macro_brier_score",
        ]
    ]
    .head(5)
    .to_string(index=False)
)

print("\n=== Inner best_epoch distribution across ALL 80 (5x16) rows ===")
import json

all_mean_eps = []
all_concat_eps = []
for _, row in df_inner.iterrows():
    eps = json.loads(row["inner_best_epochs"])
    if row["aggregation_strategy"] == "mean":
        all_mean_eps.extend(eps)
    else:
        all_concat_eps.extend(eps)

print(
    f"mean inner best epochs (n={len(all_mean_eps)}): median={np.median(all_mean_eps)}, mean={np.mean(all_mean_eps):.2f}, pct_eq_1={np.mean(np.array(all_mean_eps) == 1) * 100:.1f}%, max={np.max(all_mean_eps)}"
)
print(
    f"concat inner best epochs (n={len(all_concat_eps)}): median={np.median(all_concat_eps)}, mean={np.mean(all_concat_eps):.2f}, pct_eq_1={np.mean(np.array(all_concat_eps) == 1) * 100:.1f}%, max={np.max(all_concat_eps)}"
)

print("\n=== Mean-selected outer folds (0,1,3,4) vs Fold 2 (concat, E=1) ===")
df_outer = pd.read_csv("outer_fold_metrics.csv")
for t in ["OS_1y", "PFS_1y"]:
    sub_all = df_outer[df_outer["target"] == t]
    sub_mean = sub_all[sub_all["selected_strategy"] == "mean"]
    print(
        f"{t} all 5 folds mean ROC-AUC: {sub_all['roc_auc'].mean():.4f} (std={sub_all['roc_auc'].std(ddof=1):.4f}), Brier: {sub_all['brier_score'].mean():.4f}"
    )
    print(
        f"{t} 4 mean-folds (0,1,3,4) ROC-AUC: {sub_mean['roc_auc'].mean():.4f} (std={sub_mean['roc_auc'].std(ddof=1):.4f}), Brier: {sub_mean['brier_score'].mean():.4f}"
    )

print("\n=== Single vs Dual timepoint OOF AUC & class breakdown ===")
df_oof = pd.read_csv("oof_predictions.csv")
for cnt, grp in df_oof.groupby("timepoint_count"):
    os_auc = roc_auc_score(grp["y_true_OS_1y"], grp["y_prob_OS_1y"])
    pfs_auc = roc_auc_score(grp["y_true_PFS_1y"], grp["y_prob_PFS_1y"])
    print(
        f"timepoint_count={cnt} (n={len(grp)}): OS pos={grp['y_true_OS_1y'].sum()}, PFS pos={grp['y_true_PFS_1y'].sum()}, OS_AUC={os_auc:.4f}, PFS_AUC={pfs_auc:.4f}"
    )
```

```text
=== Winning candidates per outer fold (from inner_cv_candidates.csv) ===
 outer_fold_idx candidate_id aggregation_strategy override_hidden_units  override_dropout  override_l2  median_best_epoch inner_best_epochs  macro_roc_auc  OS_1y_roc_auc  PFS_1y_roc_auc  macro_brier_score
              0    c007_mean                 mean              [64, 32]               0.5        0.010                 10    [3, 25, 1, 17]       0.576042       0.489583        0.662500           0.253529
              1    c005_mean                 mean                  [32]               0.5        0.010                  8    [4, 11, 17, 3]       0.700625       0.687500        0.713750           0.226197
              2  c009_concat               concat                  [32]               0.3        0.010                  1      [1, 1, 2, 1]       0.676458       0.708333        0.644583           0.253934
              3    c006_mean                 mean              [64, 32]               0.5        0.001                  4     [2, 2, 5, 12]       0.627083       0.645833        0.608333           0.237295
              4    c004_mean                 mean                  [32]               0.5        0.001                  3     [1, 31, 2, 4]       0.726042       0.708333        0.743750           0.213135

=== Top 3 candidates in Outer Fold 2 ===
candidate_id aggregation_strategy override_hidden_units  override_dropout  override_l2  median_best_epoch  macro_roc_auc  OS_1y_roc_auc  PFS_1y_roc_auc  macro_brier_score
 c009_concat               concat                  [32]               0.3        0.010                  1       0.676458       0.708333        0.644583           0.253934
   c004_mean                 mean                  [32]               0.5        0.001                  1       0.671667       0.697917        0.645417           0.236260
 c015_concat               concat              [64, 32]               0.5        0.010                  1       0.629583       0.677083        0.582083           0.266409
   c005_mean                 mean                  [32]               0.5        0.010                  7       0.614375       0.677083        0.551667           0.251715
 c010_concat               concat              [64, 32]               0.3        0.001                  1       0.613125       0.645833        0.580417           0.253241

=== Inner best_epoch distribution across ALL 80 (5x16) rows ===
mean inner best epochs (n=160): median=2.0, mean=6.48, pct_eq_1=39.4%, max=83
concat inner best epochs (n=160): median=1.0, mean=2.15, pct_eq_1=67.5%, max=26

=== Mean-selected outer folds (0,1,3,4) vs Fold 2 (concat, E=1) ===
OS_1y all 5 folds mean ROC-AUC: 0.5000 (std=0.2185), Brier: 0.2935
OS_1y 4 mean-folds (0,1,3,4) ROC-AUC: 0.5729 (std=0.1680), Brier: 0.2474
PFS_1y all 5 folds mean ROC-AUC: 0.4770 (std=0.2230), Brier: 0.3161
PFS_1y 4 mean-folds (0,1,3,4) ROC-AUC: 0.5442 (std=0.1903), Brier: 0.2773

=== Single vs Dual timepoint OOF AUC & class breakdown ===
timepoint_count=1 (n=37): OS pos=21, PFS pos=19, OS_AUC=0.5685, PFS_AUC=0.4708
timepoint_count=2 (n=13): OS pos=9, PFS pos=9, OS_AUC=0.3611, PFS_AUC=0.2500


```

# Real-Only Baseline & Nested Cross-Validation Results Report (Milestones 4 & 5)

## 1. Executive Summary

The real-only baseline experiment completed **5-outer × 4-inner patient-level Nested Cross-Validation** on the **50 unique internal PCNSL patients** (`OS_1y`: 30 positive / 20 negative, prevalence `0.60`; `PFS_1y`: 28 positive / 22 negative, prevalence `0.56`), evaluating **16 candidate configurations** (`2 aggregation strategies × 2 hidden architectures × 2 dropout rates × 2 L2 penalties`).

* **Unbiased Generalization Performance:** Under strict leak-free Nested CV, the real-only MLP performs near chance level on both targets. Pooled OOF ROC-AUC is **0.492** (95% bootstrap CI: `[0.328, 0.665]`) for `OS_1y` and **0.437** (95% bootstrap CI: `[0.274, 0.597]`) for `PFS_1y`, with fold-mean ROC-AUC of **0.500** and **0.477**, respectively.


* **Representation Comparison (`mean` vs. `concat`):** Across all 20 inner folds (`canonical_m6_selection.csv`), **`mean` aggregation (768-D)** consistently outperformed **`concat` (3,072-D)** in discrimination (mean macro ROC-AUC `0.577` vs. `0.540`), precision-recall (`0.710` vs. `0.688`), and calibration (mean Brier score `0.248` vs. `0.307`). Every `concat` candidate had a median best epoch of **1** across inner folds, confirming immediate overfitting in 3,072 dimensions on 30-patient inner training sets.


* **Nested CV Value Demonstrated:** Inner-CV winning scores ranged from `0.576` to `0.726` macro ROC-AUC (`inner_cv_candidates.csv`), whereas outer holdout performance dropped to `0.477–0.500`. This ~`0.12–0.18` gap confirms that hyperparameter tuning on $N=50$ incurs substantial selection optimism and validates the decision to use Nested CV.


* **Frozen Milestone 6 Configuration:** Selected strictly from the 20 inner-CV evaluations (zero outer-fold access), the canonical configuration is **`c005_mean`**: `mean` aggregation, `hidden_units: [32]`, `dropout: 0.5`, `l2: 0.01`, with a reference real-only median epoch of **3**.



---

## 2. Overall Real-Only Baseline Performance (Unique-Patient Evaluation)

All metrics are computed strictly at the **unique-patient level** ($N = 50$ pooled OOF; $N = 10$ per outer fold), with **0 invalid folds** and **0 invalid bootstrap resamples** (`B = 2,000` stratified patient bootstrap).

### Table 1: Fold-Level (Descriptive Student-t 95% CI) vs. Pooled OOF (Stratified Bootstrap 95% CI)

| Target | Metric | Fold Mean [95% Student-t CI] | Pooled OOF [95% Bootstrap CI] | Naive Reference Baseline |
| --- | --- | --- | --- | --- |
| **`OS_1y`** | **ROC-AUC** | 0.500 `[0.229, 0.771]`

 | 0.492 `[0.328, 0.665]`

 | 0.500 (random ranking) |
| **`OS_1y`** | **PR-AUC (AP)** | 0.665 `[0.480, 0.851]`

 | 0.592 `[0.515, 0.756]`

 | 0.600 (class prevalence)

 |
| **`OS_1y`** | **F1** | 0.608 `[0.392, 0.823]`

 | 0.623 `[0.484, 0.738]`

 | 0.750 (all-positive) |
| **`OS_1y`** | **Accuracy** | 0.540 `[0.332, 0.748]`

 | 0.540 `[0.400, 0.680]`

 | 0.600 (majority class) |
| **`OS_1y`** | **Sensitivity** | 0.633 `[0.326, 0.940]`

 | 0.633 `[0.467, 0.800]`

 | — |
| **`OS_1y`** | **Specificity** | 0.400 `[0.230, 0.570]`

 | 0.400 `[0.200, 0.650]`

 | — |
| **`OS_1y`** | **Brier Score** ↓ | 0.293 `[0.157, 0.430]`

 | 0.293 `[0.234, 0.363]`

 | 0.240 ($p(1-p)$ constant) |
| **`PFS_1y`** | **ROC-AUC** | 0.477 `[0.200, 0.754]`

 | 0.437 `[0.274, 0.597]`

 | 0.500 (random ranking) |
| **`PFS_1y`** | **PR-AUC (AP)** | 0.662 `[0.465, 0.860]`

 | 0.573 `[0.476, 0.735]`

 | 0.560 (class prevalence)

 |
| **`PFS_1y`** | **F1** | 0.478 `[0.129, 0.826]`

 | 0.509 `[0.353, 0.643]`

 | 0.718 (all-positive) |
| **`PFS_1y`** | **Accuracy** | 0.460 `[0.234, 0.686]`

 | 0.460 `[0.320, 0.600]`

 | 0.560 (majority class) |
| **`PFS_1y`** | **Sensitivity** | 0.507 `[0.153, 0.861]`

 | 0.500 `[0.321, 0.714]`

 | — |
| **`PFS_1y`** | **Specificity** | 0.420 `[0.147, 0.693]`

 | 0.409 `[0.226, 0.591]`

 | — |
| **`PFS_1y`** | **Brier Score** ↓ | 0.316 `[0.194, 0.438]`

 | 0.316 `[0.256, 0.378]`

 | 0.246 ($p(1-p)$ constant) |

### Pooled OOF Confusion Matrices ($N = 50$ Unique Patients)

* **`OS_1y`** (`30` positive, `20` negative): `TP = 19`, `TN = 8`, `FP = 12`, `FN = 11`.


* **`PFS_1y`** (`28` positive, `22` negative): `TP = 14`, `TN = 9`, `FP = 13`, `FN = 14`.



### Key Interpretation

* **No majority-class collapse, but weak discrimination:** Predictions are spread across `[0.039, 0.997]` for `OS_1y` and `[0.007, 0.885]` for `PFS_1y` (`oof_predictions.csv`), with moderate sensitivity (`0.633` / `0.500`) and specificity (`0.400` / `0.409`). However, ROC curves track the diagonal (`0.492` OS, `0.437` PFS) and PR curves hover around class prevalence (`0.592` vs. `0.600` OS; `0.573` vs. `0.560` PFS).


* **Poor probabilistic calibration:** OOF Brier scores (`0.293` OS, `0.316` PFS) are worse than a constant-prevalence predictor (`0.240` and `0.246`), primarily driven by overconfident mispredictions in Fold 2.


* **Inter-fold calibration shift confirmed:** For `PFS_1y`, pooled OOF ROC-AUC (`0.437`) is **`0.040` lower** than the fold mean (`0.477`), and pooled AP drops by **`0.089`** (`0.573` vs. `0.662`). This reflects shifting probability scales across the 5 independently trained outer-fold models (notably Fold 2's mean `PFS_1y` probability of `0.335` vs. `0.538–0.606` in Folds 0, 1, 3, and 4 in `oof_predictions.csv`), matching the calibration caveat documented in `summary_report.json`.



---

## 3. Outer-Fold Breakdown & Training Dynamics

### Table 2: Per-Outer-Fold Selection, Epochs, and Holdout Metrics (`outer_fold_metrics.csv`, `training_histories.json`)

| Outer Fold | Selected Candidate | Strategy | Inner Best Epochs | Refit Epochs ($E^*$) | `OS_1y` AUC | `OS_1y` Brier | `PFS_1y` AUC | `PFS_1y` Brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **0** | `c007_mean` (`[64, 32]`, do=0.5, l2=0.01)

 | `mean`

 | `[3, 25, 1, 17]`

 | **10**

 | 0.750 | 0.208 | 0.708 | 0.230 |
| **1** | `c005_mean` (`[32]`, do=0.5, l2=0.01)

 | `mean`

 | `[4, 11, 17, 3]`

 | **8**

 | 0.500 | 0.272 | 0.708 | 0.243 |
| **2** | `c009_concat` (`[32]`, do=0.3, l2=0.01)

 | `concat`

 | `[1, 1, 2, 1]`

 | **1**

 | 0.208 | 0.478 | 0.208 | 0.471 |
| **3** | `c006_mean` (`[64, 32]`, do=0.5, l2=0.001)

 | `mean`

 | `[2, 2, 5, 12]`

 | **4**

 | 0.667 | 0.212 | 0.360 | 0.349 |
| **4** | `c004_mean` (`[32]`, do=0.5, l2=0.001)

 | `mean`

 | `[1, 31, 2, 4]`

 | **3**

 | 0.375 | 0.299 | 0.400 | 0.288 |

### Diagnostic Observations

1. **High Hyperparameter Selection Instability:** Each of the 5 outer folds picked a **different** candidate (`c007_mean`, `c005_mean`, `c009_concat`, `c006_mean`, `c004_mean`), although 4 of 5 folds selected `mean` with strong dropout (`0.5`).


2. **Fold 2 Breakdown (`concat`, $E^* = 1$):** In Outer Fold 2, `c009_concat` edged out `c004_mean` by only `0.0048` inner macro ROC-AUC (`0.6765` vs. `0.6717` in `inner_cv_candidates.csv`), despite having worse inner Brier score (`0.254` vs. `0.236`). Because its inner best epochs were `[1, 1, 2, 1]`, the outer refit trained for **1 single epoch** (3–4 mini-batch updates at `batch_size = 16`), resulting in severe holdout failure (`0.208` AUC on both targets, `0.000` PFS sensitivity, `0.478`/`0.471` Brier, and extreme probability spread `[0.039, 0.997]` for OS and `[0.007, 0.822]` for PFS).


* *Sensitivity check (descriptive only):* Across the 4 folds selecting `mean` (Folds 0, 1, 3, 4), mean holdout ROC-AUC was **`0.573`** for `OS_1y` (Brier `0.247`) and **`0.544`** for `PFS_1y` (Brier `0.277`), showing both that Fold 2 heavily dragged down the 5-fold averages and that variance across 10-patient test folds remains very large (`std ≈ 0.17–0.19`).


3. **Training Loss & Early-Stopping Behavior (`outer_refit_histories.png`, `training_histories.json`):**
* Refit epochs are very short (`1` to `10`, median `4`), with wide inner-fold spread (e.g., `[1, 31, 2, 4]` in Fold 4 and `[3, 25, 1, 17]` in Fold 0).


* Higher starting total loss in Folds 0 (`3.30`) and 1 (`2.37`) compared to Folds 3 (`1.84`) and 4 (`1.70`) comes directly from the larger L2 regularization penalty (`l2 = 0.01` contributes `~1.44` to initial total loss in Fold 0's `[64, 32]` model vs. `~0.065` in Fold 4's `[32]`, `l2 = 0.001` model).


* Fold 3's `OS_1y` training loss actually rose from `0.690` (epoch 2) to `0.930` (epoch 4), reflecting mini-batch gradient noise on only ~50 training timepoints with `dropout = 0.5` and `lr = 1e-3`.





---

## 4. Inner-CV Hyperparameter Tuning & Representation Analysis (`mean` vs. `concat`)

Aggregating across all **$5 \times 4 = 20$ inner folds** (`canonical_m6_selection.csv`, `inner_cv_candidates.png`):

### Table 3: Representation Summary Across All 16 Candidates (20 Inner Folds Each)

| Strategy | Dim | Candidates | Macro ROC-AUC (Mean ± SD) | Best Candidate Macro AUC | Macro AP (Mean) | Macro Brier (Mean) | Inner `best_epoch == 1` Rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`mean`** | 768 | 8 (`c000`–`c007`)

 | **0.577 ± 0.030** | **0.617** (`c005_mean`)

 | **0.710** | **0.248** | 39.4% (median = 2) |
| **`concat`** | 3,072 | 8 (`c008`–`c015`)

 | 0.540 ± 0.021 | 0.577 (`c015_concat`)

 | 0.688 | 0.307 | **67.5%** (median = 1) |

### Table 4: Top 5 Candidates Across All 20 Inner Folds (`canonical_m6_selection.csv`)

| Rank | Candidate | Strategy | Hidden Units | Dropout | L2 | Outer Wins | Median Epoch (20 Folds) | Macro ROC-AUC | `OS_1y` AUC | `PFS_1y` AUC | Macro AP | Macro Brier ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **1** | **`c005_mean`**

 | `mean`

 | `[32]`

 | 0.5

 | 0.01

 | 1 | **3**

 | **0.617** | 0.602 | 0.633 | 0.730 | 0.246 |
| **2** | `c004_mean` | `mean` | `[32]` | 0.5 | 0.001 | 1 | 1 | 0.615 | 0.583 | 0.646 | 0.750 | 0.241 |
| **3** | `c006_mean` | `mean` | `[64, 32]` | 0.5 | 0.001 | 1 | 5 | 0.577 | 0.600 | 0.554 | 0.706 | 0.244 |
| **4** | `c015_concat` | `concat` | `[64, 32]` | 0.5 | 0.01 | 0 | 1 | 0.577 | 0.583 | 0.570 | 0.723 | 0.284 |
| **5** | `c007_mean` | `mean` | `[64, 32]` | 0.5 | 0.01 | 1 | 9 | 0.574 | 0.579 | 0.570 | 0.708 | 0.249 |

### Key Patterns From Tuning

* **Strong regularization and lower capacity consistently win:** All top 5 candidates use `dropout = 0.5`, and the top 2 candidates (`c005_mean` and `c004_mean`, nearly tied at `0.617` vs. `0.615` macro ROC-AUC) both use the smallest architecture (`mean` 768-D + single hidden layer `[32]`).


* **`concat` suffers severely from the curse of dimensionality ($D = 3,072 \gg N_{\text{inner-train}} = 30$):** In over two-thirds of inner folds (`67.5%`), `concat` validation loss began worsening immediately after Epoch 1, yielding systematically higher Brier scores (`0.284–0.328`) than every `mean` candidate (`0.241–0.260`).

---

## 5. Clinical Consistency & Option B Longitudinal Audit

### Clinical Consistency (`PFS_1y = 1 => OS_1y = 1`) — Read-Only Diagnostic

Evaluated on the untouched original OOF predictions ($N = 50$):

* **Probability violations (`p_PFS > p_OS`):** **26 / 50 patients (52.0%)**, with maximum violation margin **`0.201`**.


* **Binary violations (`PFS = 1` and `OS = 0` at threshold `0.5`):** **4 / 50 patients (8.0%)** — `PCNSL50`, `PCNSL60`, `PCNSL62`, `PCNSL63`.


* Even with a shared multi-output trunk, unconstrained independent sigmoid heads violate monotonic survival ordering (`p_PFS > p_OS`) on half the cohort when predictions are noisy near `0.5`.



### Longitudinal Timepoint Subgroup Check (`oof_predictions.csv`, Option B)

* **Single-timepoint patients (`n = 37`; 21 OS+, 19 PFS+):** `OS_1y` accuracy `62.2%` (ROC-AUC `0.569`), `PFS_1y` accuracy `45.9%` (ROC-AUC `0.471`).
* **Dual-timepoint patients (`n = 13`; 9 OS+, 9 PFS+):** `OS_1y` accuracy `30.8%` (ROC-AUC `0.361`), `PFS_1y` accuracy `46.2%` (ROC-AUC `0.250`).
* Although dual-timepoint patients contribute twice as many rows to scaler fitting and training loss under Option B, they do **not** achieve better out-of-fold generalization here—worth investigating further in Milestone 8 error analysis.

---

## 6. Frozen Milestone 6 Configuration & Implications for Next Stage

From `canonical_m6_config.yaml` (selected strictly via inner CV, zero outer validation leakage):

* **Candidate:** `c005_mean`


* **Aggregation Strategy:** `mean` (768 features)


* **Architecture:** `hidden_units: [32]`, `activation: relu`, `dropout: 0.5`, `l2: 0.01`


* **Optimization:** `adam`, `learning_rate: 0.001`, `batch_size: 16`, `loss_weights: {OS_1y: 1.0, PFS_1y: 1.0}`


* **Reference Real-Only Median Epoch:** `3`



### Takeaways Going Into Milestone 6 (Synthetic Data Augmentation)

1. **Scientifically Sound, Data-Starved Baseline:** Real-only training on 40 internal patients in 768–3,072 dimensions clearly under-generalizes (`~0.49` OS / `~0.44` PFS OOF ROC-AUC) and stops after only `1–10` epochs. This gives Milestone 6 a rigorous, uninflated baseline to test whether adding leakage-free synthetic patients (`+25%` to `+200%`) improves generalization and stabilizes training.


2. **Watch Epoch Budget & Learning Rate in Milestone 6:** Because `reference_real_only_median_epoch` is only `3` at `lr = 1e-3`, Milestone 6 should **not** hard-fix `3` epochs across `+25%` to `+200%` synthetic ratios (which multiply gradient updates per epoch by up to 3×). Instead, keep `c005_mean`'s architecture/regularization frozen and determine the epoch budget per augmentation ratio strictly via inner CV (never outer validation). If you run any further baseline refinement before Milestone 6, testing a lower learning rate (`1e-4`) and including `hidden_units: []` (linear baseline) in the grid are the two highest-leverage diagnostics to check whether `lr = 1e-3` is overshooting in epochs 1–3.