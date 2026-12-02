# Final holdout results

*Run (UTC): 2026-12-02T22:21:11+00:00  |  freeze_id: `d420fbb170130e513dc6c55d97fc2ff1a882de6d6c3bbb2080e487c3f64d5faa`  |  freeze commit: `6c88fbe8e6599ed75befa3ea5e8180000a4e619a`*
*Holdout: 2024-01-02 to 2026-11-23; evaluated exactly once.*

Every table below was specified before the holdout was evaluated. Nothing was tuned, selected, or changed after seeing these numbers. See the freeze manifest for the exact code, configuration, and model definitions.

## Pre-declared hypotheses

- **H1** Best ML models beat the HAR-logit benchmark on fold-averaged PR-AUC (Holm-adjusted, 95% block bootstrap).
- **H2** Best ML models beat the VIX-only benchmark on fold-averaged PR-AUC.
- **H3** A model-driven exposure overlay (random forest primary) improves net Sharpe versus the trailing-volatility (EWMA) overlay, 5 bps costs, 2-day execution lag.
- **H4** ML models beat the GJR-GARCH benchmark (added after the walk-forward results were seen; reported as its own family).

## Power: elevated-volatility days per holdout fold

```
         elevated_days  days
fold                        
ho_2024             54   252
ho_2025             54   239
ho_2026             58   220
```

Few elevated days per fold means wide intervals; read the tests with that in mind.

## Fold-averaged classification metrics (primary)

```
                   pr_auc  roc_auc   brier  log_loss     ece  folds_beat_har
model                                                                       
random_forest      0.6147   0.7982  0.1405    0.4444  0.1042               3
hist_gb            0.6062   0.7887  0.1404    0.4467  0.1049               3
garch_logit        0.5968   0.7660  0.1509    0.4709  0.1385               3
vix_logit          0.5632   0.7681  0.1599    0.4921  0.1241               2
logit_tuned        0.5592   0.7698  0.1435    0.4527  0.0752               2
logit_full         0.5487   0.7810  0.1455    0.4566  0.0866               2
har_logit          0.5161   0.7095  0.1551    0.4906  0.0794               0
persistence_logit  0.5065   0.7138  0.1599    0.4982  0.1059               1
prevalence         0.2346   0.5000  0.1798    0.5455  0.0189               0
```

## Pre-declared comparisons: ML vs HAR / VIX (Holm-adjusted)

```
           model         vs  pr_auc_diff  ci_low  ci_high  p_boot  logloss_diff    p_dm  p_boot_holm  p_dm_holm
0    logit_tuned  har_logit       0.0431 -0.0159   0.1457   0.160       -0.0367  0.0925        0.640     0.1851
1    logit_tuned  vix_logit      -0.0040 -0.0677   0.0574   0.752       -0.0387  0.1161        0.752     0.1851
2        hist_gb  har_logit       0.0901  0.0212   0.1808   0.014       -0.0424  0.0448        0.070     0.1343
3        hist_gb  vix_logit       0.0429 -0.0264   0.0950   0.226       -0.0445  0.0136        0.640     0.0544
4  random_forest  har_logit       0.0987  0.0426   0.1769   0.001       -0.0449  0.0033        0.006     0.0167
5  random_forest  vix_logit       0.0515 -0.0216   0.1021   0.212       -0.0470  0.0006        0.640     0.0037
```

## ML vs GARCH (own family)

```
           model           vs  pr_auc_diff  ci_low  ci_high  p_boot  logloss_diff    p_dm  p_boot_holm  p_dm_holm
0    logit_tuned  garch_logit      -0.0376 -0.1113   0.0384   0.358       -0.0180  0.4108          1.0     0.4108
1        hist_gb  garch_logit       0.0093 -0.0653   0.0676   0.742       -0.0237  0.1612          1.0     0.3224
2  random_forest  garch_logit       0.0179 -0.0380   0.0567   0.526       -0.0262  0.0078          1.0     0.0233
```

## Decision-level overlay (net of costs)

```
                     ann_return  ann_vol  sharpe  max_drawdown  calmar  cvar95_daily  avg_exposure  turnover_per_year
buy_hold                 0.1636   0.1625  0.7432       -0.1876  0.8722       -0.0234        1.0000             0.3554
static_matched           0.1422   0.1314  0.7432       -0.1529  0.9296       -0.0189        0.8087             0.2874
ewma_vol_target          0.0901   0.1096  0.4419       -0.1184  0.7611       -0.0171        0.7737             5.9091
vix_target               0.0912   0.0803  0.5803       -0.0915  0.9965       -0.0121        0.5926             8.2381
model_random_forest      0.1098   0.1071  0.6169       -0.1108  0.9915       -0.0163        0.8087            10.3749
model_logit_tuned        0.1094   0.0974  0.6645       -0.0992  1.1032       -0.0150        0.7535            12.1376
```

### Sharpe differences vs baselines

```
                                     sharpe_diff  ci_low  ci_high  p_boot  p_holm
model_rule          vs                                                           
model_random_forest buy_hold             -0.1263 -0.4324   0.1342   0.246   0.492
                    ewma_vol_target       0.1749 -0.0430   0.4145   0.150   0.450
                    vix_target            0.0366 -0.1019   0.1812   0.648   0.648
model_logit_tuned   buy_hold             -0.0788 -0.5441   0.2714   0.538   1.000
                    ewma_vol_target       0.2225 -0.1190   0.5573   0.230   0.690
                    vix_target            0.0841 -0.1914   0.3036   0.568   1.000
```

### Net Sharpe across lag / cost / target-volatility settings

```
    lag  cost_bps  target_vol  buy_hold  static_matched  ewma_vol_target  vix_target  model_random_forest  model_logit_tuned
0     1         0        0.08     0.753           0.753            0.462       0.611                0.642              0.746
1     1         0        0.10     0.753           0.753            0.499       0.611                0.642              0.746
2     1         0        0.12     0.753           0.753            0.588       0.611                0.642              0.746
3     1         2        0.08     0.753           0.753            0.450       0.590                0.622              0.721
4     1         2        0.10     0.753           0.753            0.488       0.590                0.622              0.721
5     1         2        0.12     0.753           0.753            0.581       0.590                0.622              0.721
6     1         5        0.08     0.752           0.752            0.431       0.558                0.593              0.683
7     1         5        0.10     0.752           0.752            0.471       0.558                0.593              0.683
8     1         5        0.12     0.752           0.752            0.570       0.559                0.593              0.683
9     1        10        0.08     0.751           0.751            0.400       0.506                0.544              0.619
10    1        10        0.10     0.751           0.751            0.444       0.506                0.544              0.619
11    1        10        0.12     0.751           0.751            0.553       0.506                0.544              0.619
12    2         0        0.08     0.744           0.744            0.462       0.632                0.665              0.727
13    2         0        0.10     0.744           0.744            0.469       0.632                0.665              0.727
14    2         0        0.12     0.744           0.744            0.524       0.632                0.665              0.727
15    2         2        0.08     0.744           0.744            0.449       0.611                0.646              0.702
16    2         2        0.10     0.744           0.744            0.458       0.611                0.646              0.702
17    2         2        0.12     0.744           0.744            0.517       0.612                0.646              0.702
18    2         5        0.08     0.743           0.743            0.431       0.580                0.617              0.664
19    2         5        0.10     0.743           0.743            0.442       0.580                0.617              0.664
20    2         5        0.12     0.743           0.743            0.507       0.581                0.617              0.664
21    2        10        0.08     0.742           0.742            0.401       0.529                0.568              0.602
22    2        10        0.10     0.742           0.742            0.415       0.529                0.568              0.602
23    2        10        0.12     0.742           0.742            0.490       0.530                0.568              0.602
```

## VaR / ES backtest on the holdout

```
           method  conf    n  expected  exceptions    rate  kupiec_p  indep_p    cc_p  es_ratio  es_mean_dev  es_test_p  avg_var  es_test_p_holm
0      historical  0.95  727      36.4          38  0.0523    0.7804   0.1794  0.3906    1.0301       0.0511     0.5316   0.0096          1.0000
1     normal_ewma  0.95  727      36.4          33  0.0454    0.5628   0.6505  0.7633    1.2886       0.3035     0.0052   0.0094          0.0420
2  student_t_ewma  0.95  727      36.4          40  0.0550    0.5408   0.3413  0.5274    1.1024       0.1171     0.1197   0.0089          0.7183
3      historical  0.99  727       7.3          10  0.0138    0.3357   0.1216  0.1898    1.0352       0.0907     0.5199   0.0164          1.0000
4     normal_ewma  0.99  727       7.3          16  0.0220    0.0050   0.3580  0.0127    1.2681       0.2919     0.0122   0.0133          0.0857
5  student_t_ewma  0.99  727       7.3          12  0.0165    0.1069   0.1866  0.1140    1.0913       0.0995     0.2137   0.0149          1.0000
6   fhs_gjr_garch  0.95  727      36.4          35  0.0481    0.8172   0.5500  0.8144    1.0509       0.0965     0.2052   0.0094          1.0000
7   fhs_gjr_garch  0.99  727       7.3          13  0.0179    0.0545   0.2244  0.0753    1.0375       0.0832     0.3247   0.0152          1.0000
```

Low power: at 99% only about 7.3 exceptions are expected, so these tests can reject only gross miscalibration.
