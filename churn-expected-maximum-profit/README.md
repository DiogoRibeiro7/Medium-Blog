# Expected maximum profit (EMPC) for churn models: seven classifiers and five campaign rules on the IBM Telco sample

Companion code for a Medium article on judging churn models by the profit of the retention campaign they drive. A churn model is used to choose whom to contact with a retention offer, so this study scores seven classifiers on the IBM Telco Customer Churn sample both by AUC and by the expected maximum profit measure for customer churn (EMPC) of Verbraken, Verbeke and Baesens (2013), and then measures the profit of five rules a team could actually run with each model. It also varies the campaign economics, gives customers a value proportional to their monthly bill, and tunes hyperparameters on each measure. The finding: **on this sample AUC and EMPC pick the same model, and the choice of how many customers to contact moves the profit about twelve times more than the choice of model.**

## What it finds

All numbers below are from `output.txt`. Profit is per customer in the base, in the units of the customer lifetime value (CLV 200).

- **Economics.** With the original paper's parameters (CLV 200, incentive 10, contact cost 1, acceptance rate Beta(6, 14) with mean 0.3), contacting a would-be churner is worth 56 and contacting a customer who would stay costs 11, so contacting pays above a churn probability of 0.164. Contacting everybody earns 6.78 per customer and perfect targeting 14.86.
- **Same ranking.** Logistic regression has the highest AUC (0.845) and the highest EMPC (10.29) in all 10 repetitions, and the two measures order the seven models identically (Kendall tau 1.000). The EMPC spread from best to worst model is 0.48.
- **Campaign rules.** With logistic regression, contacting the top 10% earns 3.98, less than contacting everybody, and contacting probabilities above 0.5 (22% of customers) earns 7.32. Contacting probabilities above the break-even earns 10.18 (54% contacted), within 0.04 of the best share chosen with the labels (MPC 10.21). The spread between rules is about 6 for every model.
- **A bad rule rewards a bad model.** Naive Bayes, last by AUC and EMPC and the worst calibrated (Brier 0.290, mean predicted probability 0.486), wins under the 0.5 threshold (9.64), because it pushes half the customers over 0.5.
- **Economics grid.** Over 25 combinations of incentive (2 to 40) and mean acceptance (0.1 to 0.5), logistic regression is best by EMPC in 23, and the other two are lost by 0.006 and 0.016. The best share contacted runs from 6% to 81%, and the top-10% rule loses from 0.1 to 16.7 per customer.
- **Acceptance rate.** Planning with an acceptance of 0.1 when the truth is 0.3 loses 1.91 per customer, and planning with 0.3 when the truth is 0.1 loses 0.82.
- **Value per customer.** With CLV proportional to the monthly bill (same mean), contacting by each customer's own expected profit instead of by probability raises the profit from 12.48 to 12.78.
- **Tuning.** Choosing hyperparameters by inner-cross-validation EMPC instead of AUC changes the logistic regression's EMPC from 10.281 to 10.284 and the boosting model's from 10.282 to 10.270.

## Data

IBM's Telco Customer Churn sample: 7,043 customers of a fictional telecommunications company, with 19 attributes and whether the customer left in the last month (1,869, 26.5%). It is read from commit `d5371f5` of [IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d) (`data/Telco-Customer-Churn.csv`). No dataset-specific licence was found, so the file is not redistributed here. It is recorded in the data registry [DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data) as the external reference `ibm-telco-customer-churn` and pinned, with size and SHA-256, in [`data_sources/ibm-telco-customer-churn.json`](../data_sources/ibm-telco-customer-churn.json). `analysis.py` downloads it once into `.cache/` (not committed) and stops if a byte differs.

`TotalCharges` is blank for 11 customers, all with tenure 0, and is set to 0. The 15 categorical columns are one-hot encoded and the 4 numeric columns standardised inside each training fold. `customerID` is not used.

## Reproduce

```
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v   # profit measures against brute force and closed forms, data handling
python analysis.py > output.txt           # everything, 10 to 15 minutes on 2 cores
python figures.py                         # figures/fig1 to fig4, from results/
python analysis.py --quick                # 2 repetitions and 1 tuning repetition, in results/quick/
python analysis.py --from-results         # reprint the report from results/ without recomputing
```

`analysis.py --workers N` sets the number of processes, and results do not depend on it. The workflow `.github/workflows/churn-expected-maximum-profit.yml` runs the tests, reruns the study, compares the new report with `output.txt` number by number (`check_output.py`: decimals within 0.02 or 2%, counts within 2 or 2%) and draws every figure.

## Design

- **Models.** Logistic regression (C = 1), gradient boosting with learning rate 0.05, 300 trees and 15 leaves, gradient boosting with scikit-learn's defaults, a random forest of 300 trees, a decision tree of depth 6 with at least 20 customers per leaf, k nearest neighbours with k = 50, and Gaussian naive Bayes, all behind the same preprocessing.
- **Validation.** 10 repetitions of stratified 5-fold cross-validation, seeds 20261208 + repetition. Every measure is computed on the out-of-fold scores of one repetition and then averaged over repetitions. Inside every outer training fold, 5-fold inner cross-validation gives the scores for isotonic calibration and for the best share to contact.
- **Profit.** For a campaign that contacts a share of customers from the highest score down, profit per customer is π TPR (γ(CLV − d) − f) − (1 − π) FPR (d + f), with π the churn rate, d the incentive, f the contact cost and γ the share of contacted churners who accept and stay. MPC is its maximum over thresholds at γ = 0.3. EMPC is the expectation over γ ~ Beta(6, 14) of the maximum over thresholds, integrated exactly over the upper envelope of the profit lines (one per ROC point) with the incomplete beta function, as in the R package EMP.
- **Campaign rules.** Probability above 0.5. Top 10% of each test fold. Probability above the break-even (d + f)/(γ(CLV − d) − f + d + f) = 0.164, raw or after isotonic calibration on inner cross-validation. The share that maximised profit on inner cross-validation, applied to the test fold. All are scored at the mean acceptance rate, which gives the expected profit because profit is linear in γ for a fixed contact list.
- **Uncertainty.** Paired bootstrap of customers, 200 resamples within each of the 10 repetitions (2,000 in all), for the difference of each model from logistic regression in AUC, EMPC and the profit of the calibrated break-even rule.
- **Economics grid.** Incentive 2, 5, 10, 20 or 40 and acceptance Beta(20g, 20(1 − g)) with g from 0.1 to 0.5, CLV 200 and contact cost 1.
- **Value per customer.** CLV_i = 200 × bill_i / mean bill, incentive and contact cost unchanged. Uniform rule: calibrated probability above 0.164. Own-value rule: positive expected profit p_i(γ(CLV_i − d) − f) − (1 − p_i)(d + f).
- **Tuning.** Nested cross-validation, 3 repetitions of 5 outer folds: logistic regression over 11 values of C from 0.001 to 100, and gradient boosting (200 trees) over learning rates 0.03, 0.1 and 0.3 and 4, 8, 16 or 31 leaves. The configuration with the best inner AUC and the one with the best inner EMPC are each refitted and scored on the outer fold.

## Files

- **`analysis.py`**: download and digest check, parsing, the models, the profit measures, the cross-validation, the bootstrap, the grids, the tuning and the report.
- **`figures.py`**: the four figures.
- **`check_output.py`**: compares a rerun with `output.txt` within the tolerances above.
- **`tests/test_analysis.py`**: ROC points against scikit-learn, exact EMPC against brute-force quadrature over many acceptance rates, EMPC of perfect scores against its closed form, MPC against a search over thresholds, the break-even threshold, campaign profit and shares, lift and Brier, parsing of blank `TotalCharges`, model fitting, the digest check and the comparison tolerances.
- **`output.txt`**: the printed report.

## References

- Neslin, S. A., Gupta, S., Kamakura, W., Lu, J. and Mason, C. H. (2006). Defection detection: measuring and understanding the predictive accuracy of customer churn models. *Journal of Marketing Research* 43(2), 204–211.
- Verbeke, W., Dejaeger, K., Martens, D., Hur, J. and Baesens, B. (2012). New insights into churn prediction in the telecommunication sector: a profit driven data mining approach. *European Journal of Operational Research* 218(1), 211–229.
- Verbraken, T., Verbeke, W. and Baesens, B. (2013). A novel profit maximizing metric for measuring classification performance of customer churn prediction models. *IEEE Transactions on Knowledge and Data Engineering* 25(5), 961–973.
