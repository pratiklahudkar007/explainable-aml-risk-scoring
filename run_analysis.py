"""Reproducible entry point: python run_analysis.py --out results"""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import GroupKFold
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from aml_core import *

def pycaret_selection(train, val, holdout, out):
    from pycaret.classification import ClassificationExperiment
    exp = ClassificationExperiment()
    cols = FEATURES+[TARGET]
    exp.setup(data=train[cols], target=TARGET, test_data=val[cols],
              fold_strategy=GroupKFold(n_splits=4), fold_groups=train[GROUP],
              session_id=SEED, n_jobs=1, verbose=False, html=False, index=False,
              normalize=True, normalize_method="zscore")
    exp.add_metric("ap", "Average Precision", average_precision_score, target="pred_proba")
    best = exp.compare_models(include=["lr","dt","rf","gbc"], sort="Average Precision",
                              errors="raise", verbose=False)
    leaderboard = exp.pull()
    leaderboard.to_csv(out/"pycaret_leaderboard.csv")
    tuned = exp.tune_model(best, optimize="Average Precision", n_iter=6,
                           choose_better=True, verbose=False)
    tuning = exp.pull()
    tuning.to_csv(out/"pycaret_tuning.csv")
    # Make model-selection decisions on development data only.
    validation = exp.predict_model(tuned, data=val[cols], raw_score=True,
                                   round=10, verbose=False)
    pv = validation["prediction_score_1"].to_numpy()
    val_ap = average_precision_score(val[TARGET],pv)
    final = exp.finalize_model(tuned, groups=pd.concat([train[GROUP],val[GROUP]],ignore_index=True))
    def score(x):
        return exp.predict_model(final,data=x[FEATURES],raw_score=True,
                                 round=10,verbose=False)["prediction_score_1"].to_numpy()
    return score, {"method":"PyCaret compare_models + tune_model",
                   "selected_estimator":type(tuned).__name__,
                   "validation_AP_before_refit":float(val_ap)}

def sklearn_selection(train,val,holdout,out):
    models = {
      "LogisticRegression":make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000,random_state=SEED)),
      "RandomForest":RandomForestClassifier(n_estimators=100,min_samples_leaf=12,random_state=SEED,n_jobs=1),
      "GradientBoosting":GradientBoostingClassifier(n_estimators=100,max_depth=2,random_state=SEED)
    }
    rows=[]
    for name,model in models.items():
        aps=[]
        for tr,te in GroupKFold(n_splits=4).split(train,groups=train[GROUP]):
            model.fit(train.iloc[tr][FEATURES],train.iloc[tr][TARGET])
            aps.append(average_precision_score(train.iloc[te][TARGET],model.predict_proba(train.iloc[te][FEATURES])[:,1]))
        rows.append({"model":name,"mean_cv_AP":np.mean(aps),"std_cv_AP":np.std(aps)})
    leader = pd.DataFrame(rows).sort_values("mean_cv_AP",ascending=False)
    leader.to_csv(out/"sklearn_leaderboard.csv",index=False)
    winner = leader.iloc[0].model
    model=models[winner]
    model.fit(train[FEATURES],train[TARGET])
    val_ap=average_precision_score(val[TARGET],model.predict_proba(val[FEATURES])[:,1])
    dev = pd.concat([train,val],ignore_index=True)
    model.fit(dev[FEATURES],dev[TARGET])
    return lambda x:model.predict_proba(x[FEATURES])[:,1], {
      "method":"scikit-learn grouped CV (optional fallback; not PyCaret)",
      "selected_estimator":winner,"validation_AP_before_refit":float(val_ap)}

def run(out, engine="pycaret", accounts=1500, transactions_per_account=8):
    out.mkdir(parents=True,exist_ok=True)
    df=generate(accounts,transactions_per_account)
    train,val,test=grouped_split(df)
    dev=pd.concat([train,val],ignore_index=True)
    df.to_csv(out/"synthetic_transactions.csv",index=False,float_format="%.7g")
    robust_outlier_summary(train).to_csv(out/"statistics.csv",index=False)
    train[FEATURES].corr(method="spearman").to_csv(out/"spearman_correlation.csv")
    score,selection=(pycaret_selection if engine=="pycaret" else sklearn_selection)(train,val,test,out)
    scores=score(test)
    capacity=max(1,int(.05*len(test)))
    y=test[TARGET].to_numpy()
    baseline=np.full(len(test),dev[TARGET].mean())
    rule=rule_score(test,dev[FEATURES])
    isolation=isolation_scores(dev,test)
    report={"engine":engine,"selection":selection,
            "sample_size":len(df),"development_rows":len(dev),"training_rows":len(train),
            "validation_rows":len(val),"holdout_rows":len(test),
            "train_accounts":train[GROUP].nunique(),"validation_accounts":val[GROUP].nunique(),
            "holdout_accounts":test[GROUP].nunique(),"positive_count":int(y.sum()),
            "review_fraction":.05,"holdout":{}}
    for name,s,p in [("base_rate",baseline,True),("rule_based",rule,False),
                     ("isolation_forest",isolation,False),("selected_classifier",scores,True)]:
        report["holdout"][name]=metrics(y,s,capacity,probability=p)
    (out/"evaluation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    queue_with_reasons(test,scores,score,dev[FEATURES],capacity).to_csv(out/"investigation_queue.csv",index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,5))
    for name,s in [("Rule baseline",rule),("Isolation Forest",isolation),("Selected classifier",scores)]:
        p,r,_=precision_recall_curve(y,s)
        ax.plot(r,p,label=f"{name} (AP {average_precision_score(y,s):.3f})")
    ax.axhline(y.mean(),ls="--",color="#777",label="Holdout prevalence")
    ax.set(xlabel="Recall",ylabel="Precision",title="Synthetic holdout precision–recall")
    ax.legend();fig.tight_layout();fig.savefig(out/"precision_recall.png",dpi=150);plt.close(fig)
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("results"))
    p.add_argument("--engine",choices=["pycaret","sklearn"],default="pycaret")
    p.add_argument("--accounts",type=int,default=1500)
    p.add_argument("--transactions-per-account",type=int,default=8)
    a=p.parse_args();run(a.out,a.engine,a.accounts,a.transactions_per_account)
