"""Independent Iris holdout + Wine development-fold ensemble comparison."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from common import SEED, DATA, OUTPUT, PLOTS, REPORTS, write_csv, write_json, write_text


def main():
    iris = load_iris()
    X, y = iris.data, iris.target
    write_csv(DATA/'iris.csv', ['sample_id', *iris.feature_names, 'target'],
              [[i+1, *features, int(label)] for i,(features,label) in enumerate(zip(X,y))])
    tr, te = train_test_split(np.arange(len(y)), test_size=0.25, random_state=SEED, stratify=y)
    write_csv(OUTPUT/'iris_split.csv', ['sample_id', 'split'],
              [[int(i)+1,'train'] for i in tr]+[[int(i)+1,'test'] for i in te])
    models = {'Decision tree': DecisionTreeClassifier(max_depth=4, random_state=SEED),
              'Random forest': RandomForestClassifier(n_estimators=40, random_state=SEED)}
    iris_rows = []
    predictions = []
    fig, axes = plt.subplots(1, 2, figsize=(10,4.5), layout='constrained')
    for ax, (name, model) in zip(axes, models.items()):
        model.fit(X[tr], y[tr])
        pred = model.predict(X[te])
        matrix = confusion_matrix(y[te], pred, labels=[0,1,2])
        row = {'model':name, 'accuracy':float(accuracy_score(y[te], pred)),
               'macro_f1':float(f1_score(y[te],pred,average='macro')), 'confusion_matrix':matrix.tolist()}
        iris_rows.append(row)
        predictions.append(pred)
        ConfusionMatrixDisplay(matrix, display_labels=iris.target_names).plot(ax=ax, colorbar=False, cmap='Blues')
        ax.set_title(name)
        print(f"Iris {name}: accuracy={row['accuracy']:.4f}, macro F1={row['macro_f1']:.4f}")
    fig.suptitle(f'Iris held-out test confusion matrices (n={len(te)})')
    fig.savefig(PLOTS/'iris_confusion_matrices.png', dpi=160)
    plt.close(fig)
    write_csv(OUTPUT/'iris_metrics.csv',['model','accuracy','macro_f1'],
              [[r['model'],r['accuracy'],r['macro_f1']] for r in iris_rows])
    write_csv(OUTPUT/'iris_test_predictions.csv',['sample_id','actual','tree_prediction','forest_prediction'],
              [[int(i)+1,int(y[i]),int(p),int(q)] for i,p,q in zip(te,*predictions)])

    wine=load_wine()
    write_csv(DATA/'wine.csv',['sample_id',*wine.feature_names,'target'],
              [[i+1,*features,int(label)] for i,(features,label) in enumerate(zip(wine.data,wine.target))])
    folds=list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(wine.data,wine.target))
    write_csv(OUTPUT/'wine_fold_assignment.csv',['sample_id','validation_fold'],
              sorted([[int(i)+1, k] for k,(_,valid) in enumerate(folds,1) for i in valid]))
    ensembles = {
        'Decision tree': DecisionTreeClassifier(max_depth=4,random_state=SEED),
        'Random forest (40)': RandomForestClassifier(n_estimators=40,random_state=SEED),
        'AdaBoost (30)': AdaBoostClassifier(n_estimators=30,random_state=SEED),
        'Gradient boosting (30)': GradientBoostingClassifier(n_estimators=30,random_state=SEED),
        'Random forest (10)': RandomForestClassifier(n_estimators=10,random_state=SEED),
    }
    cv_rows=[]; fold_rows=[]
    for name,model in ensembles.items():
        result=cross_validate(model,wine.data,wine.target,cv=folds,
                              scoring={'macro_f1':'f1_macro','accuracy':'accuracy'},n_jobs=1)
        row={'model':name,'mean_macro_f1':float(result['test_macro_f1'].mean()),
             'std_macro_f1':float(result['test_macro_f1'].std()),
             'mean_accuracy':float(result['test_accuracy'].mean()),
             'mean_fit_seconds':float(result['fit_time'].mean())}
        cv_rows.append(row)
        print(f"Wine {name}: mean macro F1={row['mean_macro_f1']:.4f}, std={row['std_macro_f1']:.4f}, mean fit={row['mean_fit_seconds']:.4f}s")
        for k,(f,a,t) in enumerate(zip(result['test_macro_f1'],result['test_accuracy'],result['fit_time']),1):
            fold_rows.append([name,k,float(f),float(a),float(t)])
    write_csv(OUTPUT/'wine_cv_summary.csv',list(cv_rows[0]),[list(r.values()) for r in cv_rows])
    write_csv(OUTPUT/'wine_cv_folds.csv',['model','fold','macro_f1','accuracy','fit_seconds'],fold_rows)
    fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
    ax.barh([r['model'] for r in cv_rows],[r['mean_macro_f1'] for r in cv_rows],
            xerr=[r['std_macro_f1'] for r in cv_rows],capsize=4,color=['#64748b','#2563eb','#059669','#0e7490','#93c5fd'])
    ax.invert_yaxis(); ax.set_xlim(0,1.1); ax.set_xlabel('Mean macro F1 (± one fold SD)')
    ax.set_title('Wine: five-fold development comparison'); ax.grid(axis='x',alpha=.2)
    fig.savefig(PLOTS/'wine_ensemble_comparison.png',dpi=160); plt.close(fig)
    summary={'seed':SEED,'iris_train':len(tr),'iris_test':len(te),'iris':iris_rows,'wine_cv':cv_rows}
    write_json(OUTPUT/'classification_summary.json',summary)
    best=max(cv_rows[:4],key=lambda r:r['mean_macro_f1'])
    tree,forest=iris_rows; rf40,rf10=cv_rows[1],cv_rows[4]
    lines=['# Classification Metrics Report','', '## 1. Independent Iris comparison',
      'Built-in scikit-learn Iris: 150 observations, four features, three labelled classes (0=setosa, 1=versicolor, 2=virginica).',
      f'Stratified 75/25 split, seed {SEED}: {len(tr)} training and {len(te)} test examples. Both models use identical held-out examples.',
      'Tree: max_depth=4. Forest: n_estimators=40, default remaining settings. Both use random_state=42. No scaling needed for these tree models.',
      '', '| Model | Test accuracy | Test macro F1 |','|---|---:|---:|']
    lines += [f"| {r['model']} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} |" for r in iris_rows]
    lines += ['',f"Observed forest-minus-tree test accuracy: {forest['accuracy']-tree['accuracy']:+.4f}. A small held-out sample does not establish general superiority.",
      '![Iris confusion matrices](../plots/iris_confusion_matrices.png)', '', '## 2. Wine development-fold ensemble workshop',
      'Built-in scikit-learn Wine: 178 labelled observations, 13 features, three classes. Shared stratified five-fold CV with shuffle=True and random_state=42. No independent final test is reserved for this exercise.',
      'Tree: max_depth=4; RF: 40 or 10 trees; AdaBoost and gradient boosting: 30 learners; all random_state=42. Remaining parameters are defaults.',
      'Macro F1 gives each class equal weight; fold standard deviation is descriptive, not a confidence interval.', '',
      '| Model | Mean macro F1 | Fold SD | Mean accuracy | Mean fit (s) |','|---|---:|---:|---:|---:|']
    lines += [f"| {r['model']} | {r['mean_macro_f1']:.4f} | {r['std_macro_f1']:.4f} | {r['mean_accuracy']:.4f} | {r['mean_fit_seconds']:.4f} |" for r in cv_rows]
    lines += ['',f"Best mean macro F1 among the four requested workshop models: {best['model']} ({best['mean_macro_f1']:.4f}). This is a development comparison, not final generalization evidence.",
      f"40 versus 10 forest trees: mean F1 change {rf40['mean_macro_f1']-rf10['mean_macro_f1']:+.4f}; mean fit times {rf40['mean_fit_seconds']:.4f}s and {rf10['mean_fit_seconds']:.4f}s, respectively. Timing depends on hardware and run conditions.",
      'Random forests combine randomized trees; boosting methods add learners sequentially. An estimator count is a quality/resource trade-off.',
      '![Wine score comparison](../plots/wine_ensemble_comparison.png)', '', '## 3. Evidence and limitations',
      'See outputs/iris_metrics.csv, iris_test_predictions.csv, iris_split.csv, wine_cv_summary.csv, wine_cv_folds.csv, wine_fold_assignment.csv and classification.txt. The included datasets are exported from scikit-learn; no external data or credentials are required. A larger test and deployment measurements would be needed for a real model choice.']
    write_text(REPORTS/'classification_report.md','\n'.join(lines))


if __name__=='__main__':
    main()
