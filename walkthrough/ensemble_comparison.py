from sklearn.datasets import load_wine
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier

X, y = load_wine(return_X_y=True)
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
models = {
    'tree': DecisionTreeClassifier(max_depth=4, random_state=42),
    'forest': RandomForestClassifier(n_estimators=40, random_state=42),
    'adaboost': AdaBoostClassifier(n_estimators=30, random_state=42),
    'gradient': GradientBoostingClassifier(n_estimators=30, random_state=42),
}
for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=folds, scoring='f1_macro')
    print(name, 'mean', round(scores.mean(), 3), 'std', round(scores.std(), 3))
