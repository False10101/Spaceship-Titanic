# ==================================================================================
# SPACESHIP TITANIC: PHASE 2 — FIRST ROUND OF MODELS
# Algorithms: 1R, Naive Bayes, Decision Tree (CART), KNN
# Evaluation: Confusion Matrix, ROC Curves
# ==================================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             ConfusionMatrixDisplay, roc_curve, auc,
                             classification_report)
import warnings
warnings.filterwarnings('ignore')

# ==================================================================================
# 1. LOAD DATA
# ==================================================================================
train = pd.read_csv('train.csv')
test  = pd.read_csv('test.csv')
test['Transported'] = np.nan
all_data = pd.concat([train, test], axis=0).reset_index(drop=True)

# ==================================================================================
# 2. BASIC PREPROCESSING (EDA-driven decisions from Phase 1)
# ==================================================================================
spend_feats = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']

# CryoSleep passengers spend nothing — set to 0
all_data.loc[all_data['CryoSleep'] == True, spend_feats] = 0

# Impute missing numerics with median
num_imputer = SimpleImputer(strategy='median')
all_data[spend_feats + ['Age']] = num_imputer.fit_transform(
    all_data[spend_feats + ['Age']])

# Impute missing categoricals with mode
cat_feats = ['HomePlanet', 'CryoSleep', 'Destination', 'VIP']
for col in cat_feats:
    all_data[col] = all_data[col].fillna(all_data[col].mode()[0])

# ==================================================================================
# 3. FEATURE ENGINEERING (basic only — no spatial physics)
# ==================================================================================
# Total spend + zero-spend flag
all_data['TotalSpend'] = all_data[spend_feats].sum(axis=1)
all_data['NoSpending'] = (all_data['TotalSpend'] == 0).astype(int)

# Split Cabin into Deck / Num / Side
all_data['Cabin'] = all_data['Cabin'].fillna('F/9999/P')
all_data[['Deck', 'Num', 'Side']] = all_data['Cabin'].str.split('/', expand=True)

# Bin Age into groups (EDA showed non-linear relationship)
all_data['AgeGroup'] = pd.cut(
    all_data['Age'],
    bins=[0, 12, 18, 30, 50, 200],
    labels=['Child', 'Teen', 'YoungAdult', 'Adult', 'Senior']
)

# ==================================================================================
# 4. ENCODE & PREPARE
# ==================================================================================
drop_cols = ['PassengerId', 'Cabin', 'Name', 'Num']
all_data = all_data.drop(columns=drop_cols)

le = LabelEncoder()
cat_cols = ['HomePlanet', 'CryoSleep', 'Destination', 'VIP',
            'Deck', 'Side', 'AgeGroup']
for col in cat_cols:
    all_data[col] = le.fit_transform(all_data[col].astype(str))

X = all_data[all_data['Transported'].notnull()].drop('Transported', axis=1)
y = all_data[all_data['Transported'].notnull()]['Transported'].astype(int)
X_test_final = all_data[all_data['Transported'].isnull()].drop('Transported', axis=1)

# Train/test split (80/20 stratified)
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Normalize for KNN (critical — large-range features dominate distance)
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled   = scaler.transform(X_val)

# ==================================================================================
# 5. 1R CLASSIFIER (manual implementation)
# ==================================================================================
class OneRClassifier:
    def __init__(self): 
        self.best_feature = None
        self.rules = {}

    def fit(self, X, y):
        X = pd.DataFrame(X)
        y = pd.Series(y)
        best_error = float('inf')

        for col in X.columns:
            rules = {}
            error = 0
            for val in X[col].unique():
                mask = X[col] == val
                majority = y[mask].mode()[0]
                rules[val] = majority
                error += (y[mask] != majority).sum()
            if error < best_error:
                best_error = error
                self.best_feature = col
                self.rules = rules
        print(f"  1R Best Feature: Column index {self.best_feature} "
              f"(error={best_error}/{len(y)})")

    def predict(self, X):
        X = pd.DataFrame(X)
        col = self.best_feature
        return X[col].map(self.rules).fillna(
            pd.Series(self.rules).mode()[0]).astype(int).values

    def predict_proba(self, X):
        preds = self.predict(X)
        proba = np.zeros((len(preds), 2))
        proba[preds == 0, 0] = 1.0
        proba[preds == 1, 1] = 1.0
        return proba

# ==================================================================================
# 6. TRAIN ALL MODELS
# ==================================================================================
print("Training models...\n")

models = {
    '1R':            OneRClassifier(),
    'Naive Bayes':   GaussianNB(),
    'Decision Tree': DecisionTreeClassifier(
                         criterion='gini',
                         max_depth=6,
                         min_samples_leaf=30,
                         random_state=42),
    'KNN':           KNeighborsClassifier(
                         n_neighbors=5,
                         metric='minkowski',
                         weights='distance')
}

# 1R and Decision Tree and Naive Bayes use unscaled data
# KNN uses scaled data
scaled_models = {'KNN'}

results = {}

for name, model in models.items():
    Xtr = X_train_scaled if name in scaled_models else X_train.values
    Xvl = X_val_scaled   if name in scaled_models else X_val.values

    model.fit(Xtr, y_train.values)
    preds = model.predict(Xvl)
    proba = model.predict_proba(Xvl)[:, 1]

    acc = accuracy_score(y_val, preds)
    cm  = confusion_matrix(y_val, preds)
    fpr, tpr, _ = roc_curve(y_val, proba)
    roc_auc = auc(fpr, tpr)

    results[name] = {
        'model': model, 'preds': preds, 'proba': proba,
        'acc': acc, 'cm': cm, 'fpr': fpr, 'tpr': tpr, 'auc': roc_auc
    }

    print(f"[{name}]")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  AUC      : {roc_auc:.4f}")
    print(classification_report(y_val, preds,
          target_names=['Not Transported', 'Transported']))

# ==================================================================================
# 7. CONFUSION MATRICES (2x2 grid)
# ==================================================================================
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

for i, (name, res) in enumerate(results.items()):
    disp = ConfusionMatrixDisplay(
        confusion_matrix=res['cm'],
        display_labels=['Not Transported', 'Transported'])
    disp.plot(ax=axes[i], colorbar=False, cmap='Blues')
    axes[i].set_title(f'{name}\nAccuracy: {res["acc"]:.4f}', fontsize=13)

plt.suptitle('Confusion Matrices — Phase 2 Models', fontsize=15, y=1.01)
plt.tight_layout()
plt.savefig('phase2_confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: phase2_confusion_matrices.png")

# ==================================================================================
# 8. ROC CURVES (all models on one plot)
# ==================================================================================
plt.figure(figsize=(8, 6))

colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']

for (name, res), color in zip(results.items(), colors):
    plt.plot(res['fpr'], res['tpr'], color=color, lw=2,
             label=f"{name} (AUC = {res['auc']:.4f})")

plt.plot([0,1], [0,1], 'k--', lw=1, label='Random Guess')
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curves — Phase 2 Model Comparison', fontsize=14)
plt.legend(loc='lower right', fontsize=11)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('phase2_roc_curves.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: phase2_roc_curves.png")

# ==================================================================================
# 9. RESULTS SUMMARY TABLE (visual)
# ==================================================================================
summary_data = {
    'Model': list(results.keys()),
    'Accuracy': [f"{res['acc']:.4f}" for res in results.values()],
    'AUC': [f"{res['auc']:.4f}" for res in results.values()],
    'Precision (avg)': [f"{classification_report(y_val, res['preds'], output_dict=True)['weighted avg']['precision']:.4f}" for res in results.values()],
    'Recall (avg)': [f"{classification_report(y_val, res['preds'], output_dict=True)['weighted avg']['recall']:.4f}" for res in results.values()],
    'F1 (avg)': [f"{classification_report(y_val, res['preds'], output_dict=True)['weighted avg']['f1-score']:.4f}" for res in results.values()],
}

df_summary = pd.DataFrame(summary_data)

fig, ax = plt.subplots(figsize=(10, 3))
ax.axis('off')
table = ax.table(
    cellText=df_summary.values,
    colLabels=df_summary.columns,
    cellLoc='center',
    loc='center'
)
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1.2, 2)

# Highlight header
for j in range(len(df_summary.columns)):
    table[0, j].set_facecolor('#2c3e50')
    table[0, j].set_text_props(color='white', fontweight='bold')

# Highlight best model row (Decision Tree = index 2)
for j in range(len(df_summary.columns)):
    table[3, j].set_facecolor('#d5f5e3')

plt.title('Phase 2 — Model Comparison Summary', fontsize=13, pad=20)
plt.tight_layout()
plt.savefig('phase2_results_table.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: phase2_results_table.png")

# ==================================================================================
# 9. KAGGLE SUBMISSION (best model by AUC)
# ==================================================================================
best_name = max(results, key=lambda k: results[k]['auc'])
print(f"\nBest model by AUC: {best_name} ({results[best_name]['auc']:.4f})")

best_model = results[best_name]['model']
Xte = X_test_final.values

# Decision Tree and Naive Bayes and 1R use unscaled test data
# KNN uses scaled
if best_name in scaled_models:
    Xte = scaler.transform(X_test_final)

final_preds = best_model.predict(Xte).astype(bool)
n_true  = sum(final_preds)
n_false = len(final_preds) - n_true
print(f"Sanity check — True: {n_true}, False: {n_false}")

if n_true < 500:
    print("WARNING: Model broken. Do not submit.")
else:
    submission = pd.DataFrame({
        'PassengerId': test['PassengerId'],
        'Transported': final_preds
    })
    submission.to_csv('submission_phase2.csv', index=False)
    print(f"Saved: submission_phase2.csv")