import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, confusion_matrix

# Load data
data = pd.read_csv(r"C:\Users\saraye tel\OneDrive\Desktop\ARCH_Roadmap\Datasets\Credit-Card\creditcard.csv")
df = pd.DataFrame(data)

# ---- Exploratory Analysis ----
print(df["Class"].value_counts())  # Class distribution
print(df["Class"].value_counts(normalize=True) * 100)

sns.countplot(x="Class", data=df)
plt.title("Class Distribution (0 = Not Fraud, 1 = Fraud)")
plt.show()

# ---- Split Data ----
X = df.drop("Class", axis=1).values
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

# ---- Scaling ----
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test  = sc.transform(X_test)

# ---- Handle imbalance with SMOTE ----
sm = SMOTE(random_state=42)
X_resampled, y_resampled = sm.fit_resample(X_train, y_train)

# ---- Models ----
models = {
    "Logistic Regression": LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
),
    "Random Forest": RandomForestClassifier(
    n_estimators=50,
    max_depth=10,
    n_jobs=-1,
    class_weight="balanced",
    random_state=42
),
    "Gradient Boosting": GradientBoostingClassifier(
    n_estimators=50,      
    learning_rate=0.1,     
    max_depth=3,           
    subsample=0.8,         
    max_features="sqrt",   
    random_state=42
)
}

accuracy_scores = {}

# ---- Training and Evaluation ----
for name, model in models.items():
    model.fit(X_resampled, y_resampled)
    pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, pred)
    cl = classification_report(y_test, pred, target_names=["Not Fraud", "Fraud"])
    ras = roc_auc_score(y_test, pred)
    cm = confusion_matrix(y_test, pred)
    accuracy_scores[name] = acc
    
    print(f"\nModel : {name}")
    print(f"Accuracy: {acc:.4f}")
    print("Classification Report:")
    print(cl)
    print(f"ROC-AUC Score: {ras:.4f}")
    
    # Confusion Matrix chart
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, fmt="d", annot=True, cmap="Blues",
                xticklabels=["Not Fraud", "Fraud"],
                yticklabels=["Not Fraud", "Fraud"])
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

# ---- Accuracy Comparison Chart ----
plt.figure(figsize=(6, 5))
sns.barplot(x=list(accuracy_scores.keys()), y=list(accuracy_scores.values()), palette="viridis")
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig("model_accuracy_comparison.png", dpi=300)
plt.show()