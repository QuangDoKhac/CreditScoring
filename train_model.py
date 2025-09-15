# train_model.py
# Huấn luyện mô hình XGBoost với dữ liệu Credit Scoring
# và lưu model + preprocessor + danh sách feature

import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# ===============================
# 1. Đọc dữ liệu gốc
# ===============================
df = pd.read_csv("cs-training.csv")

# Đổi tên cột mục tiêu
df = df.rename(columns={"SeriousDlqin2yrs": "TARGET"})

# Xử lý thiếu
df = df.dropna()

# ===============================
# 2. Tách biến đầu vào & đầu ra
# ===============================
X = df.drop(columns=["TARGET"])
y = df["TARGET"]

feature_names = X.columns.tolist()

# ===============================
# 3. Chuẩn hóa dữ liệu
# ===============================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ===============================
# 4. Chia tập train/test
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# ===============================
# 5. Huấn luyện mô hình XGBoost
# ===============================
model = XGBClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=5,
    random_state=42,
    use_label_encoder=False,
    eval_metric="logloss"
)
model.fit(X_train, y_train)

# ===============================
# 6. Lưu model + scaler + features
# ===============================
os.makedirs("output_model", exist_ok=True)

joblib.dump(model, "output_model/xgb_model.joblib")
joblib.dump(scaler, "output_model/scaler.joblib")

pd.DataFrame({"feature": feature_names}).to_csv("output_model/feature_names.csv", index=False)

print("✅ Huấn luyện xong! Model & file cần thiết đã được lưu trong folder output_model/")
