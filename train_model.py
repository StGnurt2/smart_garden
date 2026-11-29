import os
import joblib
import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "garden_ai_online.joblib")

# Đặc trưng: [soil_pct, temp_c, min_soil, target_soil, max_temp]
# Nhãn: 0 = Ổn định, 1 = Cần tưới, 2 = Nóng quá ngưỡng, 3 = Vừa khô vừa nóng
BASE_X = np.array([
    [65.0, 26.0, 55.0, 75.0, 29.0],
    [22.0, 27.0, 15.0, 25.0, 34.0],
    [55.0, 26.5, 45.0, 65.0, 30.0],
    [35.0, 25.0, 55.0, 75.0, 29.0],
    [10.0, 26.0, 15.0, 25.0, 34.0],
    [68.0, 32.0, 55.0, 75.0, 29.0],
    [24.0, 36.5, 15.0, 25.0, 34.0],
    [30.0, 33.0, 55.0, 75.0, 29.0],
], dtype=float)

BASE_Y = np.array([0, 0, 0, 1, 1, 2, 2, 3], dtype=int)
CLASSES = np.array([0, 1, 2, 3], dtype=int)


def build_new_model():
    return make_pipeline(
        StandardScaler(),
        SGDClassifier(loss="log_loss", random_state=42, max_iter=1000),
    )


def init_or_load_model(model_path: str = MODEL_PATH):
    if os.path.exists(model_path):
        return joblib.load(model_path)
    model = build_new_model()
    model.named_steps["sgdclassifier"].partial_fit(
        model.named_steps["standardscaler"].fit_transform(BASE_X),
        BASE_Y,
        classes=CLASSES,
    )
    joblib.dump(model, model_path, compress=3)
    return model


def learn_from_plant_config(min_soil: int, target_soil: int, max_temp: float, model_path: str = MODEL_PATH):
    """Sinh vài mẫu chuẩn quanh ngưỡng của cây mới rồi cập nhật nhẹ cho mô hình."""
    model = init_or_load_model(model_path)
    scaler = model.named_steps["standardscaler"]
    clf = model.named_steps["sgdclassifier"]

    mid_soil = (min_soil + target_soil) / 2.0
    cool_temp = max_temp - 3.5
    hot_temp = max_temp + 2.5

    new_x = np.array([
        [mid_soil, cool_temp, min_soil, target_soil, max_temp],               # 0: Ổn định
        [max(0.0, min_soil - 10.0), cool_temp, min_soil, target_soil, max_temp], # 1: Khô đất
        [mid_soil, hot_temp, min_soil, target_soil, max_temp],               # 2: Nóng
        [max(0.0, min_soil - 10.0), hot_temp, min_soil, target_soil, max_temp], # 3: Khô + nóng
    ], dtype=float)
    new_y = np.array([0, 1, 2, 3], dtype=int)

    scaler.partial_fit(new_x)
    clf.partial_fit(scaler.transform(new_x), new_y)
    joblib.dump(model, model_path, compress=3)
    return model


if __name__ == "__main__":
    init_or_load_model()
    print("Đã khởi tạo mô hình học tăng cường nhẹ tại:", MODEL_PATH)