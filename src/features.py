import pandas as pd

MONTH_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4,
    "may": 5, "jun": 6, "jul": 7, "aug": 8,
    "sep": 9, "oct": 10, "nov": 11, "dec": 12
}

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Tạo các đặc trưng bổ sung đồng bộ với pipeline tiền xử lý."""
    out = df.copy()

    # 1. Xử lý biến pdays (999 nghĩa là chưa từng liên hệ trước đó)
    if "pdays" in out.columns:
        out["has_valid_pdays"] = (out["pdays"] != 999).astype(int)
        out["pdays_clean"] = out["pdays"].replace(999, -1)
        out = out.drop(columns=["pdays"])

    # 2. Lịch sử liên hệ
    if "previous" in out.columns:
        out["was_contacted_before"] = (out["previous"] > 0).astype(int)

    if "campaign" in out.columns and "previous" in out.columns:
        out["total_contacts"] = out["campaign"] + out["previous"]

    # 3. Chuyển đổi tháng sang số
    if "month" in out.columns:
        out["month_num"] = out["month"].str.lower().map(MONTH_MAP).fillna(5).astype(int)

    # 4. Nhóm độ tuổi
    if "age" in out.columns:
        out["age_group"] = pd.cut(
            out["age"],
            bins=[0, 29, 44, 59, 120],
            labels=["<30", "30-44", "45-59", "60+"]
        ).astype(str)

    return out
