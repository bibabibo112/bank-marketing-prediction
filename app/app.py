import os
import sys
import json
import joblib
import pandas as pd
import streamlit as st

# Thêm thư mục gốc vào sys.path để import src.features
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.features import add_features

st.set_page_config(page_title="Bank Marketing Prediction", page_icon="🏦", layout="wide")

@st.cache_resource
def load_artifacts():
    pre = joblib.load(os.path.join(ROOT_DIR, "models", "preprocessor.joblib"))
    model = joblib.load(os.path.join(ROOT_DIR, "models", "tv2_random_forest.joblib"))
    with open(os.path.join(ROOT_DIR, "models", "threshold.json"), "r") as f:
        cfg = json.load(f)
    return pre, model, cfg

pre, model, cfg = load_artifacts()
THRESHOLD = cfg.get("threshold", 0.1)
COST = cfg.get("cost_per_call", 5)
REV = cfg.get("revenue_per_signup", 50)

st.title("🏦 Dự đoán Khách hàng Đăng ký Tiền gửi Có kỳ hạn")
st.caption(
    f"Mô hình: Random Forest (Tuned) | Ngưỡng quyết định tối ưu: **{THRESHOLD}** "
    f"(Chi phí gọi: {COST} | Doanh thu chốt đơn: {REV})"
)

with st.form("customer_form"):
    st.subheader("1. Thông tin nhân khẩu học & tài chính cá nhân")
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input("Tuổi (age)", min_value=18, max_value=100, value=38)
        job = st.selectbox("Nghề nghiệp (job)", [
            "admin.", "blue-collar", "technician", "services", "management",
            "retired", "entrepreneur", "self-employed", "housemaid",
            "unemployed", "student", "unknown"
        ])
    with c2:
        marital = st.selectbox("Tình trạng hôn nhân (marital)", ["married", "single", "divorced", "unknown"])
        education = st.selectbox("Trình độ học vấn (education)", [
            "university.degree", "high.school", "basic.9y", "professional.course",
            "basic.4y", "basic.6y", "unknown", "illiterate"
        ])
    with c3:
        default = st.selectbox("Nợ xấu tín dụng (default)", ["no", "unknown", "yes"])
        housing = st.selectbox("Vay mua nhà (housing)", ["yes", "no", "unknown"])
        loan = st.selectbox("Vay cá nhân (loan)", ["no", "yes", "unknown"])

    st.subheader("2. Thông tin liên hệ chiến dịch")
    c4, c5, c6 = st.columns(3)
    with c4:
        contact = st.selectbox("Kênh liên hệ (contact)", ["cellular", "telephone"])
        month = st.selectbox("Tháng liên hệ (month)", [
            "may", "jul", "aug", "jun", "nov", "apr", "oct", "sep", "mar", "dec"
        ])
        day_of_week = st.selectbox("Thứ trong tuần (day_of_week)", ["mon", "tue", "wed", "thu", "fri"])
    with c5:
        campaign = st.number_input("Số lần gọi chiến dịch này (campaign)", min_value=1, max_value=50, value=1)
        pdays = st.number_input("Số ngày từ lần gọi trước (pdays, 999 = chưa gọi)", min_value=0, max_value=999, value=999)
    with c6:
        previous = st.number_input("Số lần gọi các chiến dịch trước (previous)", min_value=0, max_value=20, value=0)
        poutcome = st.selectbox("Kết quả chiến dịch trước (poutcome)", ["nonexistent", "failure", "success"])

    with st.expander("3. Chỉ số kinh tế vĩ mô (Mặc định theo trung vị thị trường)", expanded=False):
        m1, m2, m3 = st.columns(3)
        with m1:
            emp_var_rate = st.number_input("Tỷ lệ biến động việc làm (emp.var.rate)", value=-1.8, step=0.1)
            cons_price_idx = st.number_input("Chỉ số giá tiêu dùng (cons.price.idx)", value=93.075, step=0.01)
        with m2:
            cons_conf_idx = st.number_input("Chỉ số niềm tin tiêu dùng (cons.conf.idx)", value=-40.0, step=0.5)
            euribor3m = st.number_input("Lãi suất Euribor 3 tháng (euribor3m)", value=1.405, step=0.05)
        with m3:
            nr_employed = st.number_input("Số lượng lao động (nr.employed)", value=5099.1, step=1.0)

    submitted = st.form_submit_button("🔍 Dự đoán & Đánh giá Lợi nhuận", use_container_width=True)

if submitted:
    raw_input = pd.DataFrame([{
        "age": age, "job": job, "marital": marital, "education": education,
        "default": default, "housing": housing, "loan": loan,
        "contact": contact, "month": month, "day_of_week": day_of_week,
        "campaign": campaign, "pdays": pdays, "previous": previous, "poutcome": poutcome,
        "emp.var.rate": emp_var_rate, "cons.price.idx": cons_price_idx,
        "cons.conf.idx": cons_conf_idx, "euribor3m": euribor3m, "nr.employed": nr_employed
    }])

    try:
        featured_df = add_features(raw_input)
        # Bổ sung pdays gốc phòng trường hợp preprocessor yêu cầu
        featured_df["pdays"] = pdays

        # Khớp đúng thứ tự cột đầu vào của preprocessor
        if hasattr(pre, "feature_names_in_"):
            for col in pre.feature_names_in_:
                if col not in featured_df.columns:
                    featured_df[col] = 0
            featured_df = featured_df[pre.feature_names_in_]

        X_transformed = pre.transform(featured_df)

        # Khớp chính xác 64 cột đặc trưng mà RandomForest đã học
        if hasattr(pre, "get_feature_names_out") and hasattr(model, "feature_names_in_"):
            out_cols = [c.split("__")[-1] for c in pre.get_feature_names_out()]
            X_df = pd.DataFrame(
                X_transformed.toarray() if hasattr(X_transformed, "toarray") else X_transformed,
                columns=out_cols
            )
            X_final = X_df.reindex(columns=model.feature_names_in_, fill_value=0)
        else:
            # Nếu model không lưu tên cột, cắt đúng số chiều n_features_in_
            X_final = X_transformed[:, :model.n_features_in_]

        prob = float(model.predict_proba(X_final)[0, 1])
        expected_profit = prob * REV - COST
        should_call = prob >= THRESHOLD

        st.divider()
        r1, r2, r3 = st.columns(3)
        r1.metric("Xác suất đăng ký (p)", f"{prob:.2%}")
        r2.metric("Ngưỡng hòa vốn / tối ưu", f"{THRESHOLD:.1%}")
        r3.metric("Lợi nhuận kỳ vọng / cuộc gọi", f"{expected_profit:+.2f}")

        if should_call:
            st.success(f"✅ **KHUYẾN NGHỊ: NÊN GỌI ĐIỆN** — Xác suất ({prob:.2%}) vượt ngưỡng tối ưu ({THRESHOLD:.1%}).")
        else:
            st.warning(f"⛔ **KHUYẾN NGHỊ: KHÔNG NÊN GỌI** — Xác suất ({prob:.2%}) thấp hơn ngưỡng ({THRESHOLD:.1%}), gọi sẽ lỗ kỳ vọng.")
    except Exception as e:
        st.error(f"Lỗi khi xử lý dữ liệu đầu vào: {e}")
