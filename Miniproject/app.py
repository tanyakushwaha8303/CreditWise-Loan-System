
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# --------------------------------
# 1. Load saved ML objects
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "loan_model.pkl")
scaler = joblib.load(BASE_DIR / "loan_scaler.pkl")
encoder = joblib.load(BASE_DIR / "loan_encoder.pkl")
feature_columns = joblib.load(BASE_DIR / "loan_feature_columns.pkl")

# Original categorical columns and their order
categorical_cols = [
    "Employment_Status",
    "Marital_Status",
    "Loan_Purpose",
    "Property_Area",
    "Gender",
    "Employer_Category"
]

# Education mapping from your LabelEncoder
education_mapping = {
    "Graduate": 0,
    "Not Graduate": 1
}

# --------------------------------
# 2. Streamlit page configuration
# --------------------------------

st.set_page_config(
    page_title="CreditWise Loan System",
    page_icon="🏦",
    layout="centered"
)

st.title("🏦 CreditWise Loan Approval System")
st.write("Enter the applicant details to predict loan approval.")

# --------------------------------
# 3. Create applicant input form
# --------------------------------

with st.form("loan_application_form"):

    st.subheader("Applicant Financial Details")

    applicant_income = st.number_input(
        "Applicant Income", min_value=0.0, value=50000.0
    )

    coapplicant_income = st.number_input(
        "Coapplicant Income", min_value=0.0, value=0.0
    )

    age = st.number_input(
        "Age", min_value=0, value=30
    )

    dependents = st.number_input(
        "Dependents", min_value=0, value=0
    )

    credit_score = st.number_input(
        "Credit Score", min_value=0.0, value=700.0
    )

    existing_loans = st.number_input(
        "Existing Loans", min_value=0, value=0
    )

    dti_ratio = st.number_input(
        "DTI Ratio", min_value=0.0, value=0.3
    )

    savings = st.number_input(
        "Savings", min_value=0.0, value=50000.0
    )

    collateral_value = st.number_input(
        "Collateral Value", min_value=0.0, value=100000.0
    )

    loan_amount = st.number_input(
        "Loan Amount", min_value=0.0, value=200000.0
    )

    loan_term = st.number_input(
        "Loan Term", min_value=1, value=12
    )

    st.subheader("Applicant Personal Details")

    education = st.selectbox(
        "Education Level",
        list(education_mapping.keys())
    )

    # Options are loaded from your fitted encoder
    employment = st.selectbox(
        "Employment Status", encoder.categories_[0].tolist()
    )

    marital = st.selectbox(
        "Marital Status", encoder.categories_[1].tolist()
    )

    purpose = st.selectbox(
        "Loan Purpose", encoder.categories_[2].tolist()
    )

    property_area = st.selectbox(
        "Property Area", encoder.categories_[3].tolist()
    )

    gender = st.selectbox(
        "Gender", encoder.categories_[4].tolist()
    )

    employer = st.selectbox(
        "Employer Category", encoder.categories_[5].tolist()
    )

    submitted = st.form_submit_button("Predict Loan Approval")

# --------------------------------
# 4. Process data and predict
# --------------------------------

if submitted:

    # Numerical and education features
    input_data = pd.DataFrame([{
        "Applicant_Income": applicant_income,
        "Coapplicant_Income": coapplicant_income,
        "Age": age,
        "Dependents": dependents,
        "Existing_Loans": existing_loans,
        "Savings": savings,
        "Collateral_Value": collateral_value,
        "Loan_Amount": loan_amount,
        "Loan_Term": loan_term,
        "Education_Level": education_mapping[education]
    }])

    # Categorical input for OneHotEncoder
    categorical_data = pd.DataFrame([{
        "Employment_Status": employment,
        "Marital_Status": marital,
        "Loan_Purpose": purpose,
        "Property_Area": property_area,
        "Gender": gender,
        "Employer_Category": employer
    }])

    # Apply your fitted encoder
    encoded_values = encoder.transform(categorical_data)

    encoded_df = pd.DataFrame(
        encoded_values,
        columns=encoder.get_feature_names_out(categorical_cols)
    )

    # Apply the same feature engineering as your notebook
    engineered_features = pd.DataFrame({
        "DTI_Ratio_sq": [dti_ratio ** 2],
        "Credit_Score_sq": [credit_score ** 2]
    })

    # Combine all 27 features
    final_input = pd.concat(
        [input_data, encoded_df, engineered_features],
        axis=1
    )

    # Maintain exact training feature order
    final_input = final_input.reindex(columns=feature_columns)

    # Apply fitted scaler
    scaled_input = scaler.transform(final_input)

    # Predict
    prediction = model.predict(scaled_input)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("Loan Approved! ✅")
    else:
        st.error("Loan Not Approved ❌")

    # Display probability if supported by the model
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(scaled_input)[0]
        approval_index = list(model.classes_).index(1)
        approval_probability = probabilities[approval_index]

        st.write(
            f"Predicted approval probability: "
            f"**{approval_probability:.2%}**"
        )

    st.caption(
        "This is an ML model prediction, not an actual bank loan decision."
    )
