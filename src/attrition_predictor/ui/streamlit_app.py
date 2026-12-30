"""Interactive HR Attrition Risk Intelligence Dashboard powered by Streamlit & SHAP."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

from attrition_predictor.config import (
    CATEGORICAL_CATEGORIES,
    DEFAULT_FEATURE_VALUES,
    PROJECT_ROOT,
)
from attrition_predictor.models.predict import AttritionPredictor

PRESETS: dict[str, dict[str, Any]] = {
    "Baseline Median Profile": dict(DEFAULT_FEATURE_VALUES),
    "High-Risk Burnout Sales Rep": {
        **DEFAULT_FEATURE_VALUES,
        "Age": 26,
        "BusinessTravel": "Travel_Frequently",
        "Department": "Sales",
        "DistanceFromHome": 22,
        "Education": 2,
        "EducationField": "Marketing",
        "EnvironmentSatisfaction": 1,
        "JobInvolvement": 2,
        "JobLevel": 1,
        "JobRole": "Sales Representative",
        "JobSatisfaction": 1,
        "MaritalStatus": "Single",
        "MonthlyIncome": 2350,
        "NumCompaniesWorked": 4,
        "OverTime": "Yes",
        "PercentSalaryHike": 11,
        "RelationshipSatisfaction": 1,
        "StockOptionLevel": 0,
        "TotalWorkingYears": 3,
        "TrainingTimesLastYear": 1,
        "WorkLifeBalance": 1,
        "YearsAtCompany": 1,
        "YearsInCurrentRole": 0,
        "YearsSinceLastPromotion": 1,
        "YearsWithCurrManager": 0,
    },
    "Mid-Tenure R&D Engineer": {
        **DEFAULT_FEATURE_VALUES,
        "Age": 34,
        "BusinessTravel": "Travel_Rarely",
        "Department": "Research & Development",
        "DistanceFromHome": 9,
        "Education": 4,
        "EducationField": "Life Sciences",
        "EnvironmentSatisfaction": 3,
        "JobInvolvement": 3,
        "JobLevel": 2,
        "JobRole": "Research Scientist",
        "JobSatisfaction": 3,
        "MaritalStatus": "Married",
        "MonthlyIncome": 5800,
        "NumCompaniesWorked": 2,
        "OverTime": "No",
        "StockOptionLevel": 1,
        "TotalWorkingYears": 9,
        "YearsAtCompany": 5,
        "YearsInCurrentRole": 4,
        "YearsSinceLastPromotion": 2,
        "YearsWithCurrManager": 4,
    },
    "Low-Risk Senior Director": {
        **DEFAULT_FEATURE_VALUES,
        "Age": 48,
        "BusinessTravel": "Travel_Rarely",
        "Department": "Research & Development",
        "DistanceFromHome": 4,
        "Education": 4,
        "EducationField": "Medical",
        "EnvironmentSatisfaction": 4,
        "JobInvolvement": 4,
        "JobLevel": 5,
        "JobRole": "Research Director",
        "JobSatisfaction": 4,
        "MaritalStatus": "Married",
        "MonthlyIncome": 17500,
        "NumCompaniesWorked": 1,
        "OverTime": "No",
        "PercentSalaryHike": 18,
        "PerformanceRating": 4,
        "RelationshipSatisfaction": 4,
        "StockOptionLevel": 2,
        "TotalWorkingYears": 24,
        "WorkLifeBalance": 3,
        "YearsAtCompany": 15,
        "YearsInCurrentRole": 8,
        "YearsSinceLastPromotion": 2,
        "YearsWithCurrManager": 8,
    },
}


@st.cache_resource
def load_predictor() -> AttritionPredictor:
    """Load and cache the serialized ML pipeline bundle."""
    return AttritionPredictor.from_artifact()


def _render_sidebar_inputs() -> dict[str, Any]:
    """Render all 30 IBM HR inputs cleanly grouped into 4 sidebar sections."""
    st.sidebar.header("Employee Profile Builder")
    preset_name = st.sidebar.selectbox(
        "Quick Profile Preset",
        options=list(PRESETS.keys()),
        index=0,
    )
    defaults = PRESETS[preset_name]

    with st.sidebar.expander("1. Demographics & Role", expanded=True):
        age = st.slider("Age", 18, 60, int(defaults["Age"]))
        gender = st.selectbox(
            "Gender",
            options=list(CATEGORICAL_CATEGORIES["Gender"]),
            index=CATEGORICAL_CATEGORIES["Gender"].index(defaults["Gender"]),
        )
        marital_status = st.selectbox(
            "Marital Status",
            options=list(CATEGORICAL_CATEGORIES["MaritalStatus"]),
            index=CATEGORICAL_CATEGORIES["MaritalStatus"].index(defaults["MaritalStatus"]),
        )
        department = st.selectbox(
            "Department",
            options=list(CATEGORICAL_CATEGORIES["Department"]),
            index=CATEGORICAL_CATEGORIES["Department"].index(defaults["Department"]),
        )
        job_role = st.selectbox(
            "Job Role",
            options=list(CATEGORICAL_CATEGORIES["JobRole"]),
            index=CATEGORICAL_CATEGORIES["JobRole"].index(defaults["JobRole"]),
        )
        education = st.slider("Education (1=Below College, 5=Doctor)", 1, 5, int(defaults["Education"]))
        education_field = st.selectbox(
            "Education Field",
            options=list(CATEGORICAL_CATEGORIES["EducationField"]),
            index=CATEGORICAL_CATEGORIES["EducationField"].index(defaults["EducationField"]),
        )
        distance_from_home = st.slider(
            "Distance from Home (km)", 1, 35, int(defaults["DistanceFromHome"])
        )
        business_travel = st.selectbox(
            "Business Travel",
            options=list(CATEGORICAL_CATEGORIES["BusinessTravel"]),
            index=CATEGORICAL_CATEGORIES["BusinessTravel"].index(defaults["BusinessTravel"]),
        )

    with st.sidebar.expander("2. Compensation & Equity", expanded=False):
        monthly_income = st.number_input(
            "Monthly Income ($)", 1000, 25000, int(defaults["MonthlyIncome"]), step=100
        )
        job_level = st.slider("Job Level (1=Junior, 5=Executive)", 1, 5, int(defaults["JobLevel"]))
        stock_option_level = st.slider(
            "Stock Option Level (0=None, 3=High)", 0, 3, int(defaults["StockOptionLevel"])
        )
        percent_salary_hike = st.slider(
            "Last Salary Hike (%)", 10, 25, int(defaults["PercentSalaryHike"])
        )
        daily_rate = st.number_input(
            "Daily Rate ($)", 100, 1500, int(defaults["DailyRate"]), step=25
        )
        hourly_rate = st.slider("Hourly Rate ($)", 30, 100, int(defaults["HourlyRate"]))
        monthly_rate = st.number_input(
            "Monthly Rate ($)", 2000, 27000, int(defaults["MonthlyRate"]), step=250
        )

    with st.sidebar.expander("3. Tenure & Mobility", expanded=False):
        total_working_years = st.slider(
            "Total Working Years", 0, 40, int(defaults["TotalWorkingYears"])
        )
        years_at_company = st.slider(
            "Years at Company", 0, 40, int(defaults["YearsAtCompany"])
        )
        years_in_current_role = st.slider(
            "Years in Current Role", 0, 20, int(defaults["YearsInCurrentRole"])
        )
        years_since_promotion = st.slider(
            "Years Since Last Promotion", 0, 15, int(defaults["YearsSinceLastPromotion"])
        )
        years_with_curr_manager = st.slider(
            "Years with Current Manager", 0, 20, int(defaults["YearsWithCurrManager"])
        )
        num_companies_worked = st.slider(
            "Companies Previously Worked", 0, 9, int(defaults["NumCompaniesWorked"])
        )
        training_times = st.slider(
            "Training Sessions Last Year", 0, 6, int(defaults["TrainingTimesLastYear"])
        )

    with st.sidebar.expander("4. Engagement & Work-Life", expanded=True):
        overtime = st.selectbox(
            "Works Overtime?",
            options=list(CATEGORICAL_CATEGORIES["OverTime"]),
            index=CATEGORICAL_CATEGORIES["OverTime"].index(defaults["OverTime"]),
        )
        job_satisfaction = st.slider(
            "Job Satisfaction (1=Low, 4=High)", 1, 4, int(defaults["JobSatisfaction"])
        )
        env_satisfaction = st.slider(
            "Environment Satisfaction (1=Low, 4=High)",
            1,
            4,
            int(defaults["EnvironmentSatisfaction"]),
        )
        rel_satisfaction = st.slider(
            "Relationship Satisfaction (1=Low, 4=High)",
            1,
            4,
            int(defaults["RelationshipSatisfaction"]),
        )
        job_involvement = st.slider(
            "Job Involvement (1=Low, 4=High)", 1, 4, int(defaults["JobInvolvement"])
        )
        work_life_balance = st.slider(
            "Work-Life Balance (1=Poor, 4=Best)", 1, 4, int(defaults["WorkLifeBalance"])
        )
        performance_rating = st.selectbox(
            "Performance Rating", options=[3, 4], index=0 if defaults["PerformanceRating"] == 3 else 1
        )

    return {
        "Age": age,
        "BusinessTravel": business_travel,
        "DailyRate": int(daily_rate),
        "Department": department,
        "DistanceFromHome": distance_from_home,
        "Education": education,
        "EducationField": education_field,
        "EnvironmentSatisfaction": env_satisfaction,
        "Gender": gender,
        "HourlyRate": hourly_rate,
        "JobInvolvement": job_involvement,
        "JobLevel": job_level,
        "JobRole": job_role,
        "JobSatisfaction": job_satisfaction,
        "MaritalStatus": marital_status,
        "MonthlyIncome": int(monthly_income),
        "MonthlyRate": int(monthly_rate),
        "NumCompaniesWorked": num_companies_worked,
        "OverTime": overtime,
        "PercentSalaryHike": percent_salary_hike,
        "PerformanceRating": performance_rating,
        "RelationshipSatisfaction": rel_satisfaction,
        "StockOptionLevel": stock_option_level,
        "TotalWorkingYears": total_working_years,
        "TrainingTimesLastYear": training_times,
        "WorkLifeBalance": work_life_balance,
        "YearsAtCompany": years_at_company,
        "YearsInCurrentRole": years_in_current_role,
        "YearsSinceLastPromotion": years_since_promotion,
        "YearsWithCurrManager": years_with_curr_manager,
    }


def _render_retention_actions(profile: dict[str, Any], top_factors: list[dict[str, Any]]) -> None:
    """Display actionable HR interventions aligned with top risk drivers."""
    risk_features = {f["feature"] for f in top_factors if f["direction"] == "Risk"}
    actions: list[str] = []

    if profile["OverTime"] == "Yes" or "OverTime" in risk_features or "OvertimeLowSatisfaction" in risk_features:
        actions.append("Rebalance workload or rotate off mandatory overtime to mitigate burnout risk.")
    if profile["StockOptionLevel"] == 0 or "StockOptionLevel" in risk_features:
        actions.append("Evaluate retention equity grant or deferred bonus eligibility.")
    if profile["JobSatisfaction"] <= 2 or profile["EnvironmentSatisfaction"] <= 2 or "AvgSatisfactionScore" in risk_features:
        actions.append("Schedule a structured stay-interview to diagnose role or team environment friction.")
    if profile["MonthlyIncome"] < 4000 or "IncomePerYearExperience" in risk_features or "IncomeToJobLevelRatio" in risk_features:
        actions.append("Benchmark compensation band against peer market quartiles before next cycle.")
    if profile["YearsSinceLastPromotion"] >= 3 or "PromotionStagnationRatio" in risk_features:
        actions.append("Co-create a 6-month skill growth and promotion readiness roadmap.")

    if not actions:
        actions.append("Maintain regular career check-ins and recognition; no acute attrition flags triggered.")

    st.subheader("Recommended HR Retention Actions")
    for item in actions:
        st.markdown(f"- {item}")


def main() -> None:
    """Render the complete Streamlit application."""
    st.set_page_config(
        page_title="Employee Attrition Risk Intelligence",
        page_icon="📊",
        layout="wide",
    )

    try:
        predictor = load_predictor()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    meta = predictor.metadata
    test_metrics = meta.get("test_metrics_at_operating_threshold", {})
    dataset_meta = meta.get("dataset", {})

    st.title("Employee Attrition Risk Intelligence")
    st.caption(
        "Explainable ML risk scoring built on a leak-free scikit-learn pipeline with "
        "30-feature schema validation and additive SHAP feature attribution."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Selected Model", str(meta.get("selected_model", "Pipeline")))
    k2.metric("Test ROC-AUC", f"{test_metrics.get('roc_auc', 0.0):.3f}")
    k3.metric("Test PR-AUC", f"{test_metrics.get('pr_auc', 0.0):.3f}")
    k4.metric(
        "Operating Threshold",
        f"{predictor.operating_threshold:.2f}",
        help=f"Dataset: {dataset_meta.get('total_rows', 1470)} rows",
    )

    profile = _render_sidebar_inputs()
    result = predictor.predict_one(profile, top_n=7)

    tab_risk, tab_sim, tab_batch, tab_model = st.tabs(
        [
            "Individual Risk & SHAP",
            "What-If Retention Simulator",
            "Batch CSV Scoring",
            "Model Card & Insights",
        ]
    )

    with tab_risk:
        risk_pct = result["attrition_risk_percent"]
        tier = result["risk_tier"]
        decision = result["predicted_attrition"]

        if tier == "HIGH":
            st.error(
                f"HIGH RISK — {risk_pct:.1f}% predicted attrition probability "
                f"(Decision: Flagged for Outreach at threshold {result['operating_threshold']:.2f})"
            )
        elif tier == "MODERATE":
            st.warning(
                f"MODERATE RISK — {risk_pct:.1f}% predicted attrition probability "
                f"(Model Flag: {decision} at threshold {result['operating_threshold']:.2f})"
            )
        else:
            st.success(
                f"LOW RISK — {risk_pct:.1f}% predicted attrition probability "
                f"(Model Flag: {decision} at threshold {result['operating_threshold']:.2f})"
            )

        st.progress(min(max(int(round(risk_pct)), 0), 100))

        col_left, col_right = st.columns([1, 1.25])
        with col_left:
            st.subheader("Top 7 SHAP Drivers")
            for factor in result["top_factors"]:
                color = "red" if factor["direction"] == "Risk" else "green"
                st.markdown(
                    f"**{factor['feature']}** = `{factor['value']}` "
                    f"→ :{color}[{factor['direction']} ({factor['shap_value']:+.3f})]"
                )
            st.divider()
            _render_retention_actions(profile, result["top_factors"])

        with col_right:
            st.subheader("SHAP Local Waterfall Explanation")
            fig, _ = plt.subplots(figsize=(8, 5.2))
            shap.plots.waterfall(result["explanation"], max_display=10, show=False)
            st.pyplot(plt.gcf(), use_container_width=True)
            plt.close(fig)

    with tab_sim:
        st.subheader("Interactive What-If Retention Simulator")
        st.markdown(
            "Test how targeted HR interventions affect this employee's predicted attrition risk."
        )
        s1, s2, s3, s4 = st.columns(4)
        sim_overtime = s1.selectbox(
            "Simulated Overtime",
            options=["No", "Yes"],
            index=0 if profile["OverTime"] == "No" else 1,
        )
        sim_hike_pct = s2.slider("Salary Adjustment (%)", -10, 40, 10, step=5)
        sim_stock = s3.slider("Simulated Stock Option Level", 0, 3, int(profile["StockOptionLevel"]))
        sim_wlb = s4.slider("Simulated Work-Life Balance", 1, 4, int(profile["WorkLifeBalance"]))
        sim_sat = st.slider("Simulated Job Satisfaction", 1, 4, int(profile["JobSatisfaction"]))

        sim_profile = {
            **profile,
            "OverTime": sim_overtime,
            "MonthlyIncome": int(round(profile["MonthlyIncome"] * (1.0 + sim_hike_pct / 100.0))),
            "StockOptionLevel": sim_stock,
            "WorkLifeBalance": sim_wlb,
            "JobSatisfaction": sim_sat,
        }
        sim_result = predictor.predict_one(sim_profile, top_n=5)

        b_pct = result["attrition_risk_percent"]
        a_pct = sim_result["attrition_risk_percent"]
        delta_pct = round(a_pct - b_pct, 2)

        m1, m2, m3 = st.columns(3)
        m1.metric("Current Risk", f"{b_pct:.1f}%", delta=result["risk_tier"], delta_color="off")
        m2.metric(
            "Simulated Risk",
            f"{a_pct:.1f}%",
            delta=f"{delta_pct:+.1f} pp",
            delta_color="inverse",
        )
        m3.metric("Simulated Income", f"${sim_profile['MonthlyIncome']:,}/mo")

    with tab_batch:
        st.subheader("Batch Employee CSV Scoring")
        sample_df = pd.DataFrame(list(PRESETS.values()))
        st.download_button(
            label="Download Sample 30-Feature CSV Template",
            data=sample_df.to_csv(index=False).encode("utf-8"),
            file_name="employee_batch_template.csv",
            mime="text/csv",
        )
        uploaded = st.file_uploader("Upload Employee CSV", type=["csv"])
        if uploaded is not None:
            try:
                batch_df = pd.read_csv(uploaded)
                scored = predictor.predict_batch(batch_df)
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Employees Scored", len(scored))
                c2.metric("High Risk", int((scored["risk_tier"] == "HIGH").sum()))
                c3.metric("Moderate Risk", int((scored["risk_tier"] == "MODERATE").sum()))
                c4.metric("Mean Risk %", f"{scored['attrition_risk_percent'].mean():.1f}%")

                st.dataframe(scored, use_container_width=True)
                st.download_button(
                    label="Download Scored Predictions CSV",
                    data=scored.to_csv(index=False).encode("utf-8"),
                    file_name="scored_attrition_predictions.csv",
                    mime="text/csv",
                )
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not score uploaded CSV: {exc}")

    with tab_model:
        st.subheader("Cross-Validated Candidate Model Benchmark")
        cv_rows = meta.get("cv_benchmark", [])
        if cv_rows:
            st.dataframe(pd.DataFrame(cv_rows), use_container_width=True)

        assets_dir: Path = PROJECT_ROOT / "docs" / "assets"
        chart_files = [
            ("Model Comparison (5-Fold Stratified CV)", assets_dir / "model_comparison.png"),
            ("Held-Out Test Evaluation", assets_dir / "model_evaluation.png"),
            ("SHAP Global Importance", assets_dir / "shap_importance.png"),
            ("SHAP Beeswarm Directionality", assets_dir / "shap_beeswarm.png"),
            ("Exploratory Data Analysis", assets_dir / "eda_overview.png"),
        ]
        for title, img_path in chart_files:
            if img_path.exists():
                st.markdown(f"#### {title}")
                st.image(str(img_path), use_container_width=True)
