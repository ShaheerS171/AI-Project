import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


class ChurnPredictionApp:

    def __init__(self, model_path="best_churn_model.pkl"):
        self.model_path = model_path
        self.model = None

    def load_model(self):
        try:
            self.model = joblib.load(self.model_path)
            return True
        except FileNotFoundError:
            st.error(
                f"Could not find {self.model_path}. "
            )
        except Exception as error:
            st.error(f"The model could not be loaded: {error}")
        return False

    @staticmethod
    def get_customer_input():

        st.subheader("Customer information")

        with st.form("customer_details"):
            left, right = st.columns(2)

            with left:
                gender = st.selectbox("Gender", ["Male", "Female"])
                senior_citizen = st.selectbox(
                    "Senior citizen", [0, 1],
                    format_func=lambda value: "Yes" if value == 1 else "No"
                )
                partner = st.selectbox("Has a partner?", ["Yes", "No"])
                dependents = st.selectbox("Has dependents?", ["Yes", "No"])
                tenure = st.number_input(
                    "Tenure (months)", min_value=0, max_value=72, value=12
                )
                phone_service = st.selectbox("Phone service", ["Yes", "No"])
                multiple_lines = st.selectbox(
                    "Multiple lines",
                    ["No", "Yes", "No phone service"]
                )
                internet_service = st.selectbox(
                    "Internet service", ["DSL", "Fiber optic", "No"]
                )
                online_security = st.selectbox(
                    "Online security", ["Yes", "No", "No internet service"]
                )
                online_backup = st.selectbox(
                    "Online backup", ["Yes", "No", "No internet service"]
                )

            with right:
                device_protection = st.selectbox(
                    "Device protection", ["Yes", "No", "No internet service"]
                )
                tech_support = st.selectbox(
                    "Tech support", ["Yes", "No", "No internet service"]
                )
                streaming_tv = st.selectbox(
                    "Streaming TV", ["Yes", "No", "No internet service"]
                )
                streaming_movies = st.selectbox(
                    "Streaming movies", ["Yes", "No", "No internet service"]
                )
                contract = st.selectbox(
                    "Contract", ["Month-to-month", "One year", "Two year"]
                )
                paperless_billing = st.selectbox(
                    "Paperless billing", ["Yes", "No"]
                )
                payment_method = st.selectbox(
                    "Payment method",
                    [
                        "Electronic check",
                        "Mailed check",
                        "Bank transfer (automatic)",
                        "Credit card (automatic)"
                    ]
                )
                monthly_charges = st.number_input(
                    "Monthly charges ($)",
                    min_value=0.0,
                    max_value=1000.0,
                    value=70.0,
                    step=1.0
                )
                estimated_total = monthly_charges * tenure
                total_charges = st.number_input(
                    "Total charges ($)",
                    min_value=0.0,
                    max_value=100000.0,
                    value=float(round(estimated_total, 2)),
                    step=10.0,
                    help="Enter the customer's actual accumulated charges."
                )

            submitted = st.form_submit_button(
                "Predict churn", use_container_width=True
            )

        if not submitted:
            return None

        # Keep the column names and data types consistent with model training.
        customer = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": int(senior_citizen),
            "Partner": partner,
            "Dependents": dependents,
            "tenure": int(tenure),
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": float(monthly_charges),
            "TotalCharges": float(total_charges)
        }])

        return customer

    def predict(self, customer):
        prediction = int(self.model.predict(customer)[0])

        probability = None
        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(customer)[0]
            classes = list(self.model.classes_)
            if 1 in classes:
                probability = float(probabilities[classes.index(1)])

        return prediction, probability

    @staticmethod
    def show_probability_chart(probability):
        fig, ax = plt.subplots(figsize=(7, 2.8))

        ax.barh(
            ["Churn probability"],
            [probability * 100],
            height=0.45,
            label="Churn"
        )
        ax.barh(
            ["Churn probability"],
            [(1 - probability) * 100],
            left=[probability * 100],
            height=0.45,
            label="No churn"
        )

        ax.set_xlim(0, 100)
        ax.set_xlabel("Probability (%)")
        ax.set_title("Prediction probability")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.55), ncol=2)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(left=False)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    @staticmethod
    def show_customer_chart(customer):
        """Show a small chart of the customer's contract and billing details."""
        values = {
            "Tenure (months)": float(customer.loc[0, "tenure"]),
            "Monthly charges ($)": float(customer.loc[0, "MonthlyCharges"]),
            "Total charges ($)": float(customer.loc[0, "TotalCharges"])
        }

        fig, ax = plt.subplots(figsize=(7, 3.2))
        bars = ax.bar(values.keys(), values.values())
        ax.set_title("Customer account overview")
        ax.set_ylabel("Value")
        ax.tick_params(axis="x", rotation=10)
        ax.spines[["top", "right"]].set_visible(False)

        for bar, value in zip(bars, values.values()):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:,.1f}",
                ha="center",
                va="bottom"
            )

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    def show_result(self, customer):
        prediction, probability = self.predict(customer)

        st.divider()
        st.header("Prediction result")

        result_col, probability_col = st.columns(2)

        with result_col:
            if prediction == 1:
                st.error("This customer is predicted to leave.")
                st.metric("Prediction", "Churn")
            else:
                st.success("This customer is predicted to stay.")
                st.metric("Prediction", "No churn")

        with probability_col:
            if probability is not None:
                st.metric("Churn probability", f"{probability:.1%}")
                if probability >= 0.65:
                    st.warning("Higher estimated churn risk")
                elif probability >= 0.35:
                    st.info("Moderate estimated churn risk")
                else:
                    st.success("Lower estimated churn risk")
            else:
                st.info("This model does not provide probability estimates.")

        if probability is not None:
            st.subheader("Prediction chart")
            self.show_probability_chart(probability)

        st.subheader("Customer account overview")
        self.show_customer_chart(customer)

        with st.expander("View submitted customer details"):
            st.dataframe(customer, use_container_width=True)

    def run(self):
        st.set_page_config(
            page_title="Customer Churn Prediction",
            page_icon="📊",
            layout="wide"
        )

        st.title("Customer Churn Prediction")
        st.write(
            "Enter a customer's account and service details to estimate "
            "whether they are likely to leave the company."
        )

        if not self.load_model():
            st.stop()

        st.caption("Model: saved XGBoost classification pipeline")
        customer = self.get_customer_input()

        if customer is not None:
            try:
                self.show_result(customer)
            except Exception as error:
                st.error(f"Prediction could not be completed: {error}")
                st.write(
                    "Check that the input columns and category values match "
                    "the data used when the model was trained."
                )


if __name__ == "__main__":
    app = ChurnPredictionApp()
    app.run()
