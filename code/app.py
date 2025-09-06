import streamlit as st
import pandas as pd
import joblib
import shap
import numpy as np
import streamlit.components.v1 as components
from streamlit_option_menu import option_menu
import hashlib

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Transparent Commission & Fair Pricing Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- AUTHENTICATION SETTINGS ---
USERS = {"artisan": "pass123"}
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = None

# --- A dictionary for category-specific commission rates ---
COMMISSION_RATES = {
    'Terracotta Lamp': 0.12, 'Wooden Sculpture': 0.15, 'Hand-woven Rug': 0.10, 
    'Pottery': 0.13, 'Clay Vase': 0.14, 'Silver Jewelry': 0.18, 
    'Leather Bag': 0.16, 'Embroidery Artwork': 0.11, 'Brass Idol': 0.15, 
    'Block Print Fabric': 0.08, 'Ceramic Mug': 0.14, 'Glass Painting': 0.17,
    'Hand-painted Saree': 0.12, 'Jute Bag': 0.10, 'Stone Carving': 0.19,
}

@st.cache_data
def load_data():
    try:
        df = pd.read_csv('best_sales_data.csv')
        df['demand_to_cost_ratio'] = df['demand_index'] / df['material_cost']
        category_avg_prices = df.groupby('product_category')['sale_price'].transform('mean')
        df['category_avg_price'] = category_avg_prices
        return df

    except Exception as e:
        st.error(f"Error loading data from CSV: {e}")
        st.stop()

@st.cache_resource
def load_model():
    model_pipeline = joblib.load('pricing_model_best.pkl')
    return model_pipeline

def suggest_price_ml(category, material, demand_index, material_cost, artisan_experience_level, category_avg_price):
    input_df = pd.DataFrame([[category, material, demand_index, material_cost, artisan_experience_level, 0, category_avg_price]],
                            columns=['product_category', 'material', 'demand_index', 'material_cost', 
                                     'artisan_experience_level', 'demand_to_cost_ratio', 'category_avg_price'])
    prediction = model_pipeline.predict(input_df)[0]
    return prediction, input_df

# --- HELPER FUNCTIONS FOR AUTHENTICATION ---
def make_hashes(password):
    return hashlib.sha256(str.encode(password)).hexdigest()

def check_hashes(password, hashed_text):
    if isinstance(hashed_text, pd.Series):
        hashed_text = hashed_text.iloc[0]
    if make_hashes(password) == hashed_text:
        return True
    return False

def add_user(email, password):
    user_df = pd.DataFrame({'email': [email], 'password': [make_hashes(password)]})
    user_df.to_csv('users.csv', mode='a', header=not pd.io.common.file_exists('users.csv'), index=False)

# FIX: Moved logout function to global scope
def logout():
    st.session_state.logged_in = False
    st.session_state.username = None
    st.rerun()

# --- LOGIN & SIGNUP PAGES ---
def login_page():
    st.title("Login")
    email = st.text_input("Email")
    password = st.text_input("Password", type="password")
    
    if st.button("Login"):
        try:
            users_df = pd.read_csv('users.csv')
            users_df = users_df.set_index('email')
            if email in users_df.index:
                hashed_pass = users_df.loc[email, 'password']
                if check_hashes(password, hashed_pass):
                    st.session_state.logged_in = True
                    st.session_state.username = email
                    st.success("Logged in successfully!")
                    st.rerun()
                else:
                    st.error("Invalid email or password")
            else:
                st.error("Invalid email or password")
        except FileNotFoundError:
            st.error("No users found. Please sign up first.")

def signup_page():
    st.title("Create an Account")
    new_email = st.text_input("Email")
    new_password = st.text_input("Password", type="password")
    
    if st.button("Create Account"):
        if new_email and new_password:
            add_user(new_email, new_password)
            st.success("Account created successfully! Please login.")
        else:
            st.warning("Please enter both email and password.")

# --- MAIN APP LOGIC ---
if not st.session_state.logged_in:
    menu = option_menu(
        menu_title=None,
        options=["Login", "Signup"],
        icons=["box-arrow-in-right", "person-plus"],
        menu_icon="cast",
        default_index=0,
        orientation="horizontal",
    )
    if menu == "Login":
        login_page()
    elif menu == "Signup":
        signup_page()
else:
    df = load_data()
    model_pipeline = load_model()
    
    with st.sidebar:
        st.header(f"Welcome, {st.session_state.username}!")
        selected = option_menu(
            menu_title=None,
            options=["Dashboard", "Pricing Tool"],
            icons=["house", "currency-rupee"],
            menu_icon="cast",
            default_index=0,
            styles={
                "container": {"padding": "0!important"},
                "icon": {"color": "orange", "font-size": "25px"}, 
                "nav-link": {"font-size": "16px", "text-align": "left", "margin":"0px"},
                "nav-link-selected": {"background-color": "#02ab21"},
            }
        )
        st.markdown("---")
        if st.button("Logout"):
            logout()
        st.info("This app helps artisans determine fair pricing for their products.")

    if selected == "Dashboard":
        st.title("Artisan Sales Dashboard")
        st.markdown("A quick overview of sales and artisan performance.")

        st.header('Key Metrics')
        total_sales = df['sale_price'].sum()
        total_commission = df['commission_amount'].sum()
        total_earnings = df['net_earnings'].sum()
        col1, col2, col3 = st.columns(3)
        with col1: st.metric(label="Total Sales", value=f"₹{total_sales:,.2f}")
        with col2: st.metric(label="Total Platform Commission", value=f"₹{total_commission:,.2f}")
        with col3: st.metric(label="Total Artisan Earnings", value=f"₹{total_earnings:,.2f}")

        st.header('Artisan Performance')
        artisan_summary = df.groupby('artisan_id').agg(
            total_sales=('sale_price', 'sum'),
            total_earnings=('net_earnings', 'sum'),
            avg_commission_rate=('platform_commission_rate', 'mean')
        ).sort_values(by='total_earnings', ascending=False)
        st.dataframe(artisan_summary.style.format({
            'total_sales': "₹{:.2f}",
            'total_earnings': "₹{:.2f}",
            'avg_commission_rate': "{:.2%}"
        }))

        with st.expander("View Raw Data"):
            st.markdown("---")
            st.header("All Sales Data")
            st.dataframe(df)

    if selected == "Pricing Tool":
        st.title("ML-Powered Pricing Assistant")
        st.markdown("Enter product details below to get a suggested price and fairness analysis.")
        
        with st.form("input_form"):
            st.subheader("Product Details")
            col_left, col_right = st.columns(2)
            with col_left:
                product_categories = sorted(df['product_category'].unique())
                selected_category = st.selectbox('Select Product Category', product_categories)
                selected_material = st.selectbox('Select Material', sorted(df['material'].unique()))
                demand_index_input = st.slider('Demand Index (1-10)', min_value=1.0, max_value=10.0, value=5.0, step=0.1)
            with col_right:
                material_cost_input = st.number_input('Material Cost (₹)', min_value=10, value=100)
                hourly_wage_input = st.number_input('Your Hourly Wage (₹)', min_value=10, value=50)
                estimated_hours_input = st.number_input('Estimated Hours to Make', min_value=1, value=5)
                artisan_experience_input = st.slider('Artisan Experience Level (1-5)', min_value=1.0, max_value=5.0, value=3.0, step=0.1)
            submitted_details = st.form_submit_button("Get ML-Powered Price")

        if submitted_details:
            category_avg_price_val = df[df['product_category'] == selected_category]['sale_price'].mean()
            suggested_price_val, input_df = suggest_price_ml(
                selected_category, selected_material, demand_index_input, material_cost_input, 
                artisan_experience_input, category_avg_price_val
            )
            st.session_state.suggested_price = suggested_price_val
            st.session_state.input_df = input_df
            st.session_state.material_cost = material_cost_input
            st.session_state.hourly_wage = hourly_wage_input
            st.session_state.estimated_hours = estimated_hours_input
            st.session_state.selected_category = selected_category
            st.session_state.submitted = True

        if st.session_state.get('submitted'):
            st.markdown("---")
            st.subheader("Negotiate Price")
            final_price = st.slider(
                'Adjust the Final Price (₹)',
                min_value=float(st.session_state.suggested_price * 0.5),
                max_value=float(st.session_state.suggested_price * 1.5),
                value=st.session_state.suggested_price,
                step=10.0,
                format="₹%.2f"
            )
            
            commission_rate = COMMISSION_RATES.get(st.session_state.selected_category, 0.15)
            commission_percentage = commission_rate * 100
            commission_amount = final_price * commission_rate
            net_earnings = final_price - commission_amount
            labor_cost = st.session_state.estimated_hours * st.session_state.hourly_wage
            total_cost = st.session_state.material_cost + labor_cost
            fairness_index = net_earnings / total_cost if total_cost > 0 else 0
            
            st.success(f"Final Price Selected: **₹{final_price:,.2f}**")
            
            st.markdown("---")
            st.subheader("Earnings Breakdown")
            colA, colB, colC = st.columns(3)
            with colA: st.metric(label="Final Price", value=f"₹{final_price:,.2f}")
            with colB: st.metric(label=f"Platform Commission ({commission_percentage:.1f}%)", value=f"₹{commission_amount:,.2f}")
            with colC: st.metric(label="Your Net Earnings", value=f"₹{net_earnings:,.2f}")

            st.header("Transparent Fairness Index")
            st.info(f"**Material Cost:** ₹{st.session_state.material_cost:,.2f} + **Labor Cost:** ₹{labor_cost:,.2f} ({st.session_state.estimated_hours} hrs)")
            st.metric(label="Fairness Index", value=f"{fairness_index:.2f}", delta="Fair" if fairness_index >= 1.0 else "Unfair")
            if fairness_index >= 1.2: st.success("This price seems very fair and profitable!")
            elif fairness_index >= 1.0: st.success("This price seems fair and covers your costs.")
            elif fairness_index > 0.8: st.warning("This price is slightly low, consider adjusting.")
            else: st.error("This price is likely unfair and doesn't cover your costs.")

            st.header("Why this price was suggested?")
            st.markdown("This plot shows which factors influenced the suggested price and by how much.")

            preprocessor = model_pipeline.named_steps['preprocessor']
            regressor = model_pipeline.named_steps['regressor']
            transformed_input = preprocessor.transform(st.session_state.input_df).toarray()
            explainer = shap.TreeExplainer(regressor)
            shap_values = explainer.shap_values(transformed_input)
            ohe_feature_names = preprocessor.named_transformers_['cat'].get_feature_names_out(st.session_state.input_df.columns[:2])
            num_feature_names = ['demand_index', 'material_cost', 'artisan_experience_level', 'demand_to_cost_ratio', 'category_avg_price']
            all_feature_names = list(ohe_feature_names) + num_feature_names
            
            def st_shap(plot, height=None):
                shap_html = f"<head>{shap.getjs()}</head><body>{plot.html()}</body>"
                components.html(shap_html, height=height)
            
            st_shap(shap.force_plot(
                base_value=explainer.expected_value, shap_values=shap_values[0], features=transformed_input[0], feature_names=all_feature_names
            ), height=300)

            st.markdown("---")
            st.subheader("Feedback on Price")
            feedback_price = st.number_input('Enter Final Sale Price (for feedback loop)', min_value=1.0)
            feedback_button = st.button('Submit Feedback')

            if feedback_button:
                feedback_data = {
                    'username': st.session_state.username,
                    'product_category': st.session_state.selected_category,
                    'suggested_price': st.session_state.suggested_price,
                    'final_price': feedback_price,
                    'timestamp': pd.Timestamp.now()
                }
                
                try:
                    feedback_df = pd.DataFrame([feedback_data])
                    feedback_df.to_csv('feedback.csv', mode='a', header=not pd.io.common.file_exists('feedback.csv'), index=False)
                    st.success("Feedback submitted successfully! Thank you.")
                except Exception as e:
                    st.error(f"Error saving feedback: {e}")