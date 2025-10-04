import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from prophet import Prophet
from prophet.plot import plot_plotly, plot_components_plotly
import io

# Page configuration
st.set_page_config(
    page_title="NHI Healthcare Cost Forecast",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Title and description
st.markdown('<div class="main-header">🏥 NHI Healthcare Cost Forecasting Dashboard</div>', unsafe_allow_html=True)
st.write("Forecasting South Africa's National Health Insurance implementation costs through 2045")

# Sidebar for user inputs
st.sidebar.header("📊 Model Configuration")

# Load and prepare data
@st.cache_data
def load_data():
    # Your dataset loading code here
    df = pd.read_csv('public-health-expenditure-share-gdp.csv')
    return df

@st.cache_data
def prepare_sa_data(df):
    sa_data = df[df['Entity'] == 'South Africa'][['Year', 'public_health_expenditure_pc_gdp']].copy()
    sa_data = sa_data.rename(columns={'Year': 'ds', 'public_health_expenditure_pc_gdp': 'y'})
    sa_data['ds'] = pd.to_datetime(sa_data['ds'], format='%Y')
    return sa_data

@st.cache_resource
def train_prophet_model(sa_data, changepoint_scale=0.05):
    model = Prophet(
        yearly_seasonality=True,
        changepoint_prior_scale=changepoint_scale,
        seasonality_prior_scale=10.0
    )
    model.fit(sa_data)
    return model

def create_scenario_forecasts(model, sa_data, gdp_growth_rate):
    # Create future dataframe
    future = model.make_future_dataframe(periods=26, freq='Y')
    
    # Generate base forecast
    forecast = model.predict(future)
    
    # Add monetary projections based on GDP assumptions
    base_gdp_2024 = 450  # Base GDP in billions USD (adjust based on research)
    
    monetary_forecast = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
    monetary_forecast['year'] = monetary_forecast['ds'].dt.year
    
    # Calculate projected GDP
    monetary_forecast['projected_gdp'] = base_gdp_2024 * (1 + gdp_growth_rate/100) ** (monetary_forecast['year'] - 2024)
    
    # Calculate health expenditure in monetary terms
    monetary_forecast['health_expenditure_billions'] = (
        monetary_forecast['yhat'] / 100 * monetary_forecast['projected_gdp']
    )
    monetary_forecast['health_expenditure_lower'] = (
        monetary_forecast['yhat_lower'] / 100 * monetary_forecast['projected_gdp']
    )
    monetary_forecast['health_expenditure_upper'] = (
        monetary_forecast['yhat_upper'] / 100 * monetary_forecast['projected_gdp']
    )
    
    return forecast, monetary_forecast

# Main application
def main():
    # Load data
    df = load_data()
    sa_data = prepare_sa_data(df)
    
    # Sidebar controls
    st.sidebar.subheader("Model Parameters")
    changepoint_scale = st.sidebar.slider(
        "Trend Flexibility", 
        min_value=0.001, 
        max_value=0.5, 
        value=0.05,
        help="Higher values make the trend more flexible"
    )
    
    gdp_growth_rate = st.sidebar.slider(
        "Annual GDP Growth Rate (%)", 
        min_value=1.0, 
        max_value=5.0, 
        value=2.5,
        step=0.1,
        help="Assumed annual GDP growth for monetary projections"
    )
    
    forecast_years = st.sidebar.slider(
        "Forecast Years", 
        min_value=10, 
        max_value=30, 
        value=20
    )
    
    # Train model
    with st.spinner('Training forecasting model...'):
        model = train_prophet_model(sa_data, changepoint_scale)
    
    # Generate forecasts
    future = model.make_future_dataframe(periods=forecast_years, freq='Y')
    forecast, monetary_forecast = create_scenario_forecasts(model, sa_data, gdp_growth_rate)
    
    # Dashboard layout
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        current_expenditure = sa_data['y'].iloc[-1]
        st.metric(
            "Current Health Expenditure (% of GDP)", 
            f"{current_expenditure:.2f}%",
            help="Most recent data point"
        )
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        projected_2045 = forecast[forecast['ds'].dt.year == 2045]['yhat'].values[0]
        st.metric(
            "Projected 2045 Expenditure (% of GDP)", 
            f"{projected_2045:.2f}%",
            delta=f"{(projected_2045 - current_expenditure):.2f}%"
        )
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        monetary_2045 = monetary_forecast[monetary_forecast['year'] == 2045]['health_expenditure_billions'].values[0]
        st.metric(
            "Projected 2045 Cost (Billions USD)", 
            f"${monetary_2045:.1f}B",
            help="Based on GDP growth assumptions"
        )
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Visualizations
    st.subheader("📈 NHI Cost Forecast")
    
    tab1, tab2, tab3, tab4 = st.tabs([
        "Forecast Overview", 
        "Monetary Projections", 
        "Trend Components", 
        "Data Analysis"
    ])
    
    with tab1:
        st.plotly_chart(plot_plotly(model, forecast), use_container_width=True)
        
        # Confidence interval explanation
        st.info("""
        **Understanding the Forecast:**
        - **Blue line**: Most likely forecast
        - **Light blue area**: 80% confidence interval
        - **Darker blue area**: 95% confidence interval
        """)
    
    with tab2:
        # Monetary projections chart
        fig_monetary = go.Figure()
        
        fig_monetary.add_trace(go.Scatter(
            x=monetary_forecast['ds'],
            y=monetary_forecast['health_expenditure_billions'],
            mode='lines',
            name='Projected Cost',
            line=dict(color='#FF4B4B', width=3)
        ))
        
        fig_monetary.add_trace(go.Scatter(
            x=monetary_forecast['ds'],
            y=monetary_forecast['health_expenditure_lower'],
            fill=None,
            mode='lines',
            line=dict(color='#FF4B4B', width=1),
            showlegend=False
        ))
        
        fig_monetary.add_trace(go.Scatter(
            x=monetary_forecast['ds'],
            y=monetary_forecast['health_expenditure_upper'],
            fill='tonexty',
            mode='lines',
            line=dict(color='#FF4B4B', width=1),
            name='Confidence Interval'
        ))
        
        fig_monetary.update_layout(
            title='NHI Healthcare Costs - Monetary Projections (Billions USD)',
            xaxis_title='Year',
            yaxis_title='Health Expenditure (Billions USD)',
            hovermode='x unified'
        )
        
        st.plotly_chart(fig_monetary, use_container_width=True)
        
        # Show monetary projection table
        st.subheader("Detailed Monetary Projections")
        display_monetary = monetary_forecast[monetary_forecast['year'] >= 2020][[
            'year', 'projected_gdp', 'health_expenditure_billions'
        ]].copy()
        display_monetary['projected_gdp'] = display_monetary['projected_gdp'].round(1)
        display_monetary['health_expenditure_billions'] = display_monetary['health_expenditure_billions'].round(1)
        display_monetary = display_monetary.rename(columns={
            'year': 'Year',
            'projected_gdp': 'Projected GDP (Billions USD)',
            'health_expenditure_billions': 'Health Expenditure (Billions USD)'
        })
        
        st.dataframe(display_monetary, use_container_width=True)
    
    with tab3:
        st.plotly_chart(plot_components_plotly(model, forecast), use_container_width=True)
    
    with tab4:
        col1, col2 = st.columns(2)
        
        with col1:
            # Historical data
            fig_historical = px.line(
                sa_data, 
                x='ds', 
                y='y',
                title='South Africa Historical Health Expenditure (% of GDP)',
                labels={'ds': 'Year', 'y': 'Health Expenditure (% of GDP)'}
            )
            st.plotly_chart(fig_historical, use_container_width=True)
        
        with col2:
            # Country comparison
            st.subheader("International Comparison")
            compare_countries = st.multiselect(
                "Select countries to compare:",
                options=df['Entity'].unique(),
                default=['South Africa', 'Brazil', 'United Kingdom', 'United States']
            )
            
            if compare_countries:
                compare_data = df[df['Entity'].isin(compare_countries)]
                fig_compare = px.line(
                    compare_data,
                    x='Year',
                    y='public_health_expenditure_pc_gdp',
                    color='Entity',
                    title='Health Expenditure Comparison (% of GDP)'
                )
                st.plotly_chart(fig_compare, use_container_width=True)
    
    # Download section
    st.sidebar.markdown("---")
    st.sidebar.subheader("📥 Export Results")
    
    # Convert forecast to CSV for download
    csv = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].to_csv(index=False)
    st.sidebar.download_button(
        label="Download Forecast CSV",
        data=csv,
        file_name="nhi_health_forecast.csv",
        mime="text/csv"
    )
    
    # Model information
    st.sidebar.markdown("---")
    st.sidebar.subheader("ℹ️ About This Model")
    st.sidebar.info("""
    This dashboard uses Facebook's Prophet
    for time series forecasting of South Africa's
    NHI implementation costs.
    
    **Data Source:** World Bank & Our World in Data
    **Model:** Prophet Time Series
    **Forecast Horizon:** 2024-2045
    """)

if __name__ == "__main__":
    main()