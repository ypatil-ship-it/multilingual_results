import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(layout="wide", page_title="ASR Model Evaluation Dashboard")
st.title("🎙️ Multi-Model ASR Evaluation Dashboard")

# Load consolidated data
@st.cache_data
def load_data():
    return pd.read_csv("training/master_model_evals.csv")

df = load_data()

# --- 1. STRICT PRE-FILTER ---
# Drop any rows where samples are 0. This ensures they never appear in any filter.
valid_df = df[df['samples'] > 0].copy()

# --- 2. INITIALIZE SESSION STATE ---
# We use session state to track choices so the filters can "talk" to each other
if 'lang_choice' not in st.session_state:
    st.session_state.lang_choice = "Overall (All Languages)"
if 'ds_choice' not in st.session_state:
    st.session_state.ds_choice = "Overall (All Datasets)"

# --- 3. DYNAMIC BIDIRECTIONAL LOGIC ---
# Calculate available Languages based on the currently selected Dataset
if st.session_state.ds_choice != "Overall (All Datasets)":
    # Filter valid_df by the selected dataset, then find unique languages
    available_langs = valid_df[valid_df['data_source'] == st.session_state.ds_choice]['lang'].unique().tolist()
else:
    available_langs = valid_df['lang'].unique().tolist()

# Calculate available Datasets based on the currently selected Language
if st.session_state.lang_choice != "Overall (All Languages)":
    # Filter valid_df by the selected language, then find unique datasets
    available_ds = valid_df[valid_df['lang'] == st.session_state.lang_choice]['data_source'].unique().tolist()
else:
    available_ds = valid_df['data_source'].unique().tolist()

# Construct the final option lists
lang_options = ["Overall (All Languages)"] + available_langs
ds_options = ["Overall (All Datasets)"] + available_ds

# Safety check: If a previous selection is no longer valid, reset it to Overall
if st.session_state.lang_choice not in lang_options:
    st.session_state.lang_choice = "Overall (All Languages)"
if st.session_state.ds_choice not in ds_options:
    st.session_state.ds_choice = "Overall (All Datasets)"

# --- 4. SIDEBAR UI ---
st.sidebar.header("Filter Visualizations")

# By assigning a 'key', Streamlit automatically updates session_state when clicked
st.sidebar.selectbox("Select Language", options=lang_options, key="lang_choice")
st.sidebar.selectbox("Select Dataset", options=ds_options, key="ds_choice")

# Highly recommended: A reset button. When filters heavily restrict each other, 
# users can get locked out of options without an easy way to clear both.
if st.sidebar.button("Reset Filters"):
    st.session_state.lang_choice = "Overall (All Languages)"
    st.session_state.ds_choice = "Overall (All Datasets)"
    st.rerun()

# --- 5. APPLY FINAL FILTERS TO DATA ---
filtered_df = valid_df.copy()

if st.session_state.lang_choice != "Overall (All Languages)":
    filtered_df = filtered_df[filtered_df['lang'] == st.session_state.lang_choice]

if st.session_state.ds_choice != "Overall (All Datasets)":
    filtered_df = filtered_df[filtered_df['data_source'] == st.session_state.ds_choice]

# Group by model to get averages across the filtered scope
# --- Calculate Sample-Weighted Averages ---
# 1. First, multiply the error rates by the number of samples to get the "total errors" 
filtered_df['weighted_wer_sum'] = filtered_df['avg_row_wer'] * filtered_df['samples']
filtered_df['weighted_cer_sum'] = filtered_df['avg_row_cer'] * filtered_df['samples']

# 2. Group by the model and sum up the samples and the errors
summary_df = filtered_df.groupby('model').agg(
    total_wer_sum=('weighted_wer_sum', 'sum'),
    total_cer_sum=('weighted_cer_sum', 'sum'),
    total_samples=('samples', 'sum')
).reset_index()

# 3. Divide the total summed errors by the total samples to get the true weighted average
summary_df['avg_wer'] = summary_df['total_wer_sum'] / summary_df['total_samples']
summary_df['avg_cer'] = summary_df['total_cer_sum'] / summary_df['total_samples']

# (Optional) Drop the calculation columns to keep the dataframe clean
summary_df = summary_df.drop(columns=['total_wer_sum', 'total_cer_sum'])

# --- 6. DASHBOARD DISPLAY ---
# Key Metrics Row
col1, col2, col3 = st.columns(3)
col1.metric("Active Language Filter", str(st.session_state.lang_choice))
col2.metric("Active Dataset Filter", str(st.session_state.ds_choice))
col3.metric("Total Evaluation Samples", f"{int(summary_df['total_samples'].sum()):,}")

st.markdown("---")

# Visualizations Side-by-Side
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.subheader("Average WER Comparison (%)")
    fig_wer = px.bar(
        summary_df, x='model', y='avg_wer', 
        color='model', text_auto='.2%',
        labels={'avg_wer': 'Word Error Rate (WER)', 'model': 'Model Architecture'}
    )
    fig_wer.update_layout(yaxis_tickformat='.1%')
    st.plotly_chart(fig_wer, use_container_width=True)

with chart_col2:
    st.subheader("Average CER Comparison (%)")
    fig_cer = px.bar(
        summary_df, x='model', y='avg_cer', 
        color='model', text_auto='.2%',
        labels={'avg_cer': 'Character Error Rate (CER)', 'model': 'Model Architecture'}
    )
    fig_cer.update_layout(yaxis_tickformat='.1%')
    st.plotly_chart(fig_cer, use_container_width=True)

# Data Table Inspection
st.subheader("Aggregated Data View")
st.dataframe(summary_df.style.format({'avg_wer': '{:.2%}', 'avg_cer': '{:.2%}', 'total_samples': '{:,}'}))
