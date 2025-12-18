"""
Cerinte:
1. CERINȚA 1: Încărcare și Filtrare Date
2. CERINȚA 2: Analiza Descriptivă
3. CERINȚA 3: Distribuții Numerice
4. CERINȚA 4: Distribuții Categorice
5. CERINȚA 5: Corelații și Outlieri
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
import warnings

warnings.filterwarnings('ignore')

# Configurare pagină
st.set_page_config(
    page_title="EDA - Analiza Volumelor Mari de Date",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personalizat
st.markdown("""
<style>
    .header-main {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1.5rem;
    }
    .header-section {
        font-size: 1.5rem;
        color: #2c3e50;
        margin-top: 1.5rem;
        margin-bottom: 0.8rem;
        border-bottom: 3px solid #3498db;
        padding-bottom: 0.5rem;
    }
    .metric-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
    }
    .success-message {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 8px;
        border-left: 5px solid #28a745;
    }
    .warning-message {
        background-color: #fff3cd;
        color: #856404;
        padding: 1rem;
        border-radius: 8px;
        border-left: 5px solid #ffc107;
    }
</style>
""", unsafe_allow_html=True)


# ============= UTILITĂȚI GENERALE =============

@st.cache_data(ttl=3600)
def load_csv_data(uploaded_file):
    """Încarcă date din fișier CSV cu caching."""
    try:
        dataset_df = pd.read_csv(uploaded_file)
        return dataset_df, None
    except Exception as error_message:
        return None, str(error_message)


@st.cache_data(ttl=3600)
def load_excel_data(uploaded_file):
    """Încarcă date din fișier Excel cu caching."""
    try:
        dataset_df = pd.read_excel(uploaded_file)
        return dataset_df, None
    except Exception as error_message:
        return None, str(error_message)


def get_numeric_columns(dataset_df):
    """Extrage coloanele numerice din DataFrame."""
    return dataset_df.select_dtypes(include=[np.number]).columns.tolist()


def get_categorical_columns(dataset_df):
    """Extrage coloanele categorice din DataFrame."""
    return dataset_df.select_dtypes(include=['object']).columns.tolist()


# ============= CERINȚA 1: ÎNCĂRCARE ȘI FILTRARE DATE =============

def requirement_1_load_and_filter_data():
    """CERINȚA 1: Încărcare fișier, validare, filtrare cu slidere și multiselect"""
    
    st.markdown('<h1 class="header-main">📂 CERINȚA 1: Încărcare și Filtrare Date</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    ### Funcționalități:
    - ✅ Încărcare CSV sau Excel
    - ✅ Validare fișier
    - ✅ Afișare primele 10 rânduri
    - ✅ Slidere pentru coloane numerice
    - ✅ Multiselect pentru coloane categorice
    - ✅ Afișare count rânduri înainte/după filtrare
    """)
    
    # Secțiunea de încărcare fișier
    st.markdown('<h2 class="header-section">📥 Pasul 1: Încarcă Fișierul</h2>', 
                unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "Selectează fișier CSV sau Excel:",
        type=["csv", "xlsx", "xls"],
        help="Format acceptat: CSV, XLSX"
    )
    
    if uploaded_file is None:
        st.info("⏳ Așteaptă... nu ai selectat niciun fișier")
        return
    
    # Detectare format și încărcare
    file_extension = uploaded_file.name.split('.')[-1].lower()
    
    if file_extension == "csv":
        original_dataset_df, load_error = load_csv_data(uploaded_file)
    else:
        original_dataset_df, load_error = load_excel_data(uploaded_file)
    
    if load_error:
        st.error(f"❌ Eroare la citirea fișierului: {load_error}")
        return
    
    if original_dataset_df is None or original_dataset_df.empty:
        st.error("❌ Fișierul este gol sau invalid")
        return
    
    # Validare și confirmare
    st.success(f"✅ Fișier încărcat cu succes: {uploaded_file.name}")
    
    # Metrici inițiale
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📊 Total Rânduri", f"{len(original_dataset_df):,}")
    with col2:
        st.metric("📋 Total Coloane", len(original_dataset_df.columns))
    with col3:
        memory_usage_mb = original_dataset_df.memory_usage(deep=True).sum() / 1024 / 1024
        st.metric("💾 Memorie", f"{memory_usage_mb:.2f} MB")
    with col4:
        missing_percentage = (original_dataset_df.isnull().sum().sum() / 
                             (len(original_dataset_df) * len(original_dataset_df.columns)) * 100)
        st.metric("⚠️ Valori Lipsă", f"{missing_percentage:.1f}%")
    
    # Afișare primele 10 rânduri
    st.markdown('<h2 class="header-section">👀 Pasul 2: Primele 10 Rânduri</h2>', 
                unsafe_allow_html=True)
    
    n_rows_to_display = st.slider("Număr rânduri de afișat:", 5, 50, 10)
    st.dataframe(original_dataset_df.head(n_rows_to_display), use_container_width=True)
    
    # Secțiunea de filtrare
    st.markdown('<h2 class="header-section">🔍 Pasul 3: Filtrare Date</h2>', 
                unsafe_allow_html=True)
    
    numeric_column_list = get_numeric_columns(original_dataset_df)
    categorical_column_list = get_categorical_columns(original_dataset_df)
    
    filtered_dataset_df = original_dataset_df.copy()
    applied_filters = []
    
    # Slidere pentru coloane numerice
    if numeric_column_list:
        st.markdown("#### 📈 Filtrare Coloane Numerice (Slidere)")
        
        for numeric_column in numeric_column_list:
            column_min = float(original_dataset_df[numeric_column].min())
            column_max = float(original_dataset_df[numeric_column].max())
            
            selected_min, selected_max = st.slider(
                f"{numeric_column}:",
                min_value=column_min,
                max_value=column_max,
                value=(column_min, column_max),
                key=f"slider_{numeric_column}"
            )
            
            # Aplică filtru
            if selected_min > column_min or selected_max < column_max:
                filtered_dataset_df = filtered_dataset_df[
                    (filtered_dataset_df[numeric_column] >= selected_min) &
                    (filtered_dataset_df[numeric_column] <= selected_max)
                ]
                applied_filters.append(f"{numeric_column}: [{selected_min}, {selected_max}]")
    
    # Multiselect pentru coloane categorice
    if categorical_column_list:
        st.markdown("#### 🏷️ Filtrare Coloane Categorice (Multiselect)")
        
        for categorical_column in categorical_column_list:
            unique_categories = original_dataset_df[categorical_column].unique().tolist()
            
            selected_categories = st.multiselect(
                f"{categorical_column}:",
                options=unique_categories,
                default=unique_categories,
                key=f"multiselect_{categorical_column}"
            )
            
            # Aplică filtru
            if len(selected_categories) < len(unique_categories):
                filtered_dataset_df = filtered_dataset_df[
                    filtered_dataset_df[categorical_column].isin(selected_categories)
                ]
                applied_filters.append(f"{categorical_column}: {len(selected_categories)} din {len(unique_categories)}")
    
    # Afișare rezultate filtrare
    st.markdown('<h2 class="header-section">📊 Pasul 4: Rezultate Filtrare</h2>', 
                unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("📥 Rânduri Înainte", f"{len(original_dataset_df):,}")
    with col2:
        st.metric("📤 Rânduri După", f"{len(filtered_dataset_df):,}")
    with col3:
        removed_count = len(original_dataset_df) - len(filtered_dataset_df)
        removal_percentage = (removed_count / len(original_dataset_df) * 100) if len(original_dataset_df) > 0 else 0
        st.metric("❌ Rânduri Eliminate", f"{removed_count} ({removal_percentage:.1f}%)")
    
    if applied_filters:
        with st.expander("Filtre Aplicate:"):
            for applied_filter in applied_filters:
                st.write(f"• {applied_filter}")
    
    # Afișare DataFrame filtrat
    st.markdown('<h2 class="header-section">📋 DataFrame Filtrat</h2>', 
                unsafe_allow_html=True)
    
    st.dataframe(filtered_dataset_df, use_container_width=True)
    
    # Salvare în session state
    st.session_state['original_data'] = original_dataset_df
    st.session_state['filtered_data'] = filtered_dataset_df
    
    st.success("✅ CERINȚA 1 COMPLETĂ!")


# ============= CERINȚA 2: ANALIZA DESCRIPTIVĂ =============

def requirement_2_descriptive_analysis():
    """CERINȚA 2: Analiza descriptivă - tipuri date, valori lipsă, statistici"""
    
    st.markdown('<h1 class="header-main">📊 CERINȚA 2: Analiza Descriptivă</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    ### Funcționalități:
    - ✅ Afișare rânduri, coloane, tipuri date
    - ✅ Identificare valori lipsă
    - ✅ Calcul procent valori lipsă
    - ✅ Grafic vizualizare NaN
    - ✅ Statistici descriptive
    """)
    
    if 'original_data' not in st.session_state:
        st.warning("⚠️ Încarcă mai întâi date în CERINȚA 1")
        return
    
    dataset_df = st.session_state['original_data'].copy()
    
    # Informații generale
    st.markdown('<h2 class="header-section">📐 Informații Generale</h2>', 
                unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📊 Total Rânduri", f"{len(dataset_df):,}")
    with col2:
        st.metric("📋 Total Coloane", len(dataset_df.columns))
    with col3:
        total_cells = len(dataset_df) * len(dataset_df.columns)
        total_missing = dataset_df.isnull().sum().sum()
        st.metric("⚠️ Total NaN", f"{total_missing:,}")
    with col4:
        missing_pct = (total_missing / total_cells * 100) if total_cells > 0 else 0
        st.metric("📉 Procent NaN", f"{missing_pct:.2f}%")
    
    # Tipuri de date
    st.markdown('<h2 class="header-section">🏷️ Tipuri de Date</h2>', 
                unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        data_types_info = pd.DataFrame({
            'Coloană': dataset_df.columns,
            'Tip': dataset_df.dtypes.astype(str),
            'Non-Null': dataset_df.count().values,
            'Null': dataset_df.isnull().sum().values
        })
        st.dataframe(data_types_info, use_container_width=True)
    
    with col2:
        type_distribution = dataset_df.dtypes.astype(str).value_counts()
        type_fig = px.pie(
            values=type_distribution.values,
            names=type_distribution.index,
            title="Distribuția Tipurilor de Date"
        )
        st.plotly_chart(type_fig, use_container_width=True)
    
    # Valori lipsă
    st.markdown('<h2 class="header-section">❓ Analiza Valorilor Lipsă</h2>', 
                unsafe_allow_html=True)
    
    missing_values_info = pd.DataFrame({
        'Coloană': dataset_df.columns,
        'Valori Lipsă': dataset_df.isnull().sum().values,
        'Procent': (dataset_df.isnull().sum() / len(dataset_df) * 100).round(2).values
    }).sort_values('Valori Lipsă', ascending=False)
    
    columns_with_missing = missing_values_info[missing_values_info['Valori Lipsă'] > 0]
    
    if len(columns_with_missing) > 0:
        col1, col2 = st.columns(2)
        
        with col1:
            missing_fig = px.bar(
                columns_with_missing,
                x='Coloană',
                y='Procent',
                title='Procent Valori Lipsă pe Coloană',
                text='Valori Lipsă'
            )
            st.plotly_chart(missing_fig, use_container_width=True)
        
        with col2:
            st.dataframe(columns_with_missing, use_container_width=True)
        
        # Heatmap valori lipsă
        st.markdown("#### Heatmap Valori Lipsă (Primele 50 Rânduri)")
        fig, axis = plt.subplots(figsize=(12, 6))
        sns.heatmap(
            dataset_df.head(50).isnull(),
            cmap=['white', 'red'],
            cbar=False,
            yticklabels=False,
            ax=axis
        )
        axis.set_title("Alb = Prezent, Roșu = Lipsă")
        st.pyplot(fig)
    else:
        st.success("✅ Nu există valori lipsă în dataset!")
    
    # Statistici descriptive
    st.markdown('<h2 class="header-section">📈 Statistici Descriptive</h2>', 
                unsafe_allow_html=True)
    
    numeric_cols = get_numeric_columns(dataset_df)
    
    if numeric_cols:
        st.markdown("#### Coloane Numerice")
        descriptive_stats = dataset_df[numeric_cols].describe()
        st.dataframe(descriptive_stats, use_container_width=True)
    
    categorical_cols = get_categorical_columns(dataset_df)
    
    if categorical_cols:
        st.markdown("#### Coloane Categorice")
        
        categorical_summary = pd.DataFrame({
            col: [
                dataset_df[col].nunique(),
                dataset_df[col].mode()[0] if len(dataset_df[col].mode()) > 0 else 'N/A',
                dataset_df[col].value_counts().iloc[0] if len(dataset_df[col]) > 0 else 0,
                f"{(dataset_df[col].value_counts().iloc[0] / len(dataset_df) * 100):.1f}%"
            ]
            for col in categorical_cols
        }, index=['Valori Unice', 'Cel Mai Frecvent', 'Frecvență', 'Procent']).T
        
        st.dataframe(categorical_summary, use_container_width=True)
    
    st.success("✅ CERINȚA 2 COMPLETĂ!")


# ============= CERINȚA 3: DISTRIBUȚII NUMERICE =============

def requirement_3_numeric_distributions():
    """CERINȚA 3: Histograme, box plots, statistici pentru coloane numerice"""
    
    st.markdown('<h1 class="header-main">📈 CERINȚA 3: Distribuții Numerice</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    ### Funcționalități:
    - ✅ Selectare coloană numerică
    - ✅ Histogram interactiv cu slider bins (10-100)
    - ✅ Box plot
    - ✅ Calcul și afișare medie, mediană, std
    """)
    
    if 'original_data' not in st.session_state:
        st.warning("⚠️ Încarcă mai întâi date în CERINȚA 1")
        return
    
    dataset_df = st.session_state['original_data'].copy()
    numeric_cols = get_numeric_columns(dataset_df)
    
    if not numeric_cols:
        st.error("❌ Nu există coloane numerice în dataset")
        return
    
    # Selectare coloană
    st.markdown('<h2 class="header-section">🔢 Pasul 1: Selectează Coloană</h2>', 
                unsafe_allow_html=True)
    
    selected_numeric_column = st.selectbox(
        "Selectează coloană numerică:",
        numeric_cols,
        key="numeric_col_select"
    )
    
    # Slider pentru bins
    st.markdown('<h2 class="header-section">🎚️ Pasul 2: Configurează Bins</h2>', 
                unsafe_allow_html=True)
    
    number_of_bins = st.slider(
        "Număr de bins:",
        min_value=10,
        max_value=100,
        value=30,
        step=5,
        key="bins_slider"
    )
    
    # Histogram
    st.markdown('<h2 class="header-section">📊 Pasul 3: Histogram Interactiv</h2>', 
                unsafe_allow_html=True)
    
    histogram_fig = px.histogram(
        dataset_df,
        x=selected_numeric_column,
        nbins=number_of_bins,
        title=f'Histogram: {selected_numeric_column}',
        marginal='box',
        labels={selected_numeric_column: 'Valoare', 'count': 'Frecvență'}
    )
    st.plotly_chart(histogram_fig, use_container_width=True)
    
    # Box plot
    st.markdown('<h2 class="header-section">📦 Pasul 4: Box Plot</h2>', 
                unsafe_allow_html=True)
    
    boxplot_fig = px.box(
        dataset_df,
        y=selected_numeric_column,
        title=f'Box Plot: {selected_numeric_column}',
        points='outliers'
    )
    st.plotly_chart(boxplot_fig, use_container_width=True)
    
    # Statistici
    st.markdown('<h2 class="header-section">📐 Pasul 5: Statistici</h2>', 
                unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    column_mean = dataset_df[selected_numeric_column].mean()
    column_median = dataset_df[selected_numeric_column].median()
    column_std = dataset_df[selected_numeric_column].std()
    
    with col1:
        st.metric("📊 Medie", f"{column_mean:.2f}")
    with col2:
        st.metric("📍 Mediană", f"{column_median:.2f}")
    with col3:
        st.metric("📉 Deviație Standard", f"{column_std:.2f}")
    
    # Tabel statistici detaliate
    detailed_stats = pd.DataFrame({
        'Metrică': ['Minim', 'Q1 (25%)', 'Mediană', 'Q3 (75%)', 'Maxim', 'Medie', 'Std Dev', 'Varianță'],
        'Valoare': [
            dataset_df[selected_numeric_column].min(),
            dataset_df[selected_numeric_column].quantile(0.25),
            column_median,
            dataset_df[selected_numeric_column].quantile(0.75),
            dataset_df[selected_numeric_column].max(),
            column_mean,
            column_std,
            dataset_df[selected_numeric_column].var()
        ]
    })
    
    st.dataframe(detailed_stats, use_container_width=True)
    
    st.success("✅ CERINȚA 3 COMPLETĂ!")


# ============= CERINȚA 4: DISTRIBUȚII CATEGORICE =============

def requirement_4_categorical_distributions():
    """CERINȚA 4: Count plots, frecvențe, procente pentru coloane categorice"""
    
    st.markdown('<h1 class="header-main">🏷️ CERINȚA 4: Distribuții Categorice</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    ### Funcționalități:
    - ✅ Identificare automată coloane categorice
    - ✅ Selectare coloană
    - ✅ Count plot (bar chart)
    - ✅ Tabel frecvențe absolute și procente
    """)
    
    if 'original_data' not in st.session_state:
        st.warning("⚠️ Încarcă mai întâi date în CERINȚA 1")
        return
    
    dataset_df = st.session_state['original_data'].copy()
    categorical_cols = get_categorical_columns(dataset_df)
    
    if not categorical_cols:
        st.error("❌ Nu există coloane categorice în dataset")
        return
    
    # Selectare coloană
    st.markdown('<h2 class="header-section">🔍 Pasul 1: Selectează Coloană Categorică</h2>', 
                unsafe_allow_html=True)
    
    selected_categorical_column = st.selectbox(
        "Selectează coloană categorică:",
        categorical_cols,
        key="categorical_col_select"
    )
    
    # Count plot
    st.markdown('<h2 class="header-section">📊 Pasul 2: Count Plot</h2>', 
                unsafe_allow_html=True)
    
    value_frequencies = dataset_df[selected_categorical_column].value_counts()
    
    countplot_fig = px.bar(
        x=value_frequencies.index,
        y=value_frequencies.values,
        title=f'Frecvența Valorilor: {selected_categorical_column}',
        labels={'x': selected_categorical_column, 'y': 'Frecvență'},
        text=value_frequencies.values
    )
    countplot_fig.update_traces(textposition='outside')
    countplot_fig.update_xaxes(tickangle=45)
    st.plotly_chart(countplot_fig, use_container_width=True)
    
    # Tabel frecvențe
    st.markdown('<h2 class="header-section">📋 Pasul 3: Tabel Frecvențe</h2>', 
                unsafe_allow_html=True)
    
    frequency_table = pd.DataFrame({
        'Categorie': value_frequencies.index,
        'Frecvență Absolută': value_frequencies.values,
        'Frecvență Relativă (%)': (value_frequencies.values / len(dataset_df) * 100).round(2)
    })
    
    st.dataframe(frequency_table, use_container_width=True)
    
    # Statistici rezumat
    st.markdown('<h2 class="header-section">📊 Statistici Rezumat</h2>', 
                unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("🏷️ Valori Unice", dataset_df[selected_categorical_column].nunique())
    with col2:
        most_common_value = dataset_df[selected_categorical_column].mode()[0] if len(dataset_df[selected_categorical_column].mode()) > 0 else 'N/A'
        st.metric("⭐ Cel Mai Frecvent", most_common_value)
    with col3:
        max_frequency = value_frequencies.iloc[0] if len(value_frequencies) > 0 else 0
        st.metric("📈 Frecvență Max", f"{max_frequency:,}")
    with col4:
        max_percentage = (max_frequency / len(dataset_df) * 100) if len(dataset_df) > 0 else 0
        st.metric("📊 Procent Max", f"{max_percentage:.1f}%")
    
    st.success("✅ CERINȚA 4 COMPLETĂ!")


# ============= CERINȚA 5: CORELAȚII ȘI OUTLIERI =============

def requirement_5_correlations_and_outliers():
    """CERINȚA 5: Corelații, heatmap, scatter plot, IQR outlieri"""
    
    st.markdown('<h1 class="header-main">🔗 CERINȚA 5: Corelații și Outlieri</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    ### Funcționalități:
    - ✅ Matrice de corelație și heatmap
    - ✅ Selectare două variabile pentru scatter plot
    - ✅ Calcul coeficient Pearson
    - ✅ Detecție outlieri cu IQR
    - ✅ Afișare procent outlieri
    - ✅ Vizualizare outlieri pe grafic
    """)
    
    if 'original_data' not in st.session_state:
        st.warning("⚠️ Încarcă mai întâi date în CERINȚA 1")
        return
    
    dataset_df = st.session_state['original_data'].copy()
    numeric_cols = get_numeric_columns(dataset_df)
    
    if not numeric_cols or len(numeric_cols) < 2:
        st.error("❌ Sunt necesare cel puțin 2 coloane numerice")
        return
    
    # ===== A) CORELAȚII =====
    st.markdown('<h2 class="header-section">🔗 A) ANALIZA CORELAȚIILOR</h2>', 
                unsafe_allow_html=True)
    
    # Calcul matrice corelație
    correlation_method = st.radio(
        "Metoda de corelație:",
        ['pearson', 'spearman', 'kendall'],
        horizontal=True,
        key="corr_method"
    )
    
    correlation_matrix = dataset_df[numeric_cols].corr(method=correlation_method)
    
    # Heatmap
    st.markdown("#### Heatmap Corelații")
    
    heatmap_fig = px.imshow(
        correlation_matrix,
        text_auto='.2f',
        aspect='auto',
        color_continuous_scale='RdBu_r',
        color_continuous_midpoint=0,
        title=f'Matrice Corelație ({correlation_method.capitalize()})'
    )
    heatmap_fig.update_xaxes(tickangle=45)
    st.plotly_chart(heatmap_fig, use_container_width=True)
    
    # Scatter plot
    st.markdown("#### Scatter Plot - Două Variabile")
    
    col1, col2 = st.columns(2)
    
    with col1:
        variable_x = st.selectbox("Variabila X:", numeric_cols, key="scatter_x")
    
    with col2:
        variable_y = st.selectbox("Variabila Y:", numeric_cols, key="scatter_y", index=1 if len(numeric_cols) > 1 else 0)
    
    # Calcul Pearson corelație
    pearson_correlation = dataset_df[variable_x].corr(dataset_df[variable_y])
    
    scatter_fig = px.scatter(
        dataset_df,
        x=variable_x,
        y=variable_y,
        title=f'Scatter Plot: {variable_x} vs {variable_y} (r={pearson_correlation:.3f})',
        trendline='ols'
    )
    st.plotly_chart(scatter_fig, use_container_width=True)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("🔗 Corelație Pearson", f"{pearson_correlation:.3f}")
    with col2:
        # Interpretare corelație
        if abs(pearson_correlation) < 0.3:
            correlation_strength = "Slabă"
        elif abs(pearson_correlation) < 0.7:
            correlation_strength = "Moderată"
        else:
            correlation_strength = "Puternică"
        st.metric("💪 Forță", correlation_strength)
    with col3:
        correlation_direction = "Pozitivă" if pearson_correlation > 0 else "Negativă"
        st.metric("🔄 Direcție", correlation_direction)
    
    # ===== B) OUTLIERI =====
    st.markdown('<h2 class="header-section">⚠️ B) DETECȚIE OUTLIERI</h2>', 
                unsafe_allow_html=True)
    
    outlier_detection_tabs = st.tabs(numeric_cols)
    
    for tab_index, numeric_column in enumerate(numeric_cols):
        with outlier_detection_tabs[tab_index]:
            st.markdown(f"### Analiza Outlierilor: {numeric_column}")
            
            # Calcul IQR
            Q1_value = dataset_df[numeric_column].quantile(0.25)
            Q3_value = dataset_df[numeric_column].quantile(0.75)
            IQR_value = Q3_value - Q1_value
            
            lower_threshold = Q1_value - 1.5 * IQR_value
            upper_threshold = Q3_value + 1.5 * IQR_value
            
            # Identificare outlieri
            is_outlier_mask = (dataset_df[numeric_column] < lower_threshold) | (dataset_df[numeric_column] > upper_threshold)
            outliers_count = is_outlier_mask.sum()
            outliers_percentage = (outliers_count / len(dataset_df) * 100) if len(dataset_df) > 0 else 0
            
            # Metrici
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("📊 Total Valori", len(dataset_df))
            with col2:
                st.metric("⚠️ Outlieri", outliers_count)
            with col3:
                st.metric("📉 Procent", f"{outliers_percentage:.2f}%")
            with col4:
                st.metric("✅ Normal", len(dataset_df) - outliers_count)
            
            # Box plot cu outlieri
            boxplot_outlier_fig = px.box(
                dataset_df,
                y=numeric_column,
                points='all',
                title=f'Box Plot: {numeric_column} (IQR Method)',
                labels={numeric_column: 'Valoare'}
            )
            
            boxplot_outlier_fig.add_hline(
                y=lower_threshold,
                line_dash="dash",
                line_color="red",
                annotation_text=f"Lower: {lower_threshold:.2f}"
            )
            boxplot_outlier_fig.add_hline(
                y=upper_threshold,
                line_dash="dash",
                line_color="red",
                annotation_text=f"Upper: {upper_threshold:.2f}"
            )
            
            st.plotly_chart(boxplot_outlier_fig, use_container_width=True)
            
            # Informații IQR
            iqr_info_col1, iqr_info_col2 = st.columns(2)
            
            with iqr_info_col1:
                st.markdown("**Statistici IQR:**")
                iqr_stats = pd.DataFrame({
                    'Metrică': ['Q1 (25%)', 'Q3 (75%)', 'IQR', 'Lower Fence', 'Upper Fence'],
                    'Valoare': [Q1_value, Q3_value, IQR_value, lower_threshold, upper_threshold]
                })
                st.dataframe(iqr_stats, use_container_width=True)
            
            with iqr_info_col2:
                st.markdown("**Statistici Generale:**")
                general_stats = pd.DataFrame({
                    'Metrică': ['Minim', 'Mediana', 'Maxim', 'Medie', 'Std Dev'],
                    'Valoare': [
                        dataset_df[numeric_column].min(),
                        dataset_df[numeric_column].median(),
                        dataset_df[numeric_column].max(),
                        dataset_df[numeric_column].mean(),
                        dataset_df[numeric_column].std()
                    ]
                })
                st.dataframe(general_stats, use_container_width=True)
            
            # Afișare outlieri
            if outliers_count > 0:
                with st.expander(f"👁️ Vezi Outlieri ({outliers_count})"):
                    outliers_dataframe = dataset_df[is_outlier_mask][[numeric_column]]
                    st.dataframe(outliers_dataframe.head(20), use_container_width=True)
    
    st.success("✅ CERINȚA 5 COMPLETĂ!")


# ============= MENIU NAVIGARE =============

def main():
    """Funcția principală - Meniu de navigare"""
    
    st.sidebar.markdown("# 📊 EDA cu Streamlit")
    st.sidebar.markdown("---")
    
    requirements = [
        "Cerința 1: Încărcare și Filtrare",
        "Cerința 2: Analiza Descriptivă",
        "Cerința 3: Distribuții Numerice",
        "Cerința 4: Distribuții Categorice",
        "Cerința 5: Corelații și Outlieri"
    ]
    
    selected_requirement = st.sidebar.radio(
        "Selectează Cerință:",
        requirements,
        key="main_nav"
    )
    
    st.sidebar.markdown("---")
    st.sidebar.info("💡 Completeaza cerințele in ordine!")
    
    # Router
    if selected_requirement == "Cerința 1: Încărcare și Filtrare":
        requirement_1_load_and_filter_data()
    elif selected_requirement == "Cerința 2: Analiza Descriptivă":
        requirement_2_descriptive_analysis()
    elif selected_requirement == "Cerința 3: Distribuții Numerice":
        requirement_3_numeric_distributions()
    elif selected_requirement == "Cerința 4: Distribuții Categorice":
        requirement_4_categorical_distributions()
    elif selected_requirement == "Cerința 5: Corelații și Outlieri":
        requirement_5_correlations_and_outliers()


if __name__ == "__main__":
    main()
