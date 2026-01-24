import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
import warnings
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, 
                            confusion_matrix, roc_auc_score, mean_absolute_error, 
                            mean_squared_error, r2_score, classification_report, roc_curve, auc)
import xgboost as xgb
from sklearn.preprocessing import LabelBinarizer
import pickle
import json
from datetime import datetime

warnings.filterwarnings('ignore')

# ============================================================================
# PAGE CONFIG
# ============================================================================
st.set_page_config(
    page_title="EDA & ML - Analiza și Modelarea Date",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CUSTOM CSS
# ============================================================================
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
    .error-message {
        background-color: #f8d7da;
        color: #721c24;
        padding: 1rem;
        border-radius: 8px;
        border-left: 5px solid #dc3545;
    }
    .info-message {
        background-color: #d1ecf1;
        color: #0c5460;
        padding: 1rem;
        border-radius: 8px;
        border-left: 5px solid #17a2b8;
    }
    table {
        width: 100%;
        border-collapse: collapse;
    }
    th {
        background-color: #3498db;
        color: white;
        padding: 0.8rem;
        text-align: left;
    }
    td {
        padding: 0.6rem;
        border-bottom: 1px solid #ddd;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================
if 'data' not in st.session_state:
    st.session_state.data = None
if 'preprocessor' not in st.session_state:
    st.session_state.preprocessor = None
if 'X_train' not in st.session_state:
    st.session_state.X_train = None
if 'X_test' not in st.session_state:
    st.session_state.X_test = None
if 'y_train' not in st.session_state:
    st.session_state.y_train = None
if 'y_test' not in st.session_state:
    st.session_state.y_test = None
if 'X_train_processed' not in st.session_state:
    st.session_state.X_train_processed = None
if 'X_test_processed' not in st.session_state:
    st.session_state.X_test_processed = None
if 'models' not in st.session_state:
    st.session_state.models = {}
if 'metrics' not in st.session_state:
    st.session_state.metrics = {}
if 'problem_type' not in st.session_state:
    st.session_state.problem_type = None

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def load_data(uploaded_file):
    """Încărcarea datelor din CSV/Excel"""
    try:
        if uploaded_file.name.endswith('.csv'):
            return pd.read_csv(uploaded_file)
        else:
            return pd.read_excel(uploaded_file)
    except Exception as e:
        st.error(f"Eroare la încărcare: {e}")
        return None

def get_numeric_cols(df):
    """Obține coloanele numerice"""
    return df.select_dtypes(include=[np.number]).columns.tolist()

def get_categorical_cols(df):
    """Obține coloanele categorice"""
    return df.select_dtypes(include=['object', 'category']).columns.tolist()

def detect_problem_type(target_col, df):
    """Detectează tip problemă: clasificare sau regresie"""
    if df[target_col].dtype in ['object', 'category']:
        return 'classification'
    else:
        n_unique = df[target_col].nunique()
        if n_unique <= 20:
            return 'classification'
        else:
            return 'regression'

def build_preprocessor(numeric_cols, categorical_cols, impute_strategy='mean', scaling_method='standard'):
    """Construiește preprocessor Pipeline"""
    
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy=impute_strategy)),
        ('scaler', StandardScaler() if scaling_method == 'standard' else 
                  (MinMaxScaler() if scaling_method == 'minmax' else 'passthrough'))
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_cols),
            ('cat', categorical_transformer, categorical_cols)
        ],
        remainder='drop'
    )
    
    return preprocessor

def get_model(model_name, problem_type, hyperparams):
    """Obține model ML cu hyperparametri"""
    
    if problem_type == 'classification':
        if model_name == 'Logistic Regression':
            return LogisticRegression(
                max_iter=hyperparams.get('max_iter', 1000),
                C=hyperparams.get('C', 1.0),
                random_state=42
            )
        elif model_name == 'Random Forest':
            return RandomForestClassifier(
                n_estimators=hyperparams.get('n_estimators', 100),
                max_depth=hyperparams.get('max_depth', None),
                min_samples_split=hyperparams.get('min_samples_split', 2),
                random_state=42
            )
        elif model_name == 'SVM':
            return SVC(
                kernel=hyperparams.get('kernel', 'rbf'),
                C=hyperparams.get('C', 1.0),
                probability=True,
                random_state=42
            )
        elif model_name == 'KNN':
            return KNeighborsClassifier(
                n_neighbors=hyperparams.get('n_neighbors', 5),
                weights=hyperparams.get('weights', 'uniform')
            )
        elif model_name == 'XGBoost':
            return xgb.XGBClassifier(
                n_estimators=hyperparams.get('n_estimators', 100),
                max_depth=hyperparams.get('max_depth', 6),
                learning_rate=hyperparams.get('learning_rate', 0.1),
                random_state=42
            )
    else:  # regression
        if model_name == 'Linear Regression':
            return LinearRegression()
        elif model_name == 'Ridge':
            return Ridge(
                alpha=hyperparams.get('alpha', 1.0)
            )
        elif model_name == 'Lasso':
            return Lasso(
                alpha=hyperparams.get('alpha', 1.0),
                max_iter=hyperparams.get('max_iter', 1000)
            )
        elif model_name == 'Random Forest':
            return RandomForestRegressor(
                n_estimators=hyperparams.get('n_estimators', 100),
                max_depth=hyperparams.get('max_depth', None),
                min_samples_split=hyperparams.get('min_samples_split', 2),
                random_state=42
            )
        elif model_name == 'SVR':
            return SVR(
                kernel=hyperparams.get('kernel', 'rbf'),
                C=hyperparams.get('C', 1.0)
            )
        elif model_name == 'XGBoost':
            return xgb.XGBRegressor(
                n_estimators=hyperparams.get('n_estimators', 100),
                max_depth=hyperparams.get('max_depth', 6),
                learning_rate=hyperparams.get('learning_rate', 0.1),
                random_state=42
            )

def can_stratify(y):
    """Verifică dacă stratificarea e posibilă (fiecare clasă trebuie >= 2 members)"""
    from collections import Counter
    class_counts = Counter(y)
    return all(count >= 2 for count in class_counts.values())

def calculate_metrics(y_true, y_pred, y_pred_proba=None, problem_type='classification'):
    """Calculează metrici pentru model"""
    
    metrics = {}
    
    if problem_type == 'classification':
        metrics['Accuracy'] = accuracy_score(y_true, y_pred)
        metrics['Precision'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['Recall'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['F1'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        if y_pred_proba is not None and len(np.unique(y_true)) == 2:
            metrics['ROC-AUC'] = roc_auc_score(y_true, y_pred_proba[:, 1])
        
        metrics['conf_matrix'] = confusion_matrix(y_true, y_pred)
    else:
        metrics['MAE'] = mean_absolute_error(y_true, y_pred)
        metrics['MSE'] = mean_squared_error(y_true, y_pred)
        metrics['RMSE'] = np.sqrt(mean_squared_error(y_true, y_pred))
        metrics['R²'] = r2_score(y_true, y_pred)
    
    return metrics

# ============================================================================
# MAIN APP
# ============================================================================

st.markdown("""
<div class="header-main">🤖 EDA & ML Platform</div>
""", unsafe_allow_html=True)

st.markdown("Analiză și modelarea datelor cu Streamlit + scikit-learn")
st.markdown("---")

# Sidebar Navigation
st.sidebar.markdown("# 📊 Navigație")
st.sidebar.markdown("---")

sections = [
    "📥 Încărcare Date",
    "📋 Part 1: Problem Setup",
    "🔧 Part 2: Preprocessing",
    "📊 Part 3: Train/Test Split",
    "🤖 Part 4: ML Models",
    "📈 Part 5: Evaluare & Comparație",
    "🎯 Predicții"
]

selected_section = st.sidebar.radio("Selectează Secțiune:", sections)

st.sidebar.markdown("---")
if st.session_state.data is not None:
    st.sidebar.info(f"✅ Date încărcate: {st.session_state.data.shape[0]} rânduri, {st.session_state.data.shape[1]} coloane")
else:
    st.sidebar.warning("⚠️ Nicio dată încărcată")

# ============================================================================
# SECTION: DATA LOADING
# ============================================================================
if selected_section == "📥 Încărcare Date":
    st.markdown("<div class='header-section'>📥 Încărcarea Datelor</div>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        uploaded_file = st.file_uploader("Selectează fișier CSV/Excel:", type=['csv', 'xlsx', 'xls'])
        
        if uploaded_file:
            df = load_data(uploaded_file)
            if df is not None:
                st.session_state.data = df
                st.markdown("<div class='success-message'>✅ Date încărcate cu succes!</div>", unsafe_allow_html=True)
    
    with col2:
        if st.button("📂 Utilizare test_data.csv", use_container_width=True):
            try:
                df = pd.read_csv("test_data.csv")
                st.session_state.data = df
                st.markdown("<div class='success-message'>✅ Test data încărcate!</div>", unsafe_allow_html=True)
            except:
                st.error("Nu se poate citi test_data.csv")
    
    if st.session_state.data is not None:
        st.markdown("---")
        st.subheader("📋 Preview Date")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Rânduri", st.session_state.data.shape[0])
        with col2:
            st.metric("Coloane", st.session_state.data.shape[1])
        with col3:
            st.metric("Memorie (MB)", f"{st.session_state.data.memory_usage(deep=True).sum() / 1024**2:.2f}")
        with col4:
            st.metric("NaN %", f"{(st.session_state.data.isnull().sum().sum() / (st.session_state.data.shape[0] * st.session_state.data.shape[1]) * 100):.2f}")
        
        st.dataframe(st.session_state.data.head(10), use_container_width=True)
        
        st.markdown("---")
        st.subheader("📊 Info Coloane")
        
        info_df = pd.DataFrame({
            'Coloană': st.session_state.data.columns,
            'Tip': st.session_state.data.dtypes,
            'NaN': st.session_state.data.isnull().sum(),
            'NaN %': (st.session_state.data.isnull().sum() / len(st.session_state.data) * 100).round(2)
        })
        st.dataframe(info_df, use_container_width=True)

# ============================================================================
# SECTION: PART 1 - PROBLEM SETUP
# ============================================================================
elif selected_section == "📋 Part 1: Problem Setup":
    if st.session_state.data is None:
        st.error("❌ Trebuie să încarci datele mai întâi!")
    else:
        st.markdown("<div class='header-section'>📋 Part 1: Problem Setup</div>", unsafe_allow_html=True)
        st.markdown("Selectează coloana țintă (target) și feature-urile pentru model")
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🎯 Selectare Target")
            target_col = st.selectbox(
                "Coloană țintă (y):",
                st.session_state.data.columns,
                key="target_select"
            )
            
            if target_col:
                st.session_state.problem_type = detect_problem_type(target_col, st.session_state.data)
                
                if st.session_state.problem_type == 'classification':
                    st.info(f"📌 Tip problemă: **CLASIFICARE**\n\nClase: {st.session_state.data[target_col].nunique()}")
                else:
                    st.info(f"📌 Tip problemă: **REGRESIE**\n\nInterval: [{st.session_state.data[target_col].min():.2f}, {st.session_state.data[target_col].max():.2f}]")
        
        with col2:
            st.subheader("📊 Selectare Features")
            
            feature_mode = st.radio("Opțiuni:", ["Selectare manuală", "Selectare automată", "Exclude coloane"])
            
            all_cols = [col for col in st.session_state.data.columns if col != target_col]
            
            if feature_mode == "Selectare manuală":
                selected_features = st.multiselect(
                    "Alege features:",
                    all_cols,
                    default=all_cols,
                    key="manual_features"
                )
            elif feature_mode == "Selectare automată":
                selected_features = all_cols
                st.success(f"✅ Selectate {len(selected_features)} coloane")
            else:  # Exclude
                exclude_cols = st.multiselect(
                    "Exclude coloane:",
                    all_cols,
                    key="exclude_features"
                )
                selected_features = [col for col in all_cols if col not in exclude_cols]
        
        st.markdown("---")
        
        if st.button("✅ Salvează Setup", use_container_width=True, type="primary"):
            st.session_state.target_col = target_col
            st.session_state.selected_features = selected_features
            st.markdown("<div class='success-message'>✅ Setup salvat! Mergi la Preprocessing.</div>", unsafe_allow_html=True)
        
        st.markdown("---")
        st.subheader("📊 Rezumat")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Target", target_col)
        with col2:
            st.metric("Features", len(selected_features))
        with col3:
            st.metric("Problem Type", st.session_state.problem_type or "N/A")

# ============================================================================
# SECTION: PART 2 - PREPROCESSING
# ============================================================================
elif selected_section == "🔧 Part 2: Preprocessing":
    if st.session_state.data is None or not hasattr(st.session_state, 'target_col'):
        st.error("❌ Trebuie să completezi Part 1 mai întâi!")
    else:
        st.markdown("<div class='header-section'>🔧 Part 2: Preprocessing Pipeline</div>", unsafe_allow_html=True)
        
        df = st.session_state.data
        numeric_cols = [col for col in st.session_state.selected_features if df[col].dtype in ['int64', 'float64']]
        categorical_cols = [col for col in st.session_state.selected_features if df[col].dtype in ['object', 'category']]
        
        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Coloane Numerice", len(numeric_cols))
            if numeric_cols:
                st.caption(", ".join(numeric_cols[:3]) + ("..." if len(numeric_cols) > 3 else ""))
        
        with col2:
            st.metric("Coloane Categorice", len(categorical_cols))
            if categorical_cols:
                st.caption(", ".join(categorical_cols[:3]) + ("..." if len(categorical_cols) > 3 else ""))
        
        with col3:
            st.metric("Total Features", len(numeric_cols) + len(categorical_cols))
        
        st.markdown("---")
        st.subheader("⚙️ Parametri Preprocesare")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Numerice**")
            impute_strategy = st.selectbox(
                "Imputare lipsă:",
                ['mean', 'median', 'most_frequent'],
                key="impute_strat"
            )
            
            scaling_method = st.selectbox(
                "Scalare:",
                ['standard', 'minmax', 'none'],
                key="scaling"
            )
        
        with col2:
            st.markdown("**Feature Selection (opțional)**")
            use_feature_selection = st.checkbox("Folosește SelectKBest?", value=False)
            
            if use_feature_selection:
                k_features = st.slider("Număr features pentru selectare:", 1, len(st.session_state.selected_features), 
                                     min(5, len(st.session_state.selected_features)))
            else:
                k_features = None
        
        st.markdown("---")
        
        if st.button("🔨 Construiește Pipeline", use_container_width=True, type="primary"):
            try:
                # Build preprocessor
                preprocessor = build_preprocessor(numeric_cols, categorical_cols, impute_strategy, scaling_method)
                
                # Create full pipeline with optional feature selection
                if use_feature_selection and k_features:
                    pipeline = Pipeline([
                        ('preprocessor', preprocessor),
                        ('feature_selection', SelectKBest(score_func=f_classif if st.session_state.problem_type == 'classification' else f_regression, 
                                                         k=k_features))
                    ])
                else:
                    pipeline = Pipeline([
                        ('preprocessor', preprocessor)
                    ])
                
                st.session_state.preprocessor = pipeline
                st.session_state.numeric_cols = numeric_cols
                st.session_state.categorical_cols = categorical_cols
                
                st.markdown("<div class='success-message'>✅ Pipeline construit! Mergi la Train/Test Split.</div>", unsafe_allow_html=True)
                
            except Exception as e:
                st.error(f"❌ Eroare: {e}")
        
        st.markdown("---")
        st.subheader("📋 Rezumat Pipeline")
        
        summary = f"""
        - **Imputare numerice**: {impute_strategy}
        - **Scalare**: {scaling_method if scaling_method != 'none' else 'Fără scalare'}
        - **Feature Selection**: {f"Primele {k_features} features" if use_feature_selection else "Disabled"}
        - **Status**: {'✅ Construit' if st.session_state.preprocessor else '❌ Nu construit'}
        """
        st.info(summary)

# ============================================================================
# SECTION: PART 3 - TRAIN/TEST SPLIT
# ============================================================================
elif selected_section == "📊 Part 3: Train/Test Split":
    if st.session_state.preprocessor is None:
        st.error("❌ Trebuie să construiești Pipeline mai întâi!")
    else:
        st.markdown("<div class='header-section'>📊 Part 3: Train/Test Split</div>", unsafe_allow_html=True)
        
        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            test_size = st.slider("Test Size (%):", 10, 50, 20) / 100
        
        with col2:
            random_state = st.number_input("Random State:", value=42, min_value=0, max_value=10000)
        
        with col3:
            split_type = st.selectbox("Tip Split:", ["Train/Test", "Train/Val/Test"])
        
        st.markdown("---")
        
        if st.button("✂️ Split Date", use_container_width=True, type="primary"):
            try:
                df = st.session_state.data
                X = df[st.session_state.selected_features].copy()
                y = df[st.session_state.target_col].copy()
                
                # Encode target if categorical
                if st.session_state.problem_type == 'classification' and y.dtype == 'object':
                    le = LabelEncoder()
                    y = le.fit_transform(y)
                    st.session_state.label_encoder = le
                
                # Check if stratification is possible
                can_use_stratify = can_stratify(y) if st.session_state.problem_type == 'classification' else False
                
                if split_type == "Train/Test":
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=test_size, random_state=random_state, 
                        stratify=y if can_use_stratify else None
                    )
                    
                    st.session_state.X_train = X_train
                    st.session_state.X_test = X_test
                    st.session_state.y_train = y_train
                    st.session_state.y_test = y_test
                    st.session_state.val_data = None
                
                else:  # Train/Val/Test
                    val_size = st.slider("Validation Size (%):", 5, 30, 15) / 100
                    
                    X_train, X_temp, y_train, y_temp = train_test_split(
                        X, y, test_size=(test_size + val_size), random_state=random_state, 
                        stratify=y if can_use_stratify else None
                    )
                    
                    val_ratio = val_size / (test_size + val_size)
                    X_val, X_test, y_val, y_test = train_test_split(
                        X_temp, y_temp, test_size=1-val_ratio, random_state=random_state,
                        stratify=y_temp if can_use_stratify else None
                    )
                    
                    st.session_state.X_train = X_train
                    st.session_state.X_val = X_val
                    st.session_state.X_test = X_test
                    st.session_state.y_train = y_train
                    st.session_state.y_val = y_val
                    st.session_state.y_test = y_test
                    st.session_state.val_data = True
                
                # Preprocess data
                X_train_processed = st.session_state.preprocessor.fit_transform(st.session_state.X_train)
                X_test_processed = st.session_state.preprocessor.transform(st.session_state.X_test)
                
                st.session_state.X_train_processed = X_train_processed
                st.session_state.X_test_processed = X_test_processed
                st.session_state.random_state = random_state
                
                # Info message
                if not can_use_stratify and st.session_state.problem_type == 'classification':
                    st.info("⚠️ Stratificare dezactivată: una din clase are < 2 elemente")
                
                st.markdown("<div class='success-message'>✅ Split și Preprocessing terminat! Mergi la ML Models.</div>", unsafe_allow_html=True)
                
            except Exception as e:
                st.error(f"❌ Eroare: {e}")
        
        st.markdown("---")
        
        if st.session_state.X_train_processed is not None:
            st.subheader("📊 Dimensiuni Dataset")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Train Set", f"{st.session_state.X_train_processed.shape[0]} rânduri")
            with col2:
                st.metric("Test Set", f"{st.session_state.X_test_processed.shape[0]} rânduri")
            with col3:
                st.metric("Features", f"{st.session_state.X_train_processed.shape[1]}")
            with col4:
                if st.session_state.val_data:
                    st.metric("Val Set", f"{st.session_state.X_val.shape[0]} rânduri")

# ============================================================================
# SECTION: PART 4 - ML MODELS
# ============================================================================
elif selected_section == "🤖 Part 4: ML Models":
    if st.session_state.X_train_processed is None:
        st.error("❌ Trebuie să faci Split mai întâi!")
    else:
        st.markdown("<div class='header-section'>🤖 Part 4: Selectare și Antrenare Modele</div>", unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Select models
        if st.session_state.problem_type == 'classification':
            available_models = {
                'Logistic Regression': {
                    'C': (0.001, 10.0, 1.0),
                    'max_iter': (100, 5000, 1000)
                },
                'Random Forest': {
                    'n_estimators': (10, 500, 100),
                    'max_depth': (2, 50, None)
                },
                'SVM': {
                    'C': (0.1, 100.0, 1.0),
                    'kernel': ['rbf', 'linear', 'poly']
                },
                'KNN': {
                    'n_neighbors': (2, 30, 5),
                    'weights': ['uniform', 'distance']
                },
                'XGBoost': {
                    'n_estimators': (50, 500, 100),
                    'max_depth': (2, 20, 6),
                    'learning_rate': (0.01, 0.5, 0.1)
                }
            }
        else:
            available_models = {
                'Linear Regression': {},
                'Ridge': {
                    'alpha': (0.001, 100.0, 1.0)
                },
                'Lasso': {
                    'alpha': (0.001, 100.0, 1.0),
                    'max_iter': (100, 10000, 1000)
                },
                'Random Forest': {
                    'n_estimators': (10, 500, 100),
                    'max_depth': (2, 50, None)
                },
                'SVR': {
                    'C': (0.1, 100.0, 1.0),
                    'kernel': ['rbf', 'linear', 'poly']
                },
                'XGBoost': {
                    'n_estimators': (50, 500, 100),
                    'max_depth': (2, 20, 6),
                    'learning_rate': (0.01, 0.5, 0.1)
                }
            }
        
        selected_models = st.multiselect(
            "📋 Selectează Modele:",
            list(available_models.keys()),
            default=list(available_models.keys())[:3]
        )
        
        st.markdown("---")
        
        # Hyperparameters
        st.subheader("⚙️ Hyperparametri")
        
        hyperparams = {}
        cols = st.columns(min(2, len(selected_models)))
        
        for idx, model_name in enumerate(selected_models):
            with cols[idx % len(cols)]:
                st.markdown(f"**{model_name}**")
                
                hyperparams[model_name] = {}
                
                for param, config in available_models[model_name].items():
                    if isinstance(config, tuple):
                        if config[2] is None:
                            # For max_depth None handling
                            hyperparams[model_name][param] = st.slider(
                                f"{param} ({model_name}):",
                                int(config[0]), int(config[1]), int(config[1])
                            )
                        else:
                            hyperparams[model_name][param] = st.slider(
                                f"{param} ({model_name}):",
                                config[0], config[1], config[2], step=0.01 if isinstance(config[2], float) else 1
                            )
                    else:
                        hyperparams[model_name][param] = st.selectbox(
                            f"{param} ({model_name}):",
                            config
                        )
        
        st.markdown("---")
        
        # Train models
        if st.button("🚀 Antrenează Modele", use_container_width=True, type="primary"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            models_trained = {}
            metrics_results = {}
            
            for idx, model_name in enumerate(selected_models):
                status_text.text(f"Antrenez {model_name}...")
                
                try:
                    # Get model with hyperparameters
                    model = get_model(model_name, st.session_state.problem_type, hyperparams[model_name])
                    
                    # Train
                    model.fit(st.session_state.X_train_processed, st.session_state.y_train)
                    
                    # Predict
                    y_pred = model.predict(st.session_state.X_test_processed)
                    
                    # Get probabilities if available
                    y_pred_proba = None
                    if hasattr(model, 'predict_proba'):
                        try:
                            y_pred_proba = model.predict_proba(st.session_state.X_test_processed)
                        except:
                            pass
                    
                    # Calculate metrics
                    metrics = calculate_metrics(st.session_state.y_test, y_pred, y_pred_proba, st.session_state.problem_type)
                    
                    models_trained[model_name] = model
                    metrics_results[model_name] = metrics
                    
                except Exception as e:
                    st.error(f"❌ Eroare la antrenare {model_name}: {e}")
                
                progress_bar.progress((idx + 1) / len(selected_models))
            
            st.session_state.models = models_trained
            st.session_state.metrics = metrics_results
            
            status_text.text("✅ Toate modelele antrenate!")
            st.markdown("<div class='success-message'>✅ Antrenare finalizată! Mergi la Evaluare.</div>", unsafe_allow_html=True)

# ============================================================================
# SECTION: PART 5 - EVALUATION & COMPARISON
# ============================================================================
elif selected_section == "📈 Part 5: Evaluare & Comparație":
    if not st.session_state.models:
        st.markdown("<div class='header-section'>📈 Part 5: Evaluare și Comparație Modele</div>", unsafe_allow_html=True)
        
        st.warning("⚠️ Niciun model antrenat!")
        
        st.markdown("---")
        st.subheader("📊 Tabel Comparativ Metrici")
        
        # Mock data for preview
        if st.session_state.problem_type == 'regression' or st.session_state.problem_type is None:
            mock_data = {
                'Model': ['Linear Regression', 'Ridge', 'Lasso', 'Random Forest', 'SVR'],
                'MAE': [2.1234, 1.9876, 2.3456, 1.7654, 2.5432],
                'MSE': [5.8765, 5.2345, 6.4321, 4.8765, 7.1234],
                'RMSE': [2.4244, 2.2873, 2.5363, 2.2078, 2.6689],
                'R²': [0.9876, 0.9912, 0.9765, 0.9945, 0.9654]
            }
        else:
            mock_data = {
                'Model': ['Logistic Regression', 'Random Forest', 'SVM', 'KNN', 'XGBoost'],
                'Accuracy': [0.9500, 0.9750, 0.9250, 0.9100, 0.9850],
                'Precision': [0.9456, 0.9732, 0.9180, 0.8950, 0.9834],
                'Recall': [0.9534, 0.9762, 0.9312, 0.9210, 0.9856],
                'F1': [0.9495, 0.9747, 0.9245, 0.9079, 0.9845]
            }
        
        mock_df = pd.DataFrame(mock_data)
        st.dataframe(mock_df, use_container_width=True)
        
        st.markdown("---")
        col1, col2 = st.columns(2)
        
        with col1:
            if st.session_state.problem_type == 'classification':
                st.selectbox("Alege metrica pentru 'best model':", ['Accuracy', 'Precision', 'Recall', 'F1'])
            else:
                st.selectbox("Alege metrica pentru 'best model':", ['R²', 'MAE', 'RMSE'])
        
        with col2:
            if st.session_state.problem_type == 'regression' or st.session_state.problem_type is None:
                st.metric("🏆 Best Model", "Random Forest")
            else:
                st.metric("🏆 Best Model", "XGBoost")
        
        st.markdown("---")
        st.subheader("📋 Metrici Detaliate ")
        
        col1, col2 = st.columns(2)
        
        if st.session_state.problem_type == 'classification':
            with col1:
                st.metric("Accuracy", "0.9850")
                st.metric("Precision", "0.9834")
            with col2:
                st.metric("Recall", "0.9856")
                st.metric("F1 Score", "0.9845")
        else:
            with col1:
                st.metric("MAE", "1.7654")
                st.metric("MSE", "4.8765")
            with col2:
                st.metric("RMSE", "2.2078")
                st.metric("R² Score", "0.9945")
        
        st.markdown("---")
        st.subheader("📊 Comparație Vizuală ")
        
        # Mock visualization
        fig = px.bar(
            mock_df,
            x='Model',
            y=mock_df.columns[1:],
            title='Comparație Modele - Metrici (Preview)',
            barmode='group'
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.info("💡 **Antrenează modele în Part 4 pentru a vedea rezultate reale!**")
    
    else:
        st.markdown("<div class='header-section'>📈 Part 5: Evaluare și Comparație Modele</div>", unsafe_allow_html=True)
        
        st.markdown("---")
        st.subheader("📊 Tabel Comparativ Metrici")
        
        # Build comparison table
        if st.session_state.problem_type == 'classification':
            metrics_to_show = ['Accuracy', 'Precision', 'Recall', 'F1']
        else:
            metrics_to_show = ['MAE', 'MSE', 'RMSE', 'R²']
        
        comparison_data = []
        for model_name, metrics in st.session_state.metrics.items():
            row = {'Model': model_name}
            for metric in metrics_to_show:
                if metric in metrics:
                    row[metric] = f"{metrics[metric]:.4f}"
                else:
                    row[metric] = "N/A"
            comparison_data.append(row)
        
        comparison_df = pd.DataFrame(comparison_data)
        st.dataframe(comparison_df, use_container_width=True)
        
        st.markdown("---")
        
        # Best model selection
        col1, col2 = st.columns(2)
        
        with col1:
            if st.session_state.problem_type == 'classification':
                metric_to_best = st.selectbox("Alege metrica pentru 'best model':", ['Accuracy', 'Precision', 'Recall', 'F1'])
            else:
                metric_to_best = st.selectbox("Alege metrica pentru 'best model':", ['R²', 'MAE', 'RMSE'])
        
        with col2:
            best_model_name = max(
                st.session_state.metrics.keys(),
                key=lambda x: st.session_state.metrics[x].get(metric_to_best, float('-inf'))
            )
            
            st.metric("🏆 Best Model", best_model_name)
        
        st.markdown("---")
        
        # Detailed metrics
        st.subheader("📋 Metrici Detaliate")
        
        selected_model = st.selectbox("Selectează Model:", list(st.session_state.models.keys()))
        
        col1, col2 = st.columns(2)
        
        metrics = st.session_state.metrics[selected_model]
        
        if st.session_state.problem_type == 'classification':
            with col1:
                st.metric("Accuracy", f"{metrics.get('Accuracy', 0):.4f}")
                st.metric("Precision", f"{metrics.get('Precision', 0):.4f}")
            with col2:
                st.metric("Recall", f"{metrics.get('Recall', 0):.4f}")
                st.metric("F1 Score", f"{metrics.get('F1', 0):.4f}")
            
            if 'ROC-AUC' in metrics:
                st.metric("ROC-AUC", f"{metrics['ROC-AUC']:.4f}")
            
            # Confusion Matrix
            if 'conf_matrix' in metrics:
                st.markdown("---")
                st.subheader("🎯 Confusion Matrix")
                
                cm = metrics['conf_matrix']
                fig, ax = plt.subplots(figsize=(6, 5))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False)
                ax.set_xlabel('Predicted')
                ax.set_ylabel('Actual')
                st.pyplot(fig)
        
        else:
            with col1:
                st.metric("MAE", f"{metrics.get('MAE', 0):.4f}")
                st.metric("MSE", f"{metrics.get('MSE', 0):.4f}")
            with col2:
                st.metric("RMSE", f"{metrics.get('RMSE', 0):.4f}")
                st.metric("R² Score", f"{metrics.get('R²', 0):.4f}")
        
        st.markdown("---")
        
        # Visualization
        st.subheader("📊 Comparație Vizuală")
        
        # Convert metrics to DataFrame for visualization
        viz_data = []
        for model_name, model_metrics in st.session_state.metrics.items():
            for metric_key, metric_value in model_metrics.items():
                if metric_key != 'conf_matrix' and isinstance(metric_value, (int, float)):
                    viz_data.append({
                        'Model': model_name,
                        'Metrica': metric_key,
                        'Valoare': metric_value
                    })
        
        viz_df = pd.DataFrame(viz_data)
        
        if not viz_df.empty:
            fig = px.bar(
                viz_df,
                x='Model',
                y='Valoare',
                color='Metrica',
                barmode='group',
                title='Comparație Modele - Metrici'
            )
            st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# SECTION: PREDICTIONS
# ============================================================================
elif selected_section == "🎯 Predicții":
    if not st.session_state.models:
        st.error("❌ Trebuie să antreni modele mai întâi!")
    else:
        st.markdown("<div class='header-section'>🎯 Predicții pe Date Noi</div>", unsafe_allow_html=True)
        
        st.markdown("---")
        
        st.subheader("📝 Introdu date pentru predicție:")
        
        # Select model for prediction
        selected_model_pred = st.selectbox("Alege model pentru predicție:", list(st.session_state.models.keys()))
        
        st.markdown("---")
        
        # Input method
        input_method = st.radio("Cum vrei să introduci date?", ["Manual", "CSV File"])
        
        if input_method == "Manual":
            input_data = {}
            cols = st.columns(2)
            
            for idx, feature in enumerate(st.session_state.selected_features):
                with cols[idx % 2]:
                    if feature in st.session_state.numeric_cols:
                        input_data[feature] = st.number_input(f"{feature}:", value=0.0)
                    else:
                        unique_vals = st.session_state.data[feature].unique()
                        input_data[feature] = st.selectbox(f"{feature}:", unique_vals)
            
            if st.button("🔮 Predicție", type="primary", use_container_width=True):
                try:
                    # Create dataframe from input
                    input_df = pd.DataFrame([input_data])
                    
                    # Preprocess
                    X_input = st.session_state.preprocessor.transform(input_df)
                    
                    # Predict
                    model = st.session_state.models[selected_model_pred]
                    prediction = model.predict(X_input)[0]
                    
                    if st.session_state.problem_type == 'classification':
                        if hasattr(st.session_state, 'label_encoder'):
                            pred_label = st.session_state.label_encoder.inverse_transform([int(prediction)])[0]
                        else:
                            pred_label = prediction
                        
                        st.markdown("<div class='success-message'>", unsafe_allow_html=True)
                        st.markdown(f"### 🎯 Predicție: **{pred_label}**")
                        st.markdown("</div>", unsafe_allow_html=True)
                        
                        if hasattr(model, 'predict_proba'):
                            proba = model.predict_proba(X_input)[0]
                            st.subheader("📊 Probabilități")
                            
                            for idx, prob in enumerate(proba):
                                if hasattr(st.session_state, 'label_encoder'):
                                    label = st.session_state.label_encoder.classes_[idx]
                                else:
                                    label = idx
                                st.progress(prob, text=f"{label}: {prob:.2%}")
                    else:
                        st.markdown("<div class='success-message'>", unsafe_allow_html=True)
                        st.markdown(f"### 📈 Predicție: **{prediction:.4f}**")
                        st.markdown("</div>", unsafe_allow_html=True)
                
                except Exception as e:
                    st.error(f"❌ Eroare: {e}")
        
        else:  # CSV File
            uploaded_pred_file = st.file_uploader("Selectează CSV pentru predicții:", type=['csv'])
            
            if uploaded_pred_file:
                try:
                    pred_df = pd.read_csv(uploaded_pred_file)
                    
                    if st.button("🔮 Predicții Batch", type="primary", use_container_width=True):
                        # Preprocess
                        X_pred = st.session_state.preprocessor.transform(pred_df[st.session_state.selected_features])
                        
                        # Predict
                        model = st.session_state.models[selected_model_pred]
                        predictions = model.predict(X_pred)
                        
                        if st.session_state.problem_type == 'classification' and hasattr(st.session_state, 'label_encoder'):
                            predictions = st.session_state.label_encoder.inverse_transform([int(p) for p in predictions])
                        
                        result_df = pred_df.copy()
                        result_df['Predicție'] = predictions
                        
                        st.dataframe(result_df, use_container_width=True)
                        
                        # Download results
                        csv = result_df.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Rezultate",
                            data=csv,
                            file_name=f"predictions_{selected_model_pred}.csv",
                            mime="text/csv"
                        )
                
                except Exception as e:
                    st.error(f"❌ Eroare: {e}")

# ============================================================================
# Footer
# ============================================================================
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666;">
    <p>🤖 EDA & ML Platform v1.0 | Built with Streamlit & Scikit-learn</p>
</div>
""", unsafe_allow_html=True)
