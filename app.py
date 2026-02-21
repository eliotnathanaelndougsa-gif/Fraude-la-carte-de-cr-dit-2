"""
=================================================================
APPLICATION DE DÉTECTION DE FRAUDE BANCAIRE
=================================================================
Interface Streamlit pour le déploiement
Version simplifiée

Utilisation:
    streamlit run app.py
=================================================================
"""

# ============================================================================
# IMPORTATION DES LIBRAIRIES
# ============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score
)
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION DE LA PAGE
# ============================================================================

st.set_page_config(
    page_title="🛡️ Détection de Fraude Bancaire",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# STYLE CSS PERSONNALISÉ
# ============================================================================

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    .stApp {
        font-family: 'Inter', sans-serif;
        background-color: #f5f7fa;
    }
    
    /* Texte principal plus visible */
    .stApp p, .stApp li {
        color: #2d3748 !important;
        font-size: 16px;
    }
    
    h1, h2, h3 {
        font-family: 'Inter', sans-serif !important;
        font-weight: 600 !important;
        color: #1a202c !important;
    }
    
    h1 {
        font-size: 2.5rem !important;
        color: #2d3748 !important;
    }
    
    h2 {
        font-size: 1.8rem !important;
        color: #2d3748 !important;
    }
    
    h3 {
        font-size: 1.3rem !important;
        color: #4a5568 !important;
    }
    
    .title-gradient {
        background: linear-gradient(135deg, #2b6cb0 0%, #2c5282 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
    }
    
    .custom-card {
        background: white;
        border-radius: 15px;
        padding: 25px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
        margin-bottom: 20px;
        border: 1px solid #e2e8f0;
    }
    
    .custom-card h2, .custom-card h3 {
        color: #1a202c !important;
    }
    
    .custom-card p {
        color: #4a5568 !important;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #3182ce 0%, #2c5282 100%);
        border-radius: 15px;
        padding: 20px;
        color: white;
        box-shadow: 0 4px 15px rgba(49, 130, 206, 0.3);
    }
    
    .metric-card-success {
        background: linear-gradient(135deg, #38a169 0%, #276749 100%);
        border-radius: 15px;
        padding: 20px;
        color: white;
    }
    
    .metric-card-danger {
        background: linear-gradient(135deg, #e53e3e 0%, #c53030 100%);
        border-radius: 15px;
        padding: 20px;
        color: white;
    }
    
    .stButton>button {
        background: linear-gradient(135deg, #3182ce 0%, #2c5282 100%);
        border: none;
        border-radius: 10px;
        padding: 10px 25px;
        font-weight: 500;
        color: white !important;
    }
    
    .stButton>button:hover {
        background: linear-gradient(135deg, #2c5282 0%, #1a365d 100%);
    }
    
    /* Messages d'alerte */
    .stSuccess {
        background-color: #c6f6d5;
        color: #22543d;
    }
    
    .stWarning {
        background-color: #feebc8;
        color: #744210;
    }
    
    .stInfo {
        background-color: #bee3f8;
        color: #2a4365;
    }
    
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #2d3748;
    }
    
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] h4,
    section[data-testid="stSidebar"] p {
        color: white !important;
    }
    
    section[data-testid="stSidebar"] .stMarkdown {
        color: white !important;
    }
    
    /* Radio buttons */
    .StRadio label {
        color: #2d3748 !important;
        font-weight: 500;
    }
    
    /* Input labels */
    .stNumberInput label,
    .stSlider label {
        color: #2d3748 !important;
        font-weight: 500;
    }
    
    /* Metrics */
    [data-testid="stMetricValue"] {
        color: #2d3748 !important;
        font-size: 1.5rem;
    }
    
    [data-testid="stMetricLabel"] {
        color: #4a5568 !important;
    }
    
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ============================================================================
# FONCTIONS UTILITAIRES
# ============================================================================

def load_data(file_path):
    """Charge le dataset depuis un fichier CSV"""
    df = pd.read_csv(file_path)
    return df

def standardize_amount(df):
    """Standardise la colonne Amount"""
    scaler = RobustScaler()
    df['Amount_Scaled'] = scaler.fit_transform(df['Amount'].values.reshape(-1, 1))
    return df, scaler

def handle_imbalance(X, y, method='SMOTE'):
    """Gère le déséquilibre des classes avec SMOTE"""
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X, y)
    return X_resampled, y_resampled

def train_model(X_train, y_train):
    """Entraîne un modèle Random Forest"""
    model = RandomForestClassifier(
        n_estimators=100, 
        max_depth=10,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    """Évalue le modèle avec plusieurs métriques"""
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred),
        'ROC-AUC': roc_auc_score(y_test, y_pred_proba),
        'Average Precision': average_precision_score(y_test, y_pred_proba)
    }
    
    return metrics, y_pred, y_pred_proba

# ============================================================================
# FONCTION PRINCIPALE DE TRAITEMENT
# ============================================================================

@st.cache_data(show_spinner=False)
def process_data(file_path):
    """Traite les données et entraîne le modèle"""
    
    # 1. Chargement des données
    df = load_data(file_path)
    
    # 2. Distribution des classes
    class_dist = df['Class'].value_counts()
    
    # 3. Standardisation
    df, scaler = standardize_amount(df)
    
    # 4. Préparation des données
    X = df.drop(['Class', 'Time'], axis=1)
    y = df['Class']
    
    # 5. Gestion du déséquilibre
    X_resampled, y_resampled = handle_imbalance(X, y)
    
    # 6. Division train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X_resampled, y_resampled, test_size=0.3, random_state=42, stratify=y_resampled
    )
    
    # 7. Entraînement du modèle
    model = train_model(X_train, y_train)
    
    # 8. Évaluation
    metrics, y_pred, y_pred_proba = evaluate_model(model, X_test, y_test)
    
    # 9. Matrice de confusion
    confusion_mat = confusion_matrix(y_test, y_pred)
    
    return {
        'df': df,
        'class_dist': class_dist,
        'metrics': metrics,
        'confusion_matrix': confusion_mat,
        'model': model,
        'scaler': scaler,
        'X_test': X_test,
        'y_test': y_test,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'X_train': X_train,
        'y_train': y_train
    }

# ============================================================================
# SIDEBAR - CONFIGURATION
# ============================================================================

def create_sidebar():
    """Crée la barre latérale de configuration"""
    
    st.sidebar.markdown("""
    <div style='text-align: center; padding: 20px 0;'>
        <h2 style='color: white; margin: 0;'>🛡️ Configuration</h2>
    </div>
    """, unsafe_allow_html=True)
    
    st.sidebar.markdown("---")
    
    # Upload du fichier
    st.sidebar.markdown("### 📁 Fichier de données")
    uploaded_file = st.sidebar.file_uploader(
        "Télécharger votre fichier CSV",
        type=['csv'],
        help="Format attendu: Time, V1-V28, Amount, Class"
    )
    
    st.sidebar.markdown("---")
    
    # Informations sur le projet
    st.sidebar.markdown("""
    <div style='background: rgba(255,255,255,0.1); border-radius: 10px; padding: 15px;'>
        <h4 style='color: white; margin: 0 0 10px 0;'>📋 Informations</h4>
        <p style='color: rgba(255,255,255,0.8); font-size: 12px; margin: 0;'>
            Cette application utilise des techniques de Machine Learning 
            pour détecter les fraudes aux cartes de crédit.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    return uploaded_file

# ============================================================================
# PAGE D'ACCUEIL
# ============================================================================

def show_homepage():
    """Affiche la page d'accueil"""
    
    st.markdown("""
    <div style='text-align: center; padding: 40px 0;'>
        <h1 style='font-size: 3rem; margin-bottom: 10px;'>
            <span class='title-gradient'>🛡️ Détection de Fraude Bancaire</span>
        </h1>
        <p style='font-size: 1.2rem; color: #666;'>
            Intelligence Artificielle pour protéger vos transactions
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Features
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class='custom-card' style='text-align: center;'>
            <h3 style='color: #667eea;'>📊</h3>
            <h4>Analyse Interactive</h4>
            <p style='color: #666;'>Visualisez vos données en temps réel</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class='custom-card' style='text-align: center;'>
            <h3 style='color: #667eea;'>🤖</h3>
            <h4>ML Avancé</h4>
            <p style='color: #666;'>Algorithmes de Machine Learning</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class='custom-card' style='text-align: center;'>
            <h3 style='color: #667eea;'>📈</h3>
            <h4>Métriques Détaillées</h4>
            <p style='color: #666;'>Évaluation complète des performances</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div class='custom-card' style='text-align: center;'>
            <h3 style='color: #667eea;'>🔮</h3>
            <h4>Prédiction</h4>
            <p style='color: #666;'>Testez avec vos propres données</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Instructions
    st.markdown("""
    <div class='custom-card'>
        <h2>🚀 Comment utiliser</h2>
        <ol style='font-size: 1.1rem; line-height: 2;'>
            <li><strong>Téléchargez un fichier CSV</strong> contenant vos données de transactions</li>
            <li><strong>Analysez les résultats</strong> automatiquement générés</li>
            <li><strong>Testez le modèle</strong> avec de nouvelles transactions</li>
        </ol>
        
        <h3 style='margin-top: 30px;'>📊 Format des données attendu</h3>
        <div style='background: #f8f9fa; padding: 20px; border-radius: 10px;'>
            <code style='font-size: 0.9rem;'>
            Time, V1, V2, V3, ..., V28, Amount, Class
            </code>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ============================================================================
# RÉSULTATS DE L'ANALYSE
# ============================================================================

def show_results(results):
    """Affiche les résultats de l'analyse"""
    
    # Header
    st.markdown("""
    <div style='text-align: center; padding: 20px 0;'>
        <h1 style='font-size: 2.5rem; margin-bottom: 10px;'>
            <span class='title-gradient'>📊 Résultats de l'Analyse</span>
        </h1>
        <p style='font-size: 1.1rem; color: #666;'>
            Configuration: <strong>SMOTE</strong> | Modèle: <strong>Random Forest</strong>
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Métriques principales
    st.markdown("### 🎯 Métriques de Performance")
    
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    
    metrics = results['metrics']
    
    with col1:
        st.metric("Accuracy", f"{metrics['Accuracy']:.2%}", delta=None)
    with col2:
        st.metric("Precision", f"{metrics['Precision']:.2%}", delta=None)
    with col3:
        st.metric("Recall", f"{metrics['Recall']:.2%}", delta=None)
    with col4:
        st.metric("F1-Score", f"{metrics['F1-Score']:.2%}", delta=None)
    with col5:
        st.metric("ROC-AUC", f"{metrics['ROC-AUC']:.4f}", delta=None)
    with col6:
        st.metric("Avg Precision", f"{metrics['Average Precision']:.4f}", delta=None)
    
    st.markdown("---")
    
    # Deux colonnes: Distribution et Matrice de confusion
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### ⚖️ Distribution des Classes")
        
        # Graphique interactif avec Plotly
        fig = go.Figure(data=[
            go.Bar(
                x=['Légitime (0)', 'Fraude (1)'],
                y=results['class_dist'].values,
                marker_color=['#11998e', '#eb3349'],
                text=[f"{results['class_dist'].values[0]} ({results['class_dist'].values[0]/sum(results['class_dist'].values)*100:.2f}%)",
                      f"{results['class_dist'].values[1]} ({results['class_dist'].values[1]/sum(results['class_dist'].values)*100:.2f}%)"],
                textposition='auto'
            )
        ])
        
        fig.update_layout(
            title="Distribution des transactions",
            xaxis_title="Classe",
            yaxis_title="Nombre de transactions",
            template="plotly_white",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 🔢 Matrice de Confusion")
        
        # Matrice de confusion interactive
        cm = results['confusion_matrix']
        
        fig = go.Figure(data=go.Heatmap(
            z=cm,
            x=['Prédit: Légitime', 'Prédit: Fraude'],
            y=['Réel: Légitime', 'Réel: Fraude'],
            colorscale='Blues',
            text=cm,
            texttemplate='%{text}',
            textfont={"size": 20},
            showscale=False
        ))
        
        fig.update_layout(
            title="Matrice de Confusion",
            template="plotly_white",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Courbes ROC et Precision-Recall
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📉 Courbe ROC")
        
        fpr, tpr, _ = roc_curve(results['y_test'], results['y_pred_proba'])
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr,
            mode='lines',
            name=f'ROC (AUC = {metrics["ROC-AUC"]:.4f})',
            line=dict(color='#667eea', width=3)
        ))
        
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode='lines',
            name='Aléatoire',
            line=dict(color='#eb3349', width=2, dash='dash')
        ))
        
        fig.update_layout(
            title="Courbe ROC",
            xaxis_title="Taux de Faux Positifs",
            yaxis_title="Taux de Vrais Positifs",
            template="plotly_white",
            height=400,
            legend=dict(x=0.7, y=0.1)
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 📊 Courbe Precision-Rappel")
        
        precision_curve, recall_curve, _ = precision_recall_curve(results['y_test'], results['y_pred_proba'])
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=recall_curve, y=precision_curve,
            mode='lines',
            name=f'PR (AP = {metrics["Average Precision"]:.4f})',
            line=dict(color='#38ef7d', width=3)
        ))
        
        fig.update_layout(
            title="Courbe Precision-Rappel",
            xaxis_title="Recall (Rappel)",
            yaxis_title="Precision",
            template="plotly_white",
            height=400,
            legend=dict(x=0.7, y=1)
        )
        
        st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# SECTION PRÉDICTION
# ============================================================================

def show_prediction_section(results):
    """Section pour tester le modèle avec de nouvelles données"""
    
    st.markdown("""
    <div class='custom-card'>
        <h2>🔮 Test de Prédiction</h2>
        <p>Entrez les caractéristiques d'une transaction pour vérifier si elle est frauduleuse</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Formulaire de saisie simplifié
    st.markdown("### 📝 Caractéristiques de la Transaction")
    
    col1, col2 = st.columns(2)
    
    with col1:
        amount = st.number_input("Montant (Amount)", min_value=0.0, value=100.0, step=1.0)
        
        # Features V1-V14
        v_values = []
        for i in range(1, 15):
            v = st.slider(f"V{i}", -10.0, 10.0, 0.0, 0.1)
            v_values.append(v)
    
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Features V15-V28
        for i in range(15, 29):
            v = st.slider(f"V{i}", -10.0, 10.0, 0.0, 0.1)
            v_values.append(v)
    
    # Bouton de prédiction
    if st.button("🔍 Vérifier la Transaction", type="primary"):
        try:
            scaler = results.get('scaler')
            feature_columns = results['X_train'].columns.tolist()
            
            # Préparer les données
            input_data = {}
            
            for i, v in enumerate(v_values):
                input_data[f'V{i+1}'] = [v]
            
            input_data['Amount'] = [amount]
            
            input_df = pd.DataFrame(input_data)
            
            # Ajouter Amount_Scaled
            if scaler is not None:
                amount_scaled = scaler.transform([[amount]])[0][0]
            else:
                from sklearn.preprocessing import RobustScaler
                default_scaler = RobustScaler()
                default_scaler.fit(results['X_train']['Amount'].values.reshape(-1, 1))
                amount_scaled = default_scaler.transform([[amount]])[0][0]
            
            input_df['Amount_Scaled'] = [amount_scaled]
            
            # S'assurer que les colonnes sont dans le bon ordre
            input_df = input_df[feature_columns]
            
            # Faire la prédiction
            features_array = input_df.values
            prediction = results['model'].predict(features_array)[0]
            proba = results['model'].predict_proba(features_array)[0]
            
            # Afficher le résultat
            st.markdown("---")
            
            if prediction == 1:
                st.markdown("""
                <div style='background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%); 
                            border-radius: 15px; padding: 30px; text-align: center; color: white;'>
                    <h1 style='margin: 0;'>⚠️ ALERTE FRAUDE!</h1>
                    <p style='font-size: 1.2rem;'>Cette transaction semble être une FRAUDE</p>
                    <p style='font-size: 2rem; font-weight: bold;'>Probabilité: {:.1f}%</p>
                </div>
                """.format(proba[1] * 100), unsafe_allow_html=True)
            else:
                st.markdown("""
                <div style='background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%); 
                            border-radius: 15px; padding: 30px; text-align: center; color: white;'>
                    <h1 style='margin: 0;'>✅ Transaction Légitime</h1>
                    <p style='font-size: 1.2rem;'>Cette transaction semble être AUTHENTIFIÉE</p>
                    <p style='font-size: 2rem; font-weight: bold;'>Probabilité: {:.1f}%</p>
                </div>
                """.format(proba[0] * 100), unsafe_allow_html=True)
                
        except Exception as e:
            st.error(f"Erreur lors de la prédiction: {str(e)}")
            st.info("Veuillez vous assurer que les données sont correctement formatées.")

# ============================================================================
# PIED DE PAGE
# ============================================================================

def show_footer():
    """Affiche le pied de page"""
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; padding: 20px; color: #666;'>
        <p>🛡️ <strong>Détection de Fraude Bancaire</strong> - Application de Machine Learning</p>
        <p style='font-size: 0.9rem;'>Déployé avec Streamlit</p>
    </div>
    """, unsafe_allow_html=True)

# ============================================================================
# FONCTION PRINCIPALE
# ============================================================================

def main():
    """Fonction principale de l'application"""
    
    # Créer la sidebar
    uploaded_file = create_sidebar()
    
    # Navigation principale
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🧭 Navigation")
    
    page = st.sidebar.radio(
        "Aller vers:",
        ["Accueil", "Analyse", "Prédiction"]
    )
    
    # Gestion du fichier et des résultats
    results = None
    
    # Chemin du fichier par défaut
    default_file = "creditcard_reduced.csv"
    
    if uploaded_file is not None:
        # Utiliser le fichier téléchargé par l'utilisateur
        with st.spinner('🔄 Traitement des données et entraînement du modèle...'):
            results = process_data(uploaded_file)
        st.success('✅ Modèle entraîné avec succès!')
    else:
        # Essayer de charger le fichier par défaut
        try:
            with st.spinner('🔄 Chargement du fichier de données par défaut...'):
                results = process_data(default_file)
            st.info(f'📁 Fichier par défaut "{default_file}" chargé automatiquement')
        except FileNotFoundError:
            st.warning(f'⚠️ Aucun fichier chargé. Veuillez télécharger un fichier CSV.')
    
    # Affichage selon la page sélectionnée
    if page == "Accueil":
        if results is None:
            show_homepage()
        else:
            st.markdown("""
            <div style='text-align: center; padding: 20px;'>
                <h1 style='font-size: 2.5rem;'>
                    <span class='title-gradient'>🛡️ Détection de Fraude Bancaire</span>
                </h1>
                <p style='font-size: 1.2rem; color: #666;'>
                    Votre modèle est prêt! Cliquez sur "Analyse" pour voir les résultats complets.
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("### 🎯 Aperçu des Performances")
            col1, col2, col3, col4 = st.columns(4)
            metrics = results['metrics']
            
            with col1:
                st.metric("Accuracy", f"{metrics['Accuracy']:.2%}")
            with col2:
                st.metric("Recall", f"{metrics['Recall']:.2%}")
            with col3:
                st.metric("F1-Score", f"{metrics['F1-Score']:.2%}")
            with col4:
                st.metric("ROC-AUC", f"{metrics['ROC-AUC']:.4f}")
            
            st.markdown("---")
            st.info("📊 Utilisez la navigation latérale pour voir l'analyse complète ou tester des prédictions.")
    
    elif page == "Analyse":
        if results is not None:
            show_results(results)
        else:
            st.warning("⚠️ Veuillez d'abord télécharger un fichier de données dans la barre latérale.")
            show_homepage()
    
    elif page == "Prédiction":
        if results is not None:
            show_prediction_section(results)
        else:
            st.warning("⚠️ Veuillez d'abord télécharger un fichier de données dans la barre latérale.")
            show_homepage()
    
    show_footer()


if __name__ == "__main__":
    main()
