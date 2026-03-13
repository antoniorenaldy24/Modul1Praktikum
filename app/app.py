import streamlit as st
import logging
from pathlib import Path
from typing import Dict, Any, Tuple
import pandas as pd
import joblib

from sklearn.tree import export_text

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

class InferenceEngine:
    @classmethod
    @st.cache_resource(show_spinner="Memuat Model ke Memori...")
    def _get_cached_model(cls, model_name: str) -> Any:
        model_path = MODELS_DIR / model_name
        if not model_path.exists():
            logger.error(f"Model artifact not found: {model_path}")
            raise FileNotFoundError(f"Model {model_name} tidak ditemukan. Jalankan training pipeline terlebih dahulu.")
        logger.info(f"Loading artifact from disk: {model_name}")
        return joblib.load(model_path)

    def __init__(self):
        self.models = {
            "Diabetes_Decision Tree": self._get_cached_model("diabetes_dt.joblib"),
            "Diabetes_Random Forest": self._get_cached_model("diabetes_rf.joblib"),
            "Kardiovaskular_Decision Tree": self._get_cached_model("heart_dt.joblib"),
            "Kardiovaskular_Random Forest": self._get_cached_model("heart_rf.joblib")
        }

    def _get_model(self, disease: str, model_type: str):
        key = f"{disease}_{model_type}"
        return self.models[key]

    def predict(self, disease: str, model_type: str, features: Dict[str, float]) -> Tuple[int, float]:
        model = self._get_model(disease, model_type)
        df = pd.DataFrame([features])
        prediction = model.predict(df)[0]
        probability = model.predict_proba(df)[0][1] 
        return int(prediction), float(probability)

    def explain_dt(self, disease: str, model_type: str) -> str:
        model = self._get_model(disease, model_type)
        classifier = model.named_steps['classifier']
        
        if disease == "Diabetes":
            feature_names = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 
                             'Pregnancies', 'DiabetesPedigreeFunction', 'Age']
        else:
            feature_names = ['Age', 'Sex', 'Resting BP', 'Cholesterol']
            
        tree_rules = export_text(classifier, feature_names=feature_names)
        return tree_rules

    def explain_rf(self, disease: str, model_type: str) -> pd.DataFrame:
        """
        Extract Feature Importances for Random Forest.
        """
        model = self._get_model(disease, model_type)
        classifier = model.named_steps['classifier']
        importances = classifier.feature_importances_
        
        if disease == "Diabetes":
            feature_names = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 
                             'Pregnancies', 'DiabetesPedigreeFunction', 'Age']
        else:
            feature_names = ['Age', 'Sex', 'Resting BP', 'Cholesterol']
            
        df = pd.DataFrame({'Kepentingan': importances}, index=feature_names)
        return df


def render_diabetes_form(engine: InferenceEngine, model_type: str) -> None:
    st.header("⚕️ Matriks Diagnostik Diabetes")
    st.markdown("Masukkan data biometrik dan demografis pasien untuk evaluasi prediksi.")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        with st.container(border=True):
            st.subheader("📝 Data Biometrik Pasien")
            with st.form("diabetes_form"):
                tab1, tab2 = st.tabs(["👤 Demografi", "🔬 Tes Klinis"])
                with tab1:
                    pregnancies = st.number_input("Kehamilan (Pregnancies)", min_value=0, max_value=25, value=1)
                    age = st.number_input("Usia (Age)", min_value=1, max_value=120, value=30)
                    dpf = st.slider("Fungsi Silsilah Diabetes (DPF)", min_value=0.0, max_value=3.0, value=0.5, step=0.01)
                with tab2:
                    glucose = st.slider("Glukosa (mg/dL)", min_value=0.0, max_value=300.0, value=100.0)
                    bp = st.slider("Tekanan Darah (mm Hg)", min_value=0.0, max_value=200.0, value=70.0)
                    skin = st.slider("Ketebalan Kulit (mm)", min_value=0.0, max_value=120.0, value=20.0)
                    insulin = st.slider("Insulin (IU/mL)", min_value=0.0, max_value=1000.0, value=79.0)
                    bmi = st.slider("Indeks Massa Tubuh (BMI)", min_value=0.0, max_value=80.0, value=25.0)
                
                submitted = st.form_submit_button("Mulai Analisis Diagnostik 🚀")
                
    with col2:
        with st.container(border=True):
            st.subheader("📊 Hasil Inferensi")
            if submitted:
                features = {
                    "Pregnancies": float(pregnancies),
                    "Glucose": float(glucose),
                    "BloodPressure": float(bp),
                    "SkinThickness": float(skin),
                    "Insulin": float(insulin),
                    "BMI": float(bmi),
                    "DiabetesPedigreeFunction": float(dpf),
                    "Age": float(age)
                }
                
                with st.spinner("Memproses data biometrik..."):
                    try:
                        pred, prob = engine.predict("Diabetes", model_type, features)
                        
                        if pred == 1:
                            st.error("⚠️ Berisiko: Terdeteksi Risiko Tinggi Diabetes.")
                        else:
                            st.success("✅ Aman: Risiko Diabetes Rendah.")
                            
                        st.metric(label="Tingkat Keyakinan Diagnosa", value=f"{prob*100:.2f}%" if pred == 1 else f"{(1-prob)*100:.2f}%")
                        
                        with st.expander("🔍 Bagaimana AI Mencapai Kesimpulan Ini"):
                            if model_type == "Decision Tree":
                                st.markdown("### Alur Keputusan Logika")
                                st.markdown("Jalur logika yang digunakan oleh model Decision Tree untuk mencapai hasil diagnosis spesifik untuk pasien ini.")
                                tree_text = engine.explain_dt("Diabetes", model_type)
                                st.code(tree_text, language="text")
                            else:
                                st.markdown("### Grafik Kepentingan Fitur")
                                st.markdown("Parameter yang paling mempengaruhi diagnosa Anda dalam model Random Forest secara keseluruhan.")
                                df_importances = engine.explain_rf("Diabetes", model_type)
                                st.bar_chart(df_importances)
                            
                    except Exception as e:
                        st.error(f"Kegagalan inferensi: {e}")
            else:
                st.info("Menunggu data pasien. Isi formulir lalu klik 'Mulai Analisis'.")


def render_heart_form(engine: InferenceEngine, model_type: str) -> None:
    st.header("🫀 Pusat Telemetri Kardiovaskular")
    st.markdown("Masukkan nilai telemetri kardiovaskular pasien.")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        with st.container(border=True):
            st.subheader("📝 Input Telemetri")
            with st.form("heart_form"):
                tab1, tab2 = st.tabs(["👤 Demografi", "🔬 Tanda Vital"])
                with tab1:
                    age = st.number_input("Usia (Age)", min_value=1, max_value=120, value=50)
                    sex = st.selectbox("Jenis Kelamin", options=[0, 1], format_func=lambda x: "Pria" if x == 1 else "Wanita")
                with tab2:
                    bp = st.slider("Tekanan Darah Istirahat (Resting BP)", min_value=0.0, max_value=250.0, value=120.0)
                    cholestrol = st.slider("Kolesterol (Cholesterol)", min_value=0.0, max_value=600.0, value=200.0)
                    
                submitted = st.form_submit_button("Mulai Analisis Kardiovaskular 🚀")
                
    with col2:
        with st.container(border=True):
            st.subheader("📊 Hasil Inferensi")
            if submitted:
                features = {
                    "age": float(age),
                    "sex": float(sex),
                    "BP": float(bp),
                    "cholestrol": float(cholestrol)
                }
                
                with st.spinner("Menganalisis rekam telemetri..."):
                    try:
                        pred, prob = engine.predict("Kardiovaskular", model_type, features)
                        
                        if pred == 1:
                            st.error("⚠️ Berisiko: Terdeteksi Risiko Tinggi Kardiovaskular.")
                        else:
                            st.success("✅ Aman: Pembacaan Kardiovaskular Normal.")
                            
                        st.metric(label="Tingkat Keyakinan Diagnosa", value=f"{prob*100:.2f}%" if pred == 1 else f"{(1-prob)*100:.2f}%")
                        
                        with st.expander("🔍 Bagaimana AI Mencapai Kesimpulan Ini"):
                            if model_type == "Decision Tree":
                                st.markdown("### Alur Keputusan Logika")
                                st.markdown("Jalur logika yang digunakan oleh model Decision Tree untuk mencapai hasil diagnosis spesifik untuk pasien ini.")
                                tree_text = engine.explain_dt("Kardiovaskular", model_type)
                                st.code(tree_text, language="text")
                            else:
                                st.markdown("### Grafik Kepentingan Fitur")
                                st.markdown("Parameter yang paling mempengaruhi diagnosa Anda dalam model Random Forest secara keseluruhan.")
                                df_importances = engine.explain_rf("Kardiovaskular", model_type)
                                st.bar_chart(df_importances)
                            
                    except Exception as e:
                        st.error(f"Kegagalan inferensi: {e}")
            else:
                st.info("Menunggu data telemetri. Isi formulir lalu klik 'Mulai Analisis'.")

def main():
    st.set_page_config(page_title="Medical AI Omega", page_icon="⚕️", layout="wide")
    
    st.sidebar.title("⚙️ Pengaturan Global")
    st.sidebar.markdown("---")
    
    disease = st.sidebar.selectbox("🩺 Pilih Penyakit", ["Diabetes", "Kardiovaskular"])
    model_type = st.sidebar.selectbox("🧠 Pilih Model", ["Decision Tree", "Random Forest"])
        
    st.sidebar.markdown("---")
    res = st.sidebar.expander("📖 Panduan Pengguna")
    res.markdown('''
**Cara Menggunakan Medical AI Omega:**
1. Pilih **Penyakit** yang ingin diperiksa pada menu samping.
2. Pilih **Model Pembelajaran Mesin (AI)** yang akan digunakan.
3. Isi parameter biometrik pada dashboard utama.
4. Klik tombol pemicu untuk mendapatkan prediksi.
5. Buka tab **'Bagaimana AI Mencapai Kesimpulan Ini'** untuk memahami logika pengambilan keputusan oleh model.
    ''')
    
    try:
        engine = InferenceEngine()
    except Exception as e:
        st.error(f"Kesalahan Inisialisasi Mesin Inferensi: {e}")
        st.stop()

    if disease == "Diabetes":
        render_diabetes_form(engine, model_type)
    elif disease == "Kardiovaskular":
        render_heart_form(engine, model_type)

if __name__ == "__main__":
    main()
