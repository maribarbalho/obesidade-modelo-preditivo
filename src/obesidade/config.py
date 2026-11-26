"""Constantes do projeto: caminhos, variáveis e rótulos."""

from pathlib import Path

SEED = 42

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "obesity.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

TARGET = "Obesity"

# Níveis do alvo em ordem crescente de IMC.
LEVELS = [
    "Insufficient_Weight",
    "Normal_Weight",
    "Overweight_Level_I",
    "Overweight_Level_II",
    "Obesity_Type_I",
    "Obesity_Type_II",
    "Obesity_Type_III",
]
LEVEL_LABELS_PT = {
    "Insufficient_Weight": "Abaixo do peso",
    "Normal_Weight": "Peso normal",
    "Overweight_Level_I": "Sobrepeso I",
    "Overweight_Level_II": "Sobrepeso II",
    "Obesity_Type_I": "Obesidade I",
    "Obesity_Type_II": "Obesidade II",
    "Obesity_Type_III": "Obesidade III",
}
OBESITY_LEVELS = {"Obesity_Type_I", "Obesity_Type_II", "Obesity_Type_III"}

# Respostas do questionário que, no original, eram inteiras (escala).
SURVEY_SCALE_COLS = ["FCVC", "NCP", "CH2O", "FAF", "TUE"]

# Variáveis que entram no modelo. Peso (Weight) fica de fora porque o alvo é
# derivado do IMC (peso / altura²): com ele o problema vira uma fórmula.
# TUE fica de fora, como no estudo original (escala sem documentação clara).
NUMERIC = ["Age", "Height"]
ORDINAL = {
    "FCVC": [1, 2, 3],
    "NCP": [1, 2, 3, 4],
    "CH2O": [1, 2, 3],
    "FAF": [0, 1, 2, 3],
    "CAEC": ["no", "Sometimes", "Frequently", "Always"],
    "CALC": ["no", "Sometimes", "Frequently", "Always"],
}
BINARY = {
    "Gender": ["Male", "Female"],
    "family_history": ["no", "yes"],
    "FAVC": ["no", "yes"],
    "SMOKE": ["no", "yes"],
    "SCC": ["no", "yes"],
}
NOMINAL = ["MTRANS"]
FEATURES = NUMERIC + list(ORDINAL) + list(BINARY) + NOMINAL

# Perguntas do questionário (para o app e a documentação).
QUESTIONS_PT = {
    "Gender": "Gênero",
    "Age": "Idade",
    "Height": "Altura (m)",
    "family_history": "Algum familiar tem ou teve excesso de peso?",
    "FAVC": "Come alimentos muito calóricos com frequência?",
    "FCVC": "Costuma comer vegetais nas refeições?",
    "NCP": "Quantas refeições principais faz por dia?",
    "CAEC": "Come entre as refeições?",
    "SMOKE": "Fuma?",
    "CH2O": "Quanta água bebe por dia?",
    "SCC": "Monitora as calorias que ingere?",
    "FAF": "Com que frequência pratica atividade física?",
    "CALC": "Com que frequência bebe álcool?",
    "MTRANS": "Meio de transporte habitual",
}
