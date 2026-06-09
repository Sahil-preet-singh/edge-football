import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
from pathlib import Path

def train_formation_modell(csv_pfad, modell_output_pfad):
    print("Lade geometrisches Dataset...")
    daten_df = pd.read_csv(csv_pfad)
    
    daten_df = daten_df.fillna(-1)
    
    X_daten = daten_df.drop('formation', axis=1)
    y_labels = daten_df['formation']
    
    X_train, X_test, y_train, y_test = train_test_split(X_daten, y_labels, test_size=0.2, random_state=42)
    
    print("Trainiere Random Forest Modell...")
    rf_modell = RandomForestClassifier(n_estimators=100, random_state=42)
    
    rf_modell.fit(X_train, y_train)
    
    vorhersagen = rf_modell.predict(X_test)
    genauigkeit = accuracy_score(y_test, vorhersagen)
    
    print("\nTraining abgeschlossen.")
    print(f"Genauigkeit (Accuracy): {genauigkeit * 100:.2f}%\n")
    print("Klassifikationsbericht:")
    print(classification_report(y_test, vorhersagen))
    
    joblib.dump(rf_modell, modell_output_pfad)
    print(f"Modell gespeichert in: {modell_output_pfad}")

if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent.parent
    CSV_FILE = BASE_DIR / "dataset_formationen.csv"
    OUTPUT_MODEL = BASE_DIR / "models" / "formationerkennung" / "weights" / "tactics_brain.joblib"
    
    if not CSV_FILE.exists():
        print(f"Error: Datei nicht gefunden {CSV_FILE}")
    else:
        train_formation_modell(CSV_FILE, OUTPUT_MODEL)