import os
import sys
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.dataset_loader import get_breizhcrops_dataloaders, get_numpy_data_from_loader


def load_and_prepare_data():
    train_loader, val_loader = get_breizhcrops_dataloaders(batch_size=128)
    X_train, y_train = get_numpy_data_from_loader(train_loader, max_batches=None)
    X_val, y_val = get_numpy_data_from_loader(val_loader, max_batches=None)

    return X_train, y_train, X_val, y_val 

def train_model(X_train, y_train):
    model = RandomForestClassifier(n_estimators=100,
                                   random_state=42,
                                   n_jobs=-1)
    model.fit(X_train, y_train)
    return model

def save_model(model, filepath="models/rf_baseline.pkl"):
    with open(filepath, 'wb') as file:
        pickle.dump(model, file)

def main():
    print("Incepem antrenarea...")
    X_train, y_train, X_val, y_val = load_and_prepare_data()
    
    model_antrenat = train_model(X_train, y_train)
    
    predictii = model_antrenat.predict(X_val)
    acuratete = accuracy_score(y_val, predictii)
    print(f"Acuratetea modelului este: {acuratete * 100}%")
    
    save_model(model_antrenat)
    print("Modelul a fost salvat cu succes!")

if __name__ == "__main__":
    main()