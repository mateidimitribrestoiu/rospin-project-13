import os
import sys
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.dataset_loader import get_breizhcrops_dataloaders, get_numpy_data_from_loader


def load_and_prepare_data():
    # TODO: Foloseste get_breizhcrops_dataloaders din dataset_loader.py
    # TODO: Transforma in NumPy cu get_numpy_data_from_loader
    # TODO: Returneaza X_train, y_train, X_val, y_val
    pass

def train_model(X_train, y_train):
    # TODO: Initializeaza RandomForestClassifier
    # TODO: Antreneaza modelul cu fit(X_train, y_train)
    # TODO: Returneaza modelul antrenat
    pass

def save_model(model, filepath):
    # TODO: Salveaza modelul ca fisier .pkl
    pass

def main():
    # TODO: 1. Apeleaza load_and_prepare_data()
    # TODO: 2. Apeleaza train_model()
    # TODO: 3. Fa o predictie simpla pentru validare (accuracy_score)
    # TODO: 4. Apeleaza save_model()
    pass

if __name__ == "__main__":
    main()