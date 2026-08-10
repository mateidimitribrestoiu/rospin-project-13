import os
import sys
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.dataset_loader import get_breizhcrops_dataloaders, get_numpy_data_from_loader

def load_and_prepare_data():
    print("Loading data...")
    train_loader, val_loader = get_breizhcrops_dataloaders(batch_size=128)
    X_train, y_train = get_numpy_data_from_loader(train_loader, max_batches=None)
    X_val, y_val = get_numpy_data_from_loader(val_loader, max_batches=None)
    
    return X_train, y_train, X_val, y_val 

def train_model_simple(X_train, y_train):
    print(f"Training Simple Random Forest on {len(X_train)} parcels...")
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    return model

def train_model_grid_search(X_train, y_train):
    print(f"Starting Grid Search on {len(X_train)} parcels...")
    param_grid = {
        'n_estimators': [50, 100],
        'max_depth': [10, None]
    }
    rf = RandomForestClassifier(random_state=42)
    grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=3, n_jobs=-1, verbose=2)
    grid_search.fit(X_train, y_train)
    
    print(f"\nBest parameters found: {grid_search.best_params_}")
    return grid_search.best_estimator_

def save_model(model, filepath="models/rf_baseline.pkl"):
    with open(filepath, 'wb') as file:
        pickle.dump(model, file)

def main():
    print("=== STARTING BASELINE PIPELINE ===")
    X_train, y_train, X_val, y_val = load_and_prepare_data()
    
    model_antrenat = train_model_grid_search(X_train, y_train)
    
    print("\nMaking predictions on the validation set...")
    predictii = model_antrenat.predict(X_val)
    acuratete = accuracy_score(y_val, predictii)
    print(f"Model accuracy is: {acuratete * 100:.2f}%")
    
    save_model(model_antrenat)
    print("=== PIPELINE SUCCESSFULLY COMPLETED ===")

if __name__ == "__main__":
    main()
    