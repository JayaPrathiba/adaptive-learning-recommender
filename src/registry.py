"""Finds whichever model files have been merged, so the project runs at every stage."""
import importlib
import importlib.util

FILES = {"KNN": "knn", "Logistic Regression": "logreg", "Decision Tree": "tree", "Random Forest": "forest"}
MODELS = {
    name: importlib.import_module(f"src.models.{module}")
    for name, module in FILES.items()
    if importlib.util.find_spec(f"src.models.{module}")
}
