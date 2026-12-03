"""Write exact package versions from THIS environment into requirements.txt.

Run once before deploying:   python pin_requirements.py
Why: saved scikit-learn / XGBoost models only load reliably with the same library versions
they were trained with, and online hosts otherwise install the newest versions.
"""
from importlib.metadata import version

PACKAGES = ["pandas", "numpy", "scikit-learn", "xgboost", "sqlalchemy", "joblib", "matplotlib",
            "seaborn", "plotly", "streamlit", "pytest"]

lines = [f"{p}=={version(p)}" for p in PACKAGES]
with open("requirements.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
print("requirements.txt now contains:\n" + "\n".join(lines))
