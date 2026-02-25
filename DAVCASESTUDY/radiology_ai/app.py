from flask import Flask, render_template, request, jsonify
from PIL import Image
import os
import json

from model import predict
from reliability import reliability_check
from triage import triage_decision

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Ensure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        # Check if file was uploaded
        if "file" not in request.files:
            return render_template("index.html", result=None, error="No file selected")
        
        file = request.files["file"]
        if file.filename == "":
            return render_template("index.html", result=None, error="No file selected")
        
        # Save uploaded file
        path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(path)

        # Run prediction pipeline
        try:
            prob, features = predict(path)
            reliability = reliability_check(features)
            decision = triage_decision(prob, reliability)

            result_data = {
                "decision": decision,
                "prob": round(float(prob), 4),
                "prob_pct": round(float(prob) * 100, 1),
                "uncertainty": round(float(reliability["uncertainty"]), 4),
                "distance": round(reliability.get("distance", 0), 4),
                "ood": reliability["ood"],
                "feature_mean": round(reliability.get("feature_mean", 0), 4),
                "activation_ratio": round(reliability.get("activation_ratio", 0), 4)
            }

            return render_template("index.html", result=result_data, error=None)
        except Exception as e:
            return render_template("index.html", result=None, error=f"Error processing image: {str(e)}")

    return render_template("index.html", result=None, error=None)

if __name__ == "__main__":
    app.run(debug=True)
