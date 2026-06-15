import base64
import os
import re
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory

from solver import algebra, basic, calculus

# Add ML pipeline imports
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'ml'))
from equation_recognition import EquationRecognizer

APP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR = os.path.join(APP_ROOT, "frontend")

app = Flask(__name__)

# Initialize ML recognizer (basic + algebra)
try:
    model_path = os.path.join(APP_ROOT, "ml", "diverse_models", "best_model.h5")
    class_mapping_path = os.path.join(APP_ROOT, "data", "class_mapping.txt")
    
    if os.path.exists(model_path) and os.path.exists(class_mapping_path):
        recognizer = EquationRecognizer(model_path, class_mapping_path)
        print("[SUCCESS] ML recognizer initialized successfully (diverse dataset model)")
        print(f"   Model: {model_path}")
    else:
        print("[WARNING] ML model not found - recognition will be disabled")
        print(f"   Looking for: {model_path}")
        recognizer = None
except Exception as e:
    print(f"[ERROR] Failed to initialize ML recognizer: {e}")
    recognizer = None

# Initialize ML recognizer (calculus)
try:
    # Try .keras format first (new), fallback to .h5 (legacy)
    calculus_model_keras = os.path.join(APP_ROOT, "ml", "calculus_models", "best_model.keras")
    calculus_model_h5 = os.path.join(APP_ROOT, "ml", "calculus_models", "best_model.h5")
    calculus_mapping_path = os.path.join(APP_ROOT, "data", "class_mapping_calculus.txt")

    if os.path.exists(calculus_model_keras):
        calculus_model_path = calculus_model_keras
    elif os.path.exists(calculus_model_h5):
        calculus_model_path = calculus_model_h5
    else:
        calculus_model_path = None

    if calculus_model_path and os.path.exists(calculus_mapping_path):
        calculus_recognizer = EquationRecognizer(
            calculus_model_path,
            calculus_mapping_path,
            superscript_bases=['x', 'y', 'e']
        )
        print("[SUCCESS] Calculus ML recognizer initialized successfully")
        print(f"   Model: {calculus_model_path}")
    else:
        print("[WARNING] Calculus ML model not found - calculus recognition will be disabled")
        print(f"   Looking for: {calculus_model_keras} or {calculus_model_h5}")
        calculus_recognizer = None
except Exception as e:
    print(f"[ERROR] Failed to initialize calculus recognizer: {e}")
    calculus_recognizer = None


@app.get("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.get("/<path:path>")
def static_files(path: str):
    return send_from_directory(FRONTEND_DIR, path)


def _decode_base64_data_url(data_url: str) -> bytes:
    # expects: data:image/png;base64,....
    if "," not in data_url:
        raise ValueError("Invalid data URL")
    _, b64 = data_url.split(",", 1)
    return base64.b64decode(b64)


def _bytes_to_grayscale_np(img_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Could not decode image")
    return img


def _solve_by_category(category: str, equation: str) -> dict | None:
    """Dispatch to the right solver. Returns solver dict or None if category has no solver."""
    if category == "algebra":
        return algebra.solve_quadratic(equation)
    if category == "basic":
        return basic.solve_basic(equation)
    if category == "calculus_diff":
        return calculus.solve_differentiation(equation)
    if category == "calculus_int":
        return calculus.solve_integration(equation)
    return None


def _postprocess_calculus_equation(equation: str, category: str) -> str:
    """Normalize calculus recognition output for solver input."""
    eq = equation.replace(" ", "")

    if category == "calculus_diff":
        # Strip leading d/dx if present
        if eq.startswith("d/dx"):
            eq = eq[len("d/dx"):]
        eq = re.sub(r"^d\s*/\s*dx", "", eq)
        eq = eq.strip()
    elif category == "calculus_int":
        # Strip leading integral marker and trailing dx
        eq = re.sub(r"^\u222b", "", eq)
        eq = re.sub(r"^int", "", eq)
        eq = re.sub(r"dx$", "", eq)
        eq = eq.strip()

    return eq


@app.post("/api/solve")
def solve():
    """
    Request:
      - category: basic | algebra | calculus_diff | calculus_int
      - equation: (optional) type equation or provide imageData
      - imageData: base64 data URL from canvas drawing
    Response:
      - equation: detected or typed equation
      - answer: final answer
      - steps: list[str]
    """
    category = (request.form.get("category") or "").strip()
    equation = (request.form.get("equation") or "").strip()

    if category not in {"basic", "algebra", "calculus_diff", "calculus_int"}:
        return jsonify({"error": "Invalid category"}), 400

    # If user typed an equation, run the solver directly (skip image/recognition)
    if equation:
        result = _solve_by_category(category, equation)
        if result is None:
            return jsonify({"error": "Unknown category"}), 400
        if result.get("error"):
            return jsonify({"error": result["error"]}), 400
        return jsonify({
            "category": category,
            "equation": result["equation"],
            "answer": result["answer"],
            "steps": result["steps"],
        })

    # No equation: require image from canvas, recognize equation, then solve
    try:
        image_data = request.form.get("imageData")
        if not image_data:
            return jsonify({"error": "Missing imageData"}), 400
        img_bytes = _decode_base64_data_url(image_data)

        img = _bytes_to_grayscale_np(img_bytes)

        # Choose recognizer by category
        recognizer_to_use = recognizer if category in {"basic", "algebra"} else calculus_recognizer

        # Use ML recognizer if available
        if recognizer_to_use:
            try:
                print(f"🔍 Recognizing equation from canvas...")
                recognition_result = recognizer_to_use.recognize_equation(img)
                detected_equation = recognition_result["equation"]

                if category in {"calculus_diff", "calculus_int"}:
                    detected_equation = _postprocess_calculus_equation(detected_equation, category)
                confidence = recognition_result.get("avg_confidence", 0)
                
                print(f"📝 Detected equation: {detected_equation}")
                print(f"📊 Average confidence: {confidence:.3f}")
                
                # Save recognition visualization
                if "visualization_path" in recognition_result:
                    vis_path = recognition_result["visualization_path"]
                    vis_filename = os.path.basename(vis_path)
                    print(f"🖼️  Visualization saved: {vis_filename}")
                else:
                    vis_filename = None
                
                # If confidence is too low, warn user
                if confidence < 0.5:
                    warning_msg = f"Low confidence recognition ({confidence:.2f}). Consider retyping the equation."
                else:
                    warning_msg = None
                
                # Solve the detected equation
                solver_result = _solve_by_category(category, detected_equation)
                if solver_result is None:
                    # Return what was detected even if solver fails
                    return jsonify({
                        "error": f"Unknown category or invalid equation. Detected: '{detected_equation}' (confidence: {confidence:.2f})",
                        "detected_equation": detected_equation,
                        "confidence": confidence,
                        "warning": "Recognition may be incorrect. Try typing the equation manually."
                    }), 400
                if solver_result.get("error"):
                    # Return what was detected even if solver fails
                    return jsonify({
                        "error": f"{solver_result['error']}. Detected: '{detected_equation}' (confidence: {float(confidence):.2f})",
                        "detected_equation": detected_equation,
                        "confidence": float(confidence),
                        "warning": "Recognition may be incorrect. Try typing the equation manually."
                    }), 400
                
                return jsonify({
                    "category": category,
                    "equation": detected_equation,
                    "answer": solver_result["answer"],
                    "steps": solver_result["steps"],
                    "confidence": float(confidence),
                    "warning": warning_msg,
                    "visualization_image": vis_filename,
                })
                
            except Exception as e:
                print(f"❌ Recognition failed: {e}")
                # Fall back to preprocessing only if recognition fails
                pass
        
        # Fallback: return error if recognizer unavailable
        return jsonify({
            "error": "ML recognizer not available for image recognition. Please type your equation in the text box above."
        }), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)

