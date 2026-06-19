"""Flask application factory + blueprints registration."""

from __future__ import annotations

import traceback
from flask import Flask, jsonify, request

from .expression import ExpressionError
from .linalg import LinAlgError
from .calculus import NumericError
from .analysis import DataError
from .api import linalg_api, calculus_api, analysis_api


def create_app() -> Flask:
    app = Flask(__name__)

    # Pretty JSON not strictly required; keep defaults.
    app.config["JSON_SORT_KEYS"] = False

    @app.errorhandler(ExpressionError)
    def _handle_expr(err):
        return jsonify({"ok": False, "error": "ExpressionError", "message": str(err)}), 400

    @app.errorhandler(LinAlgError)
    def _handle_linalg(err):
        return jsonify({"ok": False, "error": "LinAlgError", "message": str(err)}), 400

    @app.errorhandler(NumericError)
    def _handle_numeric(err):
        return jsonify({"ok": False, "error": "NumericError", "message": str(err)}), 400

    @app.errorhandler(DataError)
    def _handle_data(err):
        return jsonify({"ok": False, "error": "DataError", "message": str(err)}), 400

    @app.errorhandler(ValueError)
    def _handle_value(err):
        return jsonify({"ok": False, "error": "ValueError", "message": str(err)}), 400

    @app.errorhandler(KeyError)
    def _handle_key(err):
        return jsonify({"ok": False, "error": "MissingField", "message": f"missing field: {err}"}), 400

    @app.errorhandler(TypeError)
    def _handle_type(err):
        return jsonify({"ok": False, "error": "TypeError", "message": str(err)}), 400

    @app.errorhandler(500)
    def _handle_500(err):
        return jsonify({
            "ok": False,
            "error": "InternalError",
            "message": str(err),
            "trace": traceback.format_exc(),
        }), 500

    @app.get("/")
    def index():
        return jsonify({
            "ok": True,
            "service": "mercury-numerical",
            "endpoints": [
                "/health",
                "/api/linalg/solve",
                "/api/linalg/determinant",
                "/api/linalg/inverse",
                "/api/linalg/lu",
                "/api/linalg/qr",
                "/api/linalg/cholesky",
                "/api/linalg/eigen",
                "/api/calculus/integrate",
                "/api/calculus/root",
                "/api/calculus/ode",
                "/api/calculus/ode_system",
                "/api/calculus/nonlinear_system",
                "/api/analysis/polyfit",
                "/api/analysis/interpolate",
                "/api/analysis/stats",
                "/api/analysis/fft",
                "/api/analysis/ifft",
            ],
        })

    @app.get("/health")
    def health():
        return jsonify({"ok": True})

    app.register_blueprint(linalg_api.bp, url_prefix="/api/linalg")
    app.register_blueprint(calculus_api.bp, url_prefix="/api/calculus")
    app.register_blueprint(analysis_api.bp, url_prefix="/api/analysis")

    return app
