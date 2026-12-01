"""Flask API i serwowanie frontendu (kontener ``web``).

API wczytuje gotowe artefakty z ``models/`` (zbudowane przez ``train.py``),
nie trenuje niczego przy starcie. Oprocz rekomendacji udostepnia panel metryk
z ``reports/results.json``, feedback (lubie / nie lubie) oraz test A/B.

Uruchomienie:
    python train.py && python app.py      # http://localhost:8000
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request, send_from_directory

import db
import train as train_module
from hybrid import HybridRecommender

BASE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = BASE_DIR / "reports"
RESULTS_FILE = REPORTS_DIR / "results.json"

#: warianty testu A/B: A = pelna hybryda, B = sam collaborative filtering
AB_VARIANTS = {
    "A": {"label": "Hybryda", "use_content": True, "use_cf": True, "use_popularity": True},
    "B": {"label": "Sam CF", "use_content": False, "use_cf": True, "use_popularity": False},
}

ENGINES = {
    "hybrid": {"use_content": True, "use_cf": True, "use_popularity": True},
    "content": {"use_content": True, "use_cf": False, "use_popularity": False},
    "cf": {"use_content": False, "use_cf": True, "use_popularity": False},
    "popularity": {"use_content": False, "use_cf": False, "use_popularity": True},
}


def create_app(model_path: Path | str | None = None, db_path: Path | str | None = None) -> Flask:
    app = Flask(__name__, static_folder="static", template_folder="templates")

    bundle = train_module.load_model(model_path or train_module.MODEL_FILE)
    movies = bundle["movies"]
    defaults = bundle["defaults"]
    meta = bundle["meta"]

    model = HybridRecommender(
        content=bundle["content"],
        cf=bundle["cf"],
        popularity=bundle["popularity"],
        movies=movies,
        weight=float(defaults.get("weight", 0.3)),
        popularity_weight=float(defaults.get("popularity_weight", 0.10)),
    )
    catalog = movies.to_dict(orient="records")
    titles = {int(row["movieId"]): row["title"] for row in catalog}

    conn = db.connect(db_path)
    db.init_db(conn)

    # ------------------------------------------------------------- pomocnicze
    def configure(engine: str, weight: float | None, flags: dict[str, Any] | None = None) -> None:
        """Ustawia silnik i wagi hybrydy przed pojedynczym zapytaniem."""
        settings = dict(ENGINES.get(engine, ENGINES["hybrid"]))
        if flags:
            settings.update({k: v for k, v in flags.items() if k.startswith("use_")})
        model.use_content = bool(settings["use_content"])
        model.use_cf = bool(settings["use_cf"])
        model.use_popularity = bool(settings["use_popularity"])
        model.weight = float(defaults.get("weight", 0.3)) if weight is None else max(0.0, min(1.0, weight))

    def variant_for(user_id: int) -> str:
        """Stale przypisanie wariantu A/B - ten sam uzytkownik zawsze widzi to samo."""
        digest = hashlib.md5(str(int(user_id)).encode()).hexdigest()
        variant = "A" if int(digest, 16) % 2 == 0 else "B"
        return db.assign_variant(conn, int(user_id), variant)

    def recommendations(user_id: int, count: int, explain: bool = True) -> list[dict[str, Any]]:
        """Rekomendacje dla uzytkownika z CSV albo nowego (cold start z bazy)."""
        liked = db.get_new_user(conn, user_id)
        feedback = db.feedback_for_user(conn, user_id)
        disliked = [movie for movie, value in feedback.items() if value < 0]

        if liked is not None:                     # nowy uzytkownik: profil z wyborow
            extra_likes = [movie for movie, value in feedback.items() if value > 0]
            return model.recommend(
                liked=liked + extra_likes,
                n=count,
                exclude=disliked,
                exclude_seen=False,
                explain=explain,
            )
        return model.recommend(user_id=int(user_id), n=count, exclude=disliked, explain=explain)

    def float_arg(name: str) -> float | None:
        raw = request.args.get(name)
        if raw is None or raw == "":
            return None
        try:
            return float(raw)
        except ValueError:
            return None

    # ------------------------------------------------------------------ widoki
    @app.get("/")
    def index() -> Any:
        return send_from_directory(BASE_DIR / "templates", "index.html")

    @app.get("/static/<path:filename>")
    def static_files(filename: str) -> Any:
        return send_from_directory(BASE_DIR / "static", filename)

    @app.get("/reports/<path:filename>")
    def report_files(filename: str) -> Any:
        """Wykresy PNG z ewaluacji - pokazywane w panelu metryk."""
        return send_from_directory(REPORTS_DIR, filename)

    # --------------------------------------------------------------------- API
    @app.get("/api/health")
    def health() -> Any:
        return jsonify({"status": "ok", "model": meta, "feedback": db.feedback_count(conn)})

    @app.get("/api/users")
    def users() -> Any:
        """Lista uzytkownikow do wyboru w UI (z liczba ocen)."""
        cf = bundle["cf"]
        counts = cf.mask.sum(axis=1)
        items = [
            {"userId": int(user), "ratings": int(count)}
            for user, count in zip(cf.user_ids, counts)
        ]
        items.sort(key=lambda row: -row["ratings"])
        return jsonify({"users": items[:200], "total": len(items)})

    @app.get("/api/movies")
    def movies_list() -> Any:
        return jsonify({"movies": catalog})

    @app.get("/api/recommend")
    def recommend() -> Any:
        """Rekomendacje: ?user=1&engine=hybrid&weight=0.3&n=5"""
        try:
            user_id = int(request.args.get("user", ""))
        except ValueError:
            return jsonify({"error": "parametr user jest wymagany (liczba)"}), 400

        engine = request.args.get("engine", "hybrid")
        if engine not in ENGINES:
            return jsonify({"error": f"nieznany silnik: {engine}"}), 400
        count = max(1, min(int(request.args.get("n", 5)), 20))

        known = model.cf.has_user(user_id) or db.get_new_user(conn, user_id) is not None
        if not known:
            return jsonify({"error": f"nie znam uzytkownika {user_id}"}), 404

        configure(engine, float_arg("weight"))
        items = recommendations(user_id, count)
        return jsonify(
            {
                "userId": user_id,
                "engine": engine,
                "weight": model.weight,
                "weights": {k: round(v, 3) for k, v in model.active_weights().items()},
                "newUser": db.is_new_user(user_id),
                "items": items,
            }
        )

    @app.post("/api/coldstart")
    def coldstart() -> Any:
        """Nowy uzytkownik wskazuje co najmniej 3 filmy i od razu dostaje rekomendacje."""
        payload = request.get_json(silent=True) or {}
        liked = [int(m) for m in payload.get("liked", []) if int(m) in titles]
        if len(liked) < 3:
            return jsonify({"error": "wybierz co najmniej 3 filmy"}), 400

        user_id = db.create_new_user(conn, liked)
        configure(payload.get("engine", "hybrid"), payload.get("weight"))
        items = model.recommend(
            liked=liked,
            n=max(1, min(int(payload.get("n", 5)), 20)),
            exclude_seen=False,
            explain=True,
        )
        return jsonify({"userId": user_id, "liked": liked, "items": items, "newUser": True})

    @app.get("/api/ab")
    def ab_test() -> Any:
        """Test A/B: wariant A to hybryda, wariant B to sam CF."""
        try:
            user_id = int(request.args.get("user", ""))
        except ValueError:
            return jsonify({"error": "parametr user jest wymagany (liczba)"}), 400
        count = max(1, min(int(request.args.get("n", 5)), 20))

        variant = variant_for(user_id)
        spec = AB_VARIANTS[variant]
        configure("hybrid", float_arg("weight"), flags=spec)
        items = recommendations(user_id, count)
        return jsonify({"userId": user_id, "variant": variant, "label": spec["label"], "items": items})

    @app.get("/api/ab/results")
    def ab_summary() -> Any:
        rows = db.ab_results(conn)
        labels = {key: spec["label"] for key, spec in AB_VARIANTS.items()}
        for row in rows:
            row["label"] = labels.get(row["variant"], row["variant"])
        return jsonify({"variants": rows})

    @app.post("/api/feedback")
    def feedback() -> Any:
        """Zapisuje lubie / nie lubie dla pozycji z rekomendacji."""
        payload = request.get_json(silent=True) or {}
        try:
            user_id = int(payload["userId"])
            movie_id = int(payload["movieId"])
            value = int(payload["value"])
        except (KeyError, TypeError, ValueError):
            return jsonify({"error": "wymagane pola: userId, movieId, value (1 lub -1)"}), 400
        if movie_id not in titles:
            return jsonify({"error": f"nieznany film {movie_id}"}), 404

        variant = str(payload.get("variant") or "A")
        engine = str(payload.get("engine") or "hybrid")
        db.add_feedback(conn, user_id, movie_id, value, variant=variant, engine=engine)
        return jsonify({"ok": True, "title": titles[movie_id], "value": 1 if value >= 0 else -1})

    @app.get("/api/metrics")
    def api_metrics() -> Any:
        """Wyniki ewaluacji offline dla panelu metryk i tabeli ablacji."""
        if not RESULTS_FILE.exists():
            return jsonify({"error": "brak wynikow - uruchom: python eval.py"}), 404
        return jsonify(json.loads(RESULTS_FILE.read_text(encoding="utf-8")))

    return app


def main() -> None:
    """Start serwera. Import modulu nie wczytuje modelu - ulatwia testy."""
    port = int(os.environ.get("PORT", 8000))
    print(f"[web] API i frontend na http://localhost:{port}")
    create_app().run(host="0.0.0.0", port=port, debug=os.environ.get("FLASK_DEBUG") == "1")


if __name__ == "__main__":
    main()
