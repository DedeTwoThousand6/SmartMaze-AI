"""SmartMaze AI - Backend Flask.

Aplikasi ini HANYA memuat Q-Table hasil training notebook (models/q_table.npy).
Tidak ada proses training ulang saat aplikasi dibuka.
"""
import json
import os

import numpy as np
from flask import Flask, jsonify, render_template, request, url_for

from environment import SmartMaze, shortest_path_length, simulate_policy

# ------------------------------------------------------------------
# Path relatif terhadap lokasi file app.py
# ------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
IMAGE_DIR = os.path.join(BASE_DIR, "static", "images")
Q_TABLE_PATH = os.path.join(MODEL_DIR, "q_table.npy")
METADATA_PATH = os.path.join(MODEL_DIR, "training_metadata.json")

app = Flask(__name__)
BASE_ENV = SmartMaze()

OPTIMAL_STEPS = shortest_path_length(BASE_ENV)
OPTIMAL_REWARD = (OPTIMAL_STEPS - 1) * BASE_ENV.REWARD_STEP + BASE_ENV.REWARD_GOAL

IMAGE_FILES = {
    "maze_layout": "maze_layout.png",
    "learning_curve": "learning_curve.png",
    "steps_curve": "steps_curve.png",
    "success_curve": "success_curve.png",
    "optimal_policy": "optimal_policy.png",
    "robot_path": "robot_path.png",
    "experiment_learning_curve": "experiment_learning_curve.png",
    "experiment_steps_curve": "experiment_steps_curve.png",
    "experiment_policies": "experiment_policies.png",
}


# ------------------------------------------------------------------
# Pemuatan model (sekali saat aplikasi start)
# ------------------------------------------------------------------
def load_model():
    model = {
        "q_table": None,
        "metadata": {},
        "loaded": False,
        "message": "",
        "greedy": None,
    }

    if not os.path.exists(Q_TABLE_PATH):
        model["message"] = (
            "File models/q_table.npy tidak ditemukan. "
            "Jalankan seluruh cell notebook training terlebih dahulu."
        )
        return model

    try:
        q_table = np.load(Q_TABLE_PATH)
    except Exception as exc:  # file rusak / bukan format npy
        model["message"] = f"Gagal memuat q_table.npy: {exc}"
        return model

    expected = (BASE_ENV.n_states, BASE_ENV.n_actions)
    if q_table.shape != expected:
        model["message"] = (
            f"Bentuk Q-Table {q_table.shape} tidak sesuai, seharusnya {expected}."
        )
        return model

    model["q_table"] = q_table
    model["loaded"] = True
    model["message"] = "Q-Table berhasil dimuat dari models/q_table.npy"

    if os.path.exists(METADATA_PATH):
        try:
            with open(METADATA_PATH, encoding="utf-8") as file:
                model["metadata"] = json.load(file)
        except Exception:
            model["message"] += " (training_metadata.json gagal dibaca)"
    else:
        model["message"] += " (training_metadata.json tidak ditemukan)"

    max_steps = int(model["metadata"].get("max_steps_per_episode", 100))
    model["greedy"] = simulate_policy(SmartMaze(), q_table, max_steps)
    return model


MODEL = load_model()


def get_max_steps():
    return int(MODEL["metadata"].get("max_steps_per_episode", 100))


# ------------------------------------------------------------------
# Fungsi bantu
# ------------------------------------------------------------------
def fmt_value(value, digits=2):
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "Ya" if value else "Tidak"
    if isinstance(value, int) and digits == 0:
        return str(value)
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


@app.template_filter("num")
def num_filter(value, digits=2):
    return fmt_value(value, digits)


def build_policy_grid():
    """Grid 5x5 berisi tipe sel dan panah kebijakan dari Q-Table."""
    q = MODEL["q_table"]
    grid = []
    for r in range(BASE_ENV.n_rows):
        row = []
        for c in range(BASE_ENV.n_cols):
            pos = (r, c)
            cell = {"row": r, "col": c, "type": "path",
                    "arrow": "", "action": None, "label": ""}
            if pos in BASE_ENV.obstacles:
                cell["type"] = "obstacle"
                cell["label"] = "#"
            elif pos == BASE_ENV.goal:
                cell["type"] = "goal"
                cell["label"] = "G"
            else:
                if pos == BASE_ENV.start:
                    cell["type"] = "start"
                    cell["label"] = "S"
                if q is not None:
                    action = int(np.argmax(q[BASE_ENV.pos_to_state(pos)]))
                    cell["action"] = action
                    cell["arrow"] = SmartMaze.ACTION_ARROWS[action]
            row.append(cell)
        grid.append(row)
    return grid


def build_q_rows():
    q = MODEL["q_table"]
    rows = []
    if q is None:
        return rows
    for s in BASE_ENV.free_states():
        r, c = BASE_ENV.state_to_pos(s)
        note = ""
        if (r, c) == BASE_ENV.start:
            note = "Start"
        elif (r, c) == BASE_ENV.goal:
            note = "Goal (terminal)"
        rows.append({
            "state": s,
            "pos": f"({r},{c})",
            "values": [round(float(v), 2) for v in q[s]],
            "best": int(np.argmax(q[s])),
            "note": note,
        })
    return rows


def collect_images():
    images = {}
    for key, filename in IMAGE_FILES.items():
        full_path = os.path.join(IMAGE_DIR, filename)
        if os.path.exists(full_path):
            version = int(os.path.getmtime(full_path))
            images[key] = url_for("static", filename=f"images/{filename}") + f"?v={version}"
        else:
            images[key] = None
    return images


def build_experiment():
    """Tabel dan catatan perbandingan gamma, murni dari metadata hasil notebook."""
    exp = MODEL["metadata"].get("experiment_gamma", {})
    a = exp.get("0.9")
    b = exp.get("0.1")
    if not a or not b:
        return [], []

    spec = [
        ("Rata-rata reward (100 episode terakhir)", "avg_reward_last_100", 2),
        ("Rata-rata reward (seluruh episode)", "avg_reward_all", 2),
        ("Rata-rata langkah (100 episode terakhir)", "avg_steps_last_100", 2),
        ("Success rate seluruh episode (%)", "success_rate_all_percent", 2),
        ("Success rate 1000 episode terakhir (%)", "success_rate_last_1000_percent", 2),
        ("Episode pertama MA reward ≥ 0", "first_episode_ma_reward_ge_0", 0),
        ("Q maksimum di Start", "max_q_at_start", 3),
        ("Greedy: mencapai Goal", "greedy_reached_goal", 0),
        ("Greedy: terjebak loop", "greedy_looped", 0),
        ("Greedy: jumlah langkah", "greedy_steps", 0),
        ("Greedy: total reward", "greedy_total_reward", 0),
    ]
    rows = [{"label": label,
             "a": fmt_value(a.get(key), digits),
             "b": fmt_value(b.get(key), digits)}
            for label, key, digits in spec]

    notes = []
    ra, rb = a.get("avg_reward_last_100"), b.get("avg_reward_last_100")
    if ra is not None and rb is not None:
        if ra > rb:
            notes.append(f"Gamma 0.9 menghasilkan reward akhir lebih tinggi ({ra:.2f} dibanding {rb:.2f}).")
        elif ra < rb:
            notes.append(f"Gamma 0.1 menghasilkan reward akhir lebih tinggi ({rb:.2f} dibanding {ra:.2f}).")
        else:
            notes.append("Reward akhir kedua eksperimen sama.")

    ga, gb = a.get("greedy_reached_goal"), b.get("greedy_reached_goal")
    if ga and not gb:
        notes.append("Hanya model gamma 0.9 yang kebijakan greedy-nya membawa robot ke Goal.")
    elif gb and not ga:
        notes.append("Hanya model gamma 0.1 yang kebijakan greedy-nya membawa robot ke Goal.")
    elif ga and gb:
        notes.append(
            f"Kedua model mencapai Goal pada simulasi greedy "
            f"(gamma 0.9: {a.get('greedy_steps')} langkah, gamma 0.1: {b.get('greedy_steps')} langkah)."
        )
    else:
        notes.append("Kedua model tidak mencapai Goal pada simulasi greedy.")

    qa, qb = a.get("max_q_at_start"), b.get("max_q_at_start")
    if qa is not None and qb is not None:
        notes.append(f"Nilai Q maksimum di Start: gamma 0.9 = {qa:.3f}, gamma 0.1 = {qb:.3f}.")
        if qa > qb:
            notes.append("Nilai Q di Start lebih besar pada gamma 0.9, yang berarti reward Goal terdiskon lebih lemah.")

    return rows, notes


def build_maze_config():
    policy = [[cell["arrow"] for cell in row] for row in build_policy_grid()]
    return {
        "rows": BASE_ENV.n_rows,
        "cols": BASE_ENV.n_cols,
        "start": list(BASE_ENV.start),
        "goal": list(BASE_ENV.goal),
        "obstacles": [list(p) for p in sorted(BASE_ENV.obstacles)],
        "policy": policy,
        "rewards": {
            "goal": BASE_ENV.REWARD_GOAL,
            "move": BASE_ENV.REWARD_STEP,
            "collision": BASE_ENV.REWARD_COLLISION,
        },
        "maxSteps": get_max_steps(),
        "optimalSteps": OPTIMAL_STEPS,
        "modelLoaded": MODEL["loaded"],
        "stepUrl": url_for("api_step"),
    }


@app.context_processor
def inject_globals():
    return {
        "model_status": {"loaded": MODEL["loaded"], "message": MODEL["message"]},
        "meta": MODEL["metadata"],
    }


# ------------------------------------------------------------------
# Halaman web
# ------------------------------------------------------------------
@app.route("/")
def index():
    return render_template(
        "index.html",
        layout_grid=build_policy_grid(),
        greedy=MODEL["greedy"],
        optimal_steps=OPTIMAL_STEPS,
    )


@app.route("/simulation")
def simulation():
    return render_template("simulation.html", maze_config=build_maze_config())


@app.route("/analysis")
def analysis():
    return render_template(
        "analysis.html",
        images=collect_images(),
        policy_grid=build_policy_grid(),
        q_rows=build_q_rows(),
        greedy=MODEL["greedy"],
        optimal_steps=OPTIMAL_STEPS,
        optimal_reward=OPTIMAL_REWARD,
    )


@app.route("/experiment")
def experiment():
    exp_rows, exp_notes = build_experiment()
    return render_template(
        "experiment.html",
        images=collect_images(),
        exp_rows=exp_rows,
        exp_notes=exp_notes,
    )


# ------------------------------------------------------------------
# API JSON
# ------------------------------------------------------------------
@app.route("/api/model-info")
def api_model_info():
    return jsonify({
        "loaded": MODEL["loaded"],
        "message": MODEL["message"],
        "metadata": MODEL["metadata"],
    })


@app.route("/api/policy")
def api_policy():
    if not MODEL["loaded"]:
        return jsonify({"error": MODEL["message"]}), 503
    return jsonify({"policy": build_policy_grid()})


@app.route("/api/simulate")
def api_simulate():
    if not MODEL["loaded"]:
        return jsonify({"error": MODEL["message"]}), 503
    result = simulate_policy(SmartMaze(), MODEL["q_table"], get_max_steps())
    result["path"] = [list(p) for p in result["path"]]
    result["optimal_steps"] = OPTIMAL_STEPS
    return jsonify(result)


@app.route("/api/step", methods=["POST"])
def api_step():
    """Satu langkah robot berdasarkan Q-Table: aksi = argmax Q(state, :)."""
    if not MODEL["loaded"]:
        return jsonify({"error": MODEL["message"]}), 503

    data = request.get_json(silent=True) or {}
    try:
        state = int(data.get("state"))
    except (TypeError, ValueError):
        return jsonify({"error": "Parameter 'state' tidak valid."}), 400

    goal_state = BASE_ENV.pos_to_state(BASE_ENV.goal)
    if state not in BASE_ENV.free_states() or state == goal_state:
        return jsonify({"error": "State tidak valid atau sudah terminal."}), 400

    local_env = SmartMaze()
    local_env.agent_pos = local_env.state_to_pos(state)
    action = int(np.argmax(MODEL["q_table"][state]))
    new_state, reward, done, info = local_env.step(action)

    return jsonify({
        "state": state,
        "action": action,
        "action_name": SmartMaze.ACTION_NAMES[action],
        "new_state": int(new_state),
        "position": list(local_env.agent_pos),
        "reward": int(reward),
        "done": bool(done),
        "collision": bool(info["collision"]),
        "reached_goal": bool(info["reached_goal"]),
    })


if __name__ == "__main__":
    app.run(debug=True)