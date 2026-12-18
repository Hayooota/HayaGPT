
from pathlib import Path
import tkinter as tk
from tkinter import ttk
import subprocess
import threading
import os
import sys
import json
import csv
import re
import time
from datetime import datetime


# UTF-8 encoding for Windows

os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["PYTHONUTF8"] = "1"


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

METRICS_FILE = BASE_DIR / "haya_metrics.json"
FEEDBACK_FILE = BASE_DIR / "haya_feedback.csv"


# Models

SCRIPTS = {
    "Bigram | My poetry": "train.py",
    "Bigram | Mixed influences": "test.py",
    "Transformer | My poetry": "transform.py",
    "Transformer | Mixed influences": "try.py"
}


AUTHORS = {
    "Haya": ("notestoself.txt", 97.0),
    "Lin-Manuel Miranda": ("hamilton.txt", 1.0),
    "Arundhati Roy": ("godofsmallthings.txt", 1.0),
    "Emily Dickinson": ("emilydickinson.txt", 1.0)
}


# Colours

BG = "#F7F5F0"
CARD = "#FFFFFF"
INK = "#292820"
MUTED = "#888579"
ACCENT = "#8B7865"
GREEN = "#648B73"
RED = "#B66F68"
DISABLED = "#C8C5BE"


# Window setup

root = tk.Tk()
root.title("HayaGPT")
root.geometry("850x820")
root.minsize(700, 700)
root.configure(bg=BG)

root.grid_rowconfigure(0, weight=1)
root.grid_columnconfigure(0, weight=1)


style = ttk.Style()
style.theme_use("clam")

style.configure(
    "TNotebook",
    background=BG,
    borderwidth=0
)

style.configure(
    "TNotebook.Tab",
    background="#EAE6DF",
    foreground=MUTED,
    padding=(20, 10),
    font=("Segoe UI", 10)
)

style.map(
    "TNotebook.Tab",
    background=[("selected", CARD)],
    foreground=[("selected", INK)]
)

style.configure(
    "TCombobox",
    padding=8
)


# Persistent data

def load_metrics():

    if METRICS_FILE.exists():

        try:
            with open(METRICS_FILE, "r", encoding="utf-8") as file:
                return json.load(file)

        except (json.JSONDecodeError, OSError):
            return []

    return []


def save_metrics():

    with open(METRICS_FILE, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4, ensure_ascii=False)


def load_feedback():

    if not FEEDBACK_FILE.exists():
        return []

    with open(FEEDBACK_FILE, "r", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def save_feedback(record):

    file_exists = FEEDBACK_FILE.exists()

    with open(FEEDBACK_FILE, "a", newline="", encoding="utf-8") as file:

        fields = [
            "date",
            "rating",
            "prompt",
            "model",
            "influences",
            "poem",
            "run_time"
        ]

        writer = csv.DictWriter(file, fieldnames=fields)

        if not file_exists:
            writer.writeheader()

        writer.writerow(record)


metrics = load_metrics()
feedback = load_feedback()


# Main notebook

notebook = ttk.Notebook(root)
notebook.grid(row=0, column=0, sticky="nsew", padx=25, pady=(20, 0))

generate_tab = tk.Frame(notebook, bg=BG)
performance_tab = tk.Frame(notebook, bg=BG)

notebook.add(generate_tab, text="  Generate  ")
notebook.add(performance_tab, text="  Performance  ")


# Generate tab layout

main = tk.Frame(generate_tab, bg=BG, padx=25, pady=15)
main.pack(fill="both", expand=True)


# Header

tk.Label(
    main,
    text="HayaGPT",
    bg=BG,
    fg=INK,
    font=("Georgia", 28, "bold")
).pack(anchor="w")

tk.Label(
    main,
    text="A little machine learning experiment in your voice.",
    bg=BG,
    fg=MUTED,
    font=("Segoe UI", 10)
).pack(anchor="w", pady=(3, 18))


# Model selection

tk.Label(
    main,
    text="MODEL",
    bg=BG,
    fg=MUTED,
    font=("Segoe UI", 9, "bold")
).pack(anchor="w")

model_choice = tk.StringVar(value="Transformer | Mixed influences")

model_menu = ttk.Combobox(
    main,
    textvariable=model_choice,
    values=list(SCRIPTS.keys()),
    state="readonly",
    font=("Segoe UI", 11)
)

model_menu.pack(fill="x", pady=(7, 14))


# Influence controls

tk.Label(
    main,
    text="Writing influences",
    bg=BG,
    fg=INK,
    font=("Georgia", 17)
).pack(anchor="w")

tk.Label(
    main,
    text="Adjust how much each writer influences the model.",
    bg=BG,
    fg=MUTED,
    font=("Segoe UI", 9)
).pack(anchor="w", pady=(3, 10))


influence_card = tk.Frame(main, bg=CARD, padx=18, pady=8)
influence_card.pack(fill="x")


sliders = {}
percentage_labels = {}
author_labels = {}


for author, (filename, default) in AUTHORS.items():

    row = tk.Frame(influence_card, bg=CARD)
    row.pack(fill="x", pady=3)

    label = tk.Label(
        row,
        text=author,
        bg=CARD,
        fg=INK,
        font=("Segoe UI", 9, "bold"),
        width=22,
        anchor="w"
    )

    label.pack(side="left")
    author_labels[author] = label

    value = tk.DoubleVar(value=default)

    maximum = 100 if author == "Haya" else 1

    slider = tk.Scale(
        row,
        variable=value,
        from_=0,
        to=maximum,
        resolution=1 if author == "Haya" else 0.05,
        orient="horizontal",
        showvalue=False,
        length=300,
        bg=CARD,
        fg=INK,
        troughcolor="#EAE6DF",
        activebackground=ACCENT,
        highlightthickness=0,
        bd=0
    )

    slider.pack(side="left", fill="x", expand=True, padx=10)

    percentage = tk.Label(
        row,
        text="",
        bg=CARD,
        fg=ACCENT,
        font=("Segoe UI", 9, "bold"),
        width=10
    )

    percentage.pack(side="right")

    sliders[author] = (value, slider)
    percentage_labels[author] = percentage


# Calculate effective influence percentages

def get_influences():

    selected_script = SCRIPTS[model_choice.get()]
    source_path = BASE_DIR / selected_script

    source = source_path.read_text(encoding="utf-8").lower()

    available = {}

    for author, (filename, _) in AUTHORS.items():

        uses_corpus = filename.lower() in source
        file_exists = (DATA_DIR / filename).exists()

        available[author] = uses_corpus and file_exists

    raw = {}

    for author, (value, slider) in sliders.items():

        if available[author]:
            raw[author] = value.get()

    total = sum(raw.values())

    if total == 0:

        if available.get("Haya", False):
            return {"Haya": 100.0}, available

        return {}, available

    percentages = {
        author: (value / total) * 100
        for author, value in raw.items()
    }

    return percentages, available


# Update influence controls

def update_influences(*args):

    percentages, available = get_influences()

    for author, (value, slider) in sliders.items():

        if available.get(author, False):

            slider.configure(state="normal")
            author_labels[author].configure(fg=INK)

            percentage = percentages.get(author, 0)

            percentage_labels[author].configure(
                text=f"{percentage:.1f}%",
                fg=ACCENT
            )

        else:

            slider.configure(state="disabled")
            author_labels[author].configure(fg=DISABLED)

            percentage_labels[author].configure(
                text="Not used",
                fg=DISABLED
            )


for value, slider in sliders.values():
    value.trace_add("write", update_influences)

model_choice.trace_add("write", update_influences)

update_influences()


# Generation settings

settings = tk.Frame(main, bg=BG)
settings.pack(fill="x", pady=12)

tk.Label(
    settings,
    text="PROMPT",
    bg=BG,
    fg=MUTED,
    font=("Segoe UI", 9, "bold")
).grid(row=0, column=0, sticky="w")

prompt = tk.StringVar(value="the")

prompt_entry = tk.Entry(
    settings,
    textvariable=prompt,
    font=("Georgia", 12),
    bg=CARD,
    fg=INK,
    relief="flat",
    highlightthickness=1,
    highlightbackground="#E5E0D7"
)

prompt_entry.grid(
    row=1,
    column=0,
    sticky="ew",
    padx=(0, 15),
    ipady=9
)


tk.Label(
    settings,
    text="TOKENS",
    bg=BG,
    fg=MUTED,
    font=("Segoe UI", 9, "bold")
).grid(row=0, column=1, sticky="w")

token_count = tk.IntVar(value=200)

token_entry = tk.Spinbox(
    settings,
    from_=10,
    to=1000,
    textvariable=token_count,
    width=8,
    font=("Segoe UI", 11),
    relief="flat"
)

token_entry.grid(row=1, column=1, sticky="w", ipady=7)

settings.columnconfigure(0, weight=1)


# Generated poem

tk.Label(
    main,
    text="GENERATED POEM",
    bg=BG,
    fg=MUTED,
    font=("Segoe UI", 9, "bold")
).pack(anchor="w")

output = tk.Text(
    main,
    height=7,
    bg=CARD,
    fg=INK,
    font=("Georgia", 12),
    wrap="word",
    relief="flat",
    padx=15,
    pady=15
)

output.pack(fill="both", expand=True, pady=(7, 8))

output.insert("1.0", "Your poem will appear here.")
output.configure(state="disabled")


# Feedback controls

feedback_frame = tk.Frame(main, bg=BG)
feedback_frame.pack(fill="x", pady=(5, 5))

tk.Label(
    feedback_frame,
    text="Does this sound like something you would have written?",
    bg=BG,
    fg=INK,
    font=("Segoe UI", 10)
).pack(anchor="w", pady=(0, 8))


rating_buttons = tk.Frame(feedback_frame, bg=BG)
rating_buttons.pack(fill="x")

current_run = None


def rate_poem(rating):

    global feedback

    if current_run is None:
        return

    record = {
        "date": current_run["date"],
        "rating": rating,
        "prompt": current_run["prompt"],
        "model": current_run["model"],
        "influences": json.dumps(current_run["influences"], ensure_ascii=False),
        "poem": current_run["poem"],
        "run_time": current_run["run_time"]
    }

    save_feedback(record)
    feedback = load_feedback()

    feedback_status.configure(
        text="Feedback saved. Thank you!",
        fg=GREEN
    )

    yes_button.configure(state="disabled")
    no_button.configure(state="disabled")

    update_dashboard()


yes_button = tk.Button(
    rating_buttons,
    text="Yes, this sounds like Haya",
    command=lambda: rate_poem("Haya"),
    bg=GREEN,
    fg="white",
    activebackground="#4F745C",
    activeforeground="white",
    font=("Segoe UI", 9, "bold"),
    relief="flat",
    cursor="hand2",
    padx=12,
    pady=9,
    state="disabled"
)

yes_button.pack(side="left", padx=(0, 8))


no_button = tk.Button(
    rating_buttons,
    text="No, this isn't Haya",
    command=lambda: rate_poem("Not Haya"),
    bg=RED,
    fg="white",
    activebackground="#985B55",
    activeforeground="white",
    font=("Segoe UI", 9, "bold"),
    relief="flat",
    cursor="hand2",
    padx=12,
    pady=9,
    state="disabled"
)

no_button.pack(side="left")


feedback_status = tk.Label(
    feedback_frame,
    text="",
    bg=BG,
    fg=GREEN,
    font=("Segoe UI", 9)
)

feedback_status.pack(anchor="w", pady=(5, 0))


# Extract training losses from script output

def extract_losses(text):

    pattern = r"loss\s*[:=]\s*([0-9]*\.?[0-9]+)"

    matches = re.findall(pattern, text, re.IGNORECASE)

    return [float(value) for value in matches]


# Run the selected model

def run_model():

    global current_run

    selected_script = SCRIPTS[model_choice.get()]
    percentages, available = get_influences()

    influence_data = {
        "haya": percentages.get("Haya", 0),
        "lin": percentages.get("Lin-Manuel Miranda", 0),
        "roy": percentages.get("Arundhati Roy", 0),
        "dickinson": percentages.get("Emily Dickinson", 0)
    }

    environment = os.environ.copy()

    environment["PYTHONIOENCODING"] = "utf-8"
    environment["PYTHONUTF8"] = "1"

    environment["HAYAGPT_INFLUENCE"] = json.dumps(influence_data, ensure_ascii=False)
    environment["HAYAGPT_PROMPT"] = prompt.get()
    environment["HAYAGPT_TOKENS"] = str(token_count.get())

    output.configure(state="normal")
    output.delete("1.0", "end")
    output.insert("end", "Training and generating... please wait.")
    output.configure(state="disabled")

    feedback_status.configure(text="")

    yes_button.configure(state="disabled")
    no_button.configure(state="disabled")

    run_button.configure(state="disabled", text="Running...")

    start_time = time.perf_counter()

    run_date = datetime.now().isoformat(timespec="seconds")

    selected_model = model_choice.get()
    selected_prompt = prompt.get()
    selected_tokens = token_count.get()

    def execute():

        try:

            result = subprocess.run(
                [sys.executable, str(BASE_DIR / selected_script)],
                cwd=BASE_DIR,
                env=environment,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace"
            )

            elapsed = time.perf_counter() - start_time

            result_text = result.stdout

            if result.stderr:
                result_text += "\n\n" + result.stderr

            if not result_text.strip():
                result_text = "The script finished without producing any output."

            losses = extract_losses(result_text)

            run_record = {
                "date": run_date,
                "model": selected_model,
                "prompt": selected_prompt,
                "tokens_requested": selected_tokens,
                "run_time": round(elapsed, 3),
                "losses": losses,
                "influences": influence_data,
                "success": result.returncode == 0
            }

            root.after(
                0,
                show_result,
                result_text,
                run_record,
                result.returncode == 0
            )

        except Exception as error:

            root.after(
                0,
                show_result,
                str(error),
                None,
                False
            )

    threading.Thread(target=execute, daemon=True).start()


# Display the result and save performance metrics

def show_result(result_text, run_record, success):

    global current_run, metrics

    output.configure(state="normal")
    output.delete("1.0", "end")
    output.insert("end", result_text)
    output.configure(state="disabled")

    run_button.configure(state="normal", text="Generate poem")

    if success and run_record is not None:

        metrics.append(run_record)
        save_metrics()

        current_run = {
            "date": run_record["date"],
            "prompt": run_record["prompt"],
            "model": run_record["model"],
            "influences": run_record["influences"],
            "poem": result_text,
            "run_time": run_record["run_time"]
        }

        yes_button.configure(state="normal")
        no_button.configure(state="normal")

        feedback_status.configure(
            text="Your feedback helps build HayaGPT.",
            fg=MUTED
        )

        update_dashboard()

    else:

        current_run = None

        feedback_status.configure(
            text="Generation failed. Check the output above.",
            fg=RED
        )


# --------------------------------------------------
# PERFORMANCE TAB
# --------------------------------------------------


performance_main = tk.Frame(
    performance_tab,
    bg=BG,
    padx=25,
    pady=20
)

performance_main.pack(fill="both", expand=True)


# Performance header

tk.Label(
    performance_main,
    text="Model performance",
    bg=BG,
    fg=INK,
    font=("Georgia", 25, "bold")
).pack(anchor="w")

tk.Label(
    performance_main,
    text="A closer look at how HayaGPT is doing.",
    bg=BG,
    fg=MUTED,
    font=("Segoe UI", 10)
).pack(anchor="w", pady=(3, 18))


# Metric cards

metrics_frame = tk.Frame(performance_main, bg=BG)
metrics_frame.pack(fill="x")

metric_labels = {}


def create_metric_card(parent, title, key):

    card = tk.Frame(
        parent,
        bg=CARD,
        padx=15,
        pady=12
    )

    card.pack(
        side="left",
        fill="both",
        expand=True,
        padx=(0, 8)
    )

    tk.Label(
        card,
        text=title.upper(),
        bg=CARD,
        fg=MUTED,
        font=("Segoe UI", 8, "bold")
    ).pack(anchor="w")

    value = tk.Label(
        card,
        text="0",
        bg=CARD,
        fg=INK,
        font=("Georgia", 21, "bold")
    )

    value.pack(anchor="w", pady=(5, 0))

    metric_labels[key] = value


create_metric_card(metrics_frame, "Poems generated", "poems")
create_metric_card(metrics_frame, "Average run time", "runtime")
create_metric_card(metrics_frame, "Haya poems", "positive")
create_metric_card(metrics_frame, "Not Haya", "negative")


# Chart section

charts_frame = tk.Frame(performance_main, bg=BG)
charts_frame.pack(fill="both", expand=True, pady=18)


def create_chart(parent, title):

    frame = tk.Frame(parent, bg=CARD, padx=12, pady=10)
    frame.pack(fill="both", expand=True, pady=6)

    tk.Label(
        frame,
        text=title,
        bg=CARD,
        fg=INK,
        font=("Segoe UI", 10, "bold")
    ).pack(anchor="w")

    canvas = tk.Canvas(
        frame,
        height=135,
        bg=CARD,
        highlightthickness=0
    )

    canvas.pack(fill="both", expand=True, pady=(5, 0))

    return canvas


loss_chart = create_chart(
    charts_frame,
    "Training loss"
)

runtime_chart = create_chart(
    charts_frame,
    "Run time (seconds)"
)


# Draw chart

def draw_chart(canvas, values, suffix=""):

    canvas.delete("all")

    width = canvas.winfo_width()
    height = canvas.winfo_height()

    if width < 50:
        width = 650

    if height < 50:
        height = 135

    left = 40
    right = width - 15
    top = 12
    bottom = height - 25

    if not values:

        canvas.create_text(
            width / 2,
            height / 2,
            text="No data yet",
            fill=MUTED,
            font=("Segoe UI", 10)
        )

        return

    values = values[-30:]

    minimum = min(values)
    maximum = max(values)

    if minimum == maximum:
        minimum -= 1
        maximum += 1

    canvas.create_line(
        left,
        top,
        left,
        bottom,
        fill="#D9D4CC"
    )

    canvas.create_line(
        left,
        bottom,
        right,
        bottom,
        fill="#D9D4CC"
    )

    points = []

    for i, value in enumerate(values):

        x = left + (i / max(len(values) - 1, 1)) * (right - left)

        y = bottom - (
            (value - minimum) / (maximum - minimum)
        ) * (bottom - top)

        points.extend([x, y])

    if len(points) >= 4:

        canvas.create_line(
            *points,
            fill=ACCENT,
            width=2,
            smooth=True
        )

    for i in range(0, len(points), 2):

        canvas.create_oval(
            points[i] - 3,
            points[i + 1] - 3,
            points[i] + 3,
            points[i + 1] + 3,
            fill=ACCENT,
            outline=ACCENT
        )

    canvas.create_text(
        left,
        height - 8,
        text=f"{minimum:.3f}{suffix}",
        anchor="w",
        fill=MUTED,
        font=("Segoe UI", 8)
    )

    canvas.create_text(
        right,
        height - 8,
        text=f"{maximum:.3f}{suffix}",
        anchor="e",
        fill=MUTED,
        font=("Segoe UI", 8)
    )


# Feedback summary

feedback_summary = tk.Frame(
    performance_main,
    bg=CARD,
    padx=15,
    pady=12
)

feedback_summary.pack(fill="x")

tk.Label(
    feedback_summary,
    text="YOUR FEEDBACK",
    bg=CARD,
    fg=MUTED,
    font=("Segoe UI", 8, "bold")
).pack(anchor="w")

feedback_description = tk.Label(
    feedback_summary,
    text="No feedback collected yet.",
    bg=CARD,
    fg=INK,
    font=("Segoe UI", 10)
)

feedback_description.pack(anchor="w", pady=(5, 0))


# Update dashboard

def update_dashboard():

    global feedback

    feedback = load_feedback()

    total_poems = len(metrics)

    successful_runs = [
        record for record in metrics
        if record.get("success", False)
    ]

    total_time = [
        record["run_time"]
        for record in successful_runs
    ]

    average_time = (
        sum(total_time) / len(total_time)
        if total_time else 0
    )

    positive = sum(
        1 for record in feedback
        if record["rating"] == "Haya"
    )

    negative = sum(
        1 for record in feedback
        if record["rating"] == "Not Haya"
    )

    metric_labels["poems"].configure(
        text=str(total_poems)
    )

    metric_labels["runtime"].configure(
        text=f"{average_time:.2f}s"
    )

    metric_labels["positive"].configure(
        text=str(positive)
    )

    metric_labels["negative"].configure(
        text=str(negative)
    )

    feedback_description.configure(
        text=f"{positive} poems sound like Haya  |  {negative} poems don't"
    )

    # Gather recorded training losses.

    all_losses = []

    for record in metrics:
        all_losses.extend(record.get("losses", []))

    draw_chart(loss_chart, all_losses)

    # Show run time for each successful execution.

    draw_chart(
        runtime_chart,
        [record["run_time"] for record in successful_runs],
        "s"
    )


update_dashboard()


# Refresh charts when the performance tab opens

def refresh_charts(event):

    if notebook.select() == str(performance_tab):
        update_dashboard()


notebook.bind("<<NotebookTabChanged>>", refresh_charts)


# Fixed Generate button

button_frame = tk.Frame(
    root,
    bg=BG,
    padx=35,
    pady=12
)

button_frame.grid(
    row=1,
    column=0,
    sticky="ew"
)

run_button = tk.Button(
    button_frame,
    text="Generate poem",
    command=run_model,
    bg=ACCENT,
    fg="white",
    activebackground="#6F5E4F",
    activeforeground="white",
    font=("Segoe UI", 11, "bold"),
    relief="flat",
    cursor="hand2",
    padx=25,
    pady=12
)

run_button.pack(side="right")
root.mainloop()
