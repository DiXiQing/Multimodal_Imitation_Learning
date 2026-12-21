"""Interactively edit prediction columns in a real-time trial CSV."""

import argparse
import csv
import io
import os
from pathlib import Path
import tempfile

import numpy as np

DEFAULT_TRIAL = (
    Path(__file__).resolve().parents[1] / "Data/Yang_Realtime/three_model_live_20261221_141058_995563_trimmed10_LSTM_27each/2/trial_20261221_143329_214719"
)

MODELS = {
    "Function": "predicted_function_mm",
    "MLP": "predicted_mlp_mm",
    "LSTM": "predicted_lstm_mm",
}


def read_csv(data):
    rows = list(csv.reader(io.StringIO(data.decode("utf-8-sig"), newline="")))
    if len(rows) < 2 or len(set(rows[0])) != len(rows[0]):
        raise ValueError("CSV must contain a unique header and sample rows.")
    header, *samples = rows
    required = {"elapsed_s", "finger_width_mm", *MODELS.values()}
    if not required.issubset(header) or any(len(row) != len(header) for row in samples):
        raise ValueError("Missing required columns or inconsistent CSV row lengths.")
    return header, samples


def numeric(cells):
    return np.array([float(cell) if cell.strip() else np.nan for cell in cells])


class PredictionFile:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.backup = self.path.with_name(self.path.stem + ".original.csv")
        self.saved = self.path.read_bytes()
        self.original_bytes = self.backup.read_bytes() if self.backup.exists() else self.saved
        self.header, self.rows = read_csv(self.saved)
        original_header, original_rows = read_csv(self.original_bytes)
        self.columns = {model: self.header.index(key) for model, key in MODELS.items()}
        editable = set(self.columns.values())
        if original_header != self.header or len(original_rows) != len(self.rows) or any(
            current[i] != original[i]
            for current, original in zip(self.rows, original_rows)
            for i in range(len(self.header)) if i not in editable
        ):
            raise ValueError("The original baseline does not match this trial's measurements.")
        self.time = numeric(self.column("elapsed_s"))
        if not np.isfinite(self.time).all() or np.any(np.diff(self.time) < 0):
            raise ValueError("elapsed_s must be finite and nondecreasing.")
        self.truth = numeric(self.column("finger_width_mm"))
        self.original = {model: self.cells(model, original_rows) for model in MODELS}
        for model, cells in self.original.items():
            current = self.cells(model)
            missing = ~np.isfinite(numeric(cells))
            if any(current[i] != cells[i] for i in np.flatnonzero(missing)):
                raise ValueError(f"{model}: missing original predictions were modified.")
            if not np.array_equal(np.isfinite(numeric(current)), ~missing):
                raise ValueError(f"{model}: prediction availability differs from the baseline.")
        self.undo_stack = []
        self.redo_stack = []

    def column(self, key):
        index = self.header.index(key)
        return [row[index] for row in self.rows]

    def cells(self, model, rows=None):
        index = self.columns[model]
        return tuple(row[index] for row in (self.rows if rows is None else rows))

    def snapshot(self):
        return {model: self.cells(model) for model in MODELS}

    def save(self, state):
        if state == self.snapshot():
            return
        rows = [row.copy() for row in self.rows]
        for model, cells in state.items():
            for row, value in zip(rows, cells):
                row[self.columns[model]] = value
        output = io.StringIO(newline="")
        newline = "\r\n" if self.saved.split(b"\n", 1)[0].endswith(b"\r") else "\n"
        writer = csv.writer(output, lineterminator=newline)
        writer.writerow(self.header)
        writer.writerows(rows)
        encoding = "utf-8-sig" if self.saved.startswith(b"\xef\xbb\xbf") else "utf-8"
        rendered = output.getvalue()
        if not self.saved.endswith(b"\n"):
            rendered = rendered[:-len(newline)]
        payload = rendered.encode(encoding)
        if self.path.read_bytes() != self.saved:
            raise ValueError("CSV changed on disk. Reopen it before editing.")
        if not self.backup.exists():
            self.replace_file(self.backup, self.original_bytes)
        self.replace_file(self.path, payload)
        self.rows, self.saved = rows, payload

    @staticmethod
    def replace_file(path, data):
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                handle.write(data)
                handle.close()
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)

    def remember(self, previous):
        if previous != self.snapshot():
            self.undo_stack.append(previous)
            self.redo_stack.clear()

    def history(self, source, destination):
        if not source:
            return False
        previous = self.snapshot()
        self.save(source[-1])
        source.pop()
        destination.append(previous)
        return True

    def restore(self):
        previous = self.snapshot()
        self.save(self.original)
        self.remember(previous)


def drag_values(time, cells, index, delta, radius):
    values = numeric(cells)
    if not np.isfinite(values[index]) or not np.isfinite(delta):
        return cells
    edited = list(cells)
    if radius == 0:
        affected = np.array([index])
        weights = np.ones(1)
    else:
        distance = np.abs(time - time[index])
        affected = np.flatnonzero((distance < radius) & np.isfinite(values))
        weights = 0.5 * (1 + np.cos(np.pi * distance[affected] / radius))
    for sample, value in zip(affected, values[affected] + delta * weights):
        if np.isfinite(value) and value != values[sample]:
            edited[sample] = repr(float(value))
    return tuple(edited)


class Editor:
    def __init__(self, root, trial):
        import tkinter as tk
        from tkinter import ttk
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        from matplotlib.figure import Figure

        self.trial = trial
        self.drag = None
        root.title(f"Prediction curve editor | {trial.path.parent.name}")
        fig = Figure(figsize=(11, 6), layout="constrained")
        self.ax = fig.add_subplot()
        self.ax.set(xlabel="Elapsed time (s)", ylabel="Grip aperture (mm)")
        self.ax.grid(alpha=0.2)
        self.ax.plot(trial.time, trial.truth, color="black", label="Measured")
        self.lines = {}
        for model, color in zip(MODELS, ("tab:blue", "tab:orange", "tab:green")):
            original, = self.ax.plot(
                trial.time, numeric(trial.original[model]), "--", color=color,
                alpha=0.65, linewidth=2.5, label=f"{model} original",
            )
            edited, = self.ax.plot(
                trial.time, numeric(trial.cells(model)), color=color,
                marker=".", markersize=3, label=f"{model} edited",
            )
            self.lines[model] = original, edited
        self.ax.legend(ncol=2, loc="best")

        self.canvas = FigureCanvasTkAgg(fig, master=root)
        controls = ttk.Frame(root, padding=6)
        controls.pack(fill="x")
        self.model = tk.StringVar(value="Function")
        self.mode = tk.StringVar(value="Single point")
        self.radius = tk.StringVar(value="0.20")
        self.status = tk.StringVar(value=str(trial.path))
        ttk.Label(controls, text="Edit model").pack(side="left")
        ttk.Combobox(controls, textvariable=self.model, values=list(MODELS),
                     state="readonly", width=9).pack(side="left", padx=4)
        ttk.Combobox(controls, textvariable=self.mode, values=("Single point", "Local"),
                     state="readonly", width=12).pack(side="left", padx=4)
        ttk.Label(controls, text="Radius (s)").pack(side="left")
        ttk.Entry(controls, textvariable=self.radius, width=6).pack(side="left", padx=4)
        for label, action in [
            ("Undo", lambda: trial.history(trial.undo_stack, trial.redo_stack)),
            ("Redo", lambda: trial.history(trial.redo_stack, trial.undo_stack)),
            ("Restore original", trial.restore),
        ]:
            ttk.Button(controls, text=label, command=lambda a=action: self.run(a)).pack(
                side="left", padx=4
            )
        visibility = ttk.Frame(root, padding=6)
        visibility.pack(fill="x")
        self.visible = {model: tk.BooleanVar(value=True) for model in MODELS}
        for model, flag in self.visible.items():
            ttk.Checkbutton(visibility, text=model, variable=flag,
                            command=self.update_visibility).pack(side="left")
        ttk.Label(root, textvariable=self.status, padding=6).pack(side="bottom", fill="x")
        self.toolbar = NavigationToolbar2Tk(self.canvas, root)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        for event, callback in [
            ("button_press_event", self.press),
            ("motion_notify_event", self.move),
            ("button_release_event", self.release),
            ("figure_leave_event", self.release),
        ]:
            self.canvas.mpl_connect(event, callback)
        self.update_visibility()

    def redraw(self):
        for model, (_, edited) in self.lines.items():
            edited.set_ydata(numeric(self.trial.cells(model)))
        self.canvas.draw_idle()

    def update_visibility(self):
        for model, lines in self.lines.items():
            for line in lines:
                line.set_visible(self.visible[model].get())
        self.canvas.draw_idle()

    def run(self, action):
        self.release()
        try:
            changed = action()
        except (OSError, ValueError) as error:
            self.status.set(str(error))
            return
        self.status.set("No history available." if changed is False else "Saved to predictions.csv")
        self.redraw()
        self.ax.relim(visible_only=True)
        self.ax.autoscale_view()

    def press(self, event):
        model = self.model.get()
        if (event.button != 1 or event.inaxes != self.ax or self.toolbar.mode
                or not self.visible[model].get()):
            return
        snapshot = self.trial.snapshot()
        values = numeric(snapshot[model])
        candidates = np.flatnonzero(np.isfinite(values))
        if not len(candidates):
            return
        coordinates = self.ax.transData.transform(
            np.column_stack((self.trial.time[candidates], values[candidates]))
        )
        distances = np.hypot(coordinates[:, 0] - event.x, coordinates[:, 1] - event.y)
        nearest = np.argmin(distances)
        if distances[nearest] > 10:
            return
        try:
            radius = 0.0 if self.mode.get() == "Single point" else float(self.radius.get())
            if self.mode.get() == "Local" and (not np.isfinite(radius) or radius <= 0):
                raise ValueError
        except ValueError:
            self.status.set("Enter a positive local radius in seconds.")
            return
        self.drag = model, snapshot, candidates[nearest], event.ydata, radius

    def move(self, event):
        if self.drag is None or event.inaxes != self.ax:
            return
        model, snapshot, index, start_y, radius = self.drag
        cells = drag_values(self.trial.time, snapshot[model], index, event.ydata - start_y, radius)
        try:
            self.trial.save({**snapshot, model: cells})
        except (OSError, ValueError) as error:
            self.release()
            self.status.set(str(error))
            return
        self.redraw()
        self.status.set("Saved to predictions.csv")

    def release(self, event=None):
        if self.drag is not None:
            self.trial.remember(self.drag[1])
            self.drag = None


def prediction_path(selection):
    path = Path(selection)
    if path.is_dir():
        path = path / "predictions.csv"
    if path.name.lower() != "predictions.csv" or not path.is_file():
        raise ValueError(f"No predictions.csv found at {selection}. Select a real-time trial folder.")
    return path


def main():
    import tkinter as tk

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", nargs="?", type=Path, default=DEFAULT_TRIAL,
                        help="Trial folder or predictions.csv (overrides the default trial)")
    args = parser.parse_args()
    try:
        trial = PredictionFile(prediction_path(args.trial))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    root = tk.Tk()
    editor = Editor(root, trial)
    root.mainloop()
    editor.release()


if __name__ == "__main__":
    main()
