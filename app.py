"""
app.py

Desktop GUI application for the Handwritten Digit Recognizer.

Built with CustomTkinter for a modern, premium dark-themed interface.
The user draws a digit on a black canvas with a white brush, then clicks
"Predict" to classify it using the trained CNN (see model.py / predict.py).

Run with:
    python app.py
"""

import os
import datetime

import customtkinter as ctk
from tkinter import Canvas, messagebox
from PIL import Image, ImageDraw

from predict import load_model, predict_digit_from_array, MODEL_PATH
from utils import canvas_to_array

# --------------------------------------------------------------------------- #
# Appearance configuration
# --------------------------------------------------------------------------- #
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")

WINDOW_WIDTH = 1000
WINDOW_HEIGHT = 700

CANVAS_SIZE = 420
DEFAULT_BRUSH_SIZE = 14

ACCENT_COLOR = "#3B82F6"
ACCENT_HOVER = "#2563EB"
DANGER_COLOR = "#EF4444"
DANGER_HOVER = "#DC2626"
SUCCESS_COLOR = "#22C55E"
SUCCESS_HOVER = "#16A34A"
PANEL_BG = "#1E1E2E"
CARD_BG = "#252538"
TEXT_MUTED = "#9CA3AF"


class DigitRecognizerApp(ctk.CTk):
    """Main application window for the Handwritten Digit Recognizer."""

    def __init__(self):
        super().__init__()

        self.title("Handwritten Digit Recognizer")
        self.geometry(f"{WINDOW_WIDTH}x{WINDOW_HEIGHT}")
        self.minsize(900, 640)
        self.configure(fg_color="#12121C")

        # Drawing state
        self.brush_size = DEFAULT_BRUSH_SIZE
        self.last_x = None
        self.last_y = None

        # In-memory PIL image mirrors exactly what is drawn on the Tkinter canvas,
        # so it can be preprocessed for the model without needing screenshots.
        self.pil_image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.pil_draw = ImageDraw.Draw(self.pil_image)

        # Model (lazy-loaded, cached)
        self.model = None
        self.model_load_error = None
        self._try_preload_model()

        self._build_layout()

    # ------------------------------------------------------------------- #
    # Model loading
    # ------------------------------------------------------------------- #
    def _try_preload_model(self):
        """Attempt to load the trained model at startup."""
        try:
            self.model = load_model()
        except FileNotFoundError as exc:
            self.model_load_error = str(exc)

    # ------------------------------------------------------------------- #
    # Layout construction
    # ------------------------------------------------------------------- #
    def _build_layout(self):
        # Root grid: header / body / status bar
        self.grid_rowconfigure(0, weight=0)
        self.grid_rowconfigure(1, weight=1)
        self.grid_rowconfigure(2, weight=0)
        self.grid_columnconfigure(0, weight=1)

        self._build_header()
        self._build_body()
        self._build_status_bar()

    def _build_header(self):
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=30, pady=(24, 10))

        title = ctk.CTkLabel(
            header,
            text="Handwritten Digit Recognizer",
            font=ctk.CTkFont(family="Segoe UI", size=30, weight="bold"),
            text_color="#FFFFFF",
        )
        title.pack(anchor="w")

        subtitle = ctk.CTkLabel(
            header,
            text="Draw a digit (0-9) below and let the CNN predict it in real time.",
            font=ctk.CTkFont(family="Segoe UI", size=14),
            text_color=TEXT_MUTED,
        )
        subtitle.pack(anchor="w", pady=(2, 0))

    def _build_body(self):
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.grid(row=1, column=0, sticky="nsew", padx=30, pady=10)
        body.grid_columnconfigure(0, weight=3)
        body.grid_columnconfigure(1, weight=2)
        body.grid_rowconfigure(0, weight=1)

        self._build_canvas_panel(body)
        self._build_results_panel(body)

    # ------------------------------------------------------------------- #
    # Canvas panel (left side)
    # ------------------------------------------------------------------- #
    def _build_canvas_panel(self, parent):
        panel = ctk.CTkFrame(parent, fg_color=PANEL_BG, corner_radius=16)
        panel.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        panel.grid_columnconfigure(0, weight=1)

        label = ctk.CTkLabel(
            panel,
            text="Draw Here",
            font=ctk.CTkFont(family="Segoe UI", size=16, weight="bold"),
            text_color="#FFFFFF",
        )
        label.grid(row=0, column=0, sticky="w", padx=20, pady=(18, 6))

        # Canvas container to create a clean rounded-looking border effect
        canvas_container = ctk.CTkFrame(panel, fg_color="#000000", corner_radius=12)
        canvas_container.grid(row=1, column=0, padx=20, pady=(0, 12))

        self.canvas = Canvas(
            canvas_container,
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            bg="black",
            highlightthickness=0,
            cursor="crosshair",
        )
        self.canvas.pack(padx=6, pady=6)

        self.canvas.bind("<B1-Motion>", self._on_draw)
        self.canvas.bind("<ButtonRelease-1>", self._on_stroke_end)
        self.canvas.bind("<Button-1>", self._on_stroke_start)

        # Brush size control
        brush_frame = ctk.CTkFrame(panel, fg_color="transparent")
        brush_frame.grid(row=2, column=0, sticky="ew", padx=20, pady=(0, 10))
        brush_frame.grid_columnconfigure(1, weight=1)

        brush_label = ctk.CTkLabel(
            brush_frame,
            text="Brush Size",
            font=ctk.CTkFont(family="Segoe UI", size=13),
            text_color=TEXT_MUTED,
        )
        brush_label.grid(row=0, column=0, sticky="w")

        self.brush_value_label = ctk.CTkLabel(
            brush_frame,
            text=str(DEFAULT_BRUSH_SIZE),
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            text_color="#FFFFFF",
            width=30,
        )
        self.brush_value_label.grid(row=0, column=2, sticky="e")

        self.brush_slider = ctk.CTkSlider(
            brush_frame,
            from_=4,
            to=30,
            number_of_steps=26,
            command=self._on_brush_size_change,
            progress_color=ACCENT_COLOR,
            button_color=ACCENT_COLOR,
            button_hover_color=ACCENT_HOVER,
        )
        self.brush_slider.set(DEFAULT_BRUSH_SIZE)
        self.brush_slider.grid(row=0, column=1, sticky="ew", padx=12)

        # Action buttons
        button_frame = ctk.CTkFrame(panel, fg_color="transparent")
        button_frame.grid(row=3, column=0, sticky="ew", padx=20, pady=(0, 20))
        button_frame.grid_columnconfigure((0, 1, 2), weight=1)

        self.predict_button = ctk.CTkButton(
            button_frame,
            text="Predict",
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
            fg_color=ACCENT_COLOR,
            hover_color=ACCENT_HOVER,
            corner_radius=10,
            height=42,
            command=self._on_predict_clicked,
        )
        self.predict_button.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        self.clear_button = ctk.CTkButton(
            button_frame,
            text="Clear",
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
            fg_color=DANGER_COLOR,
            hover_color=DANGER_HOVER,
            corner_radius=10,
            height=42,
            command=self._on_clear_clicked,
        )
        self.clear_button.grid(row=0, column=1, sticky="ew", padx=6)

        self.save_button = ctk.CTkButton(
            button_frame,
            text="Save Drawing",
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
            fg_color=SUCCESS_COLOR,
            hover_color=SUCCESS_HOVER,
            corner_radius=10,
            height=42,
            command=self._on_save_clicked,
        )
        self.save_button.grid(row=0, column=2, sticky="ew", padx=(6, 0))

    # ------------------------------------------------------------------- #
    # Results panel (right side)
    # ------------------------------------------------------------------- #
    def _build_results_panel(self, parent):
        panel = ctk.CTkFrame(parent, fg_color=PANEL_BG, corner_radius=16)
        panel.grid(row=0, column=1, sticky="nsew", padx=(12, 0))
        panel.grid_columnconfigure(0, weight=1)

        label = ctk.CTkLabel(
            panel,
            text="Prediction Result",
            font=ctk.CTkFont(family="Segoe UI", size=16, weight="bold"),
            text_color="#FFFFFF",
        )
        label.grid(row=0, column=0, sticky="w", padx=20, pady=(18, 10))

        # Big digit display card
        digit_card = ctk.CTkFrame(panel, fg_color=CARD_BG, corner_radius=14)
        digit_card.grid(row=1, column=0, sticky="ew", padx=20, pady=(0, 14))

        self.digit_display = ctk.CTkLabel(
            digit_card,
            text="—",
            font=ctk.CTkFont(family="Segoe UI", size=72, weight="bold"),
            text_color=ACCENT_COLOR,
        )
        self.digit_display.pack(pady=(20, 4))

        self.confidence_display = ctk.CTkLabel(
            digit_card,
            text="Confidence: --",
            font=ctk.CTkFont(family="Segoe UI", size=15),
            text_color=TEXT_MUTED,
        )
        self.confidence_display.pack(pady=(0, 18))

        # Top-3 predictions section
        top3_label = ctk.CTkLabel(
            panel,
            text="Top 3 Predictions",
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
            text_color="#FFFFFF",
        )
        top3_label.grid(row=2, column=0, sticky="w", padx=20, pady=(4, 8))

        self.top3_frame = ctk.CTkFrame(panel, fg_color="transparent")
        self.top3_frame.grid(row=3, column=0, sticky="ew", padx=20)
        self.top3_frame.grid_columnconfigure(0, weight=1)

        self.top3_rows = []
        for i in range(3):
            row = self._build_top3_row(self.top3_frame, i)
            self.top3_rows.append(row)

        # Model status notice (shown only if the model failed to load)
        if self.model_load_error:
            warning = ctk.CTkLabel(
                panel,
                text="⚠ No trained model found.\nRun 'python train.py' first.",
                font=ctk.CTkFont(family="Segoe UI", size=12),
                text_color="#F59E0B",
                justify="left",
            )
            warning.grid(row=4, column=0, sticky="w", padx=20, pady=(16, 0))

    def _build_top3_row(self, parent, index):
        """Build a single row (label + progress bar) for the top-3 panel."""
        row_frame = ctk.CTkFrame(parent, fg_color="transparent")
        row_frame.grid(row=index, column=0, sticky="ew", pady=6)
        row_frame.grid_columnconfigure(1, weight=1)

        digit_label = ctk.CTkLabel(
            row_frame,
            text="Digit -",
            font=ctk.CTkFont(family="Segoe UI", size=13),
            text_color="#FFFFFF",
            width=70,
            anchor="w",
        )
        digit_label.grid(row=0, column=0, sticky="w")

        progress = ctk.CTkProgressBar(
            row_frame,
            progress_color=ACCENT_COLOR,
            height=14,
            corner_radius=7,
        )
        progress.set(0)
        progress.grid(row=0, column=1, sticky="ew", padx=10)

        percent_label = ctk.CTkLabel(
            row_frame,
            text="0.0%",
            font=ctk.CTkFont(family="Segoe UI", size=13),
            text_color=TEXT_MUTED,
            width=55,
            anchor="e",
        )
        percent_label.grid(row=0, column=2, sticky="e")

        return {"digit_label": digit_label, "progress": progress, "percent_label": percent_label}

    # ------------------------------------------------------------------- #
    # Status bar
    # ------------------------------------------------------------------- #
    def _build_status_bar(self):
        status_frame = ctk.CTkFrame(self, fg_color=PANEL_BG, height=36, corner_radius=0)
        status_frame.grid(row=2, column=0, sticky="ew")
        status_frame.grid_propagate(False)

        self.status_label = ctk.CTkLabel(
            status_frame,
            text=self._default_status_text(),
            font=ctk.CTkFont(family="Segoe UI", size=12),
            text_color=TEXT_MUTED,
        )
        self.status_label.pack(side="left", padx=16, pady=6)

    def _default_status_text(self):
        if self.model_load_error:
            return "Status: model not loaded — train the model to enable predictions."
        return "Status: ready. Draw a digit and click Predict."

    def _set_status(self, text: str):
        self.status_label.configure(text=text)

    # ------------------------------------------------------------------- #
    # Drawing event handlers
    # ------------------------------------------------------------------- #
    def _on_brush_size_change(self, value):
        self.brush_size = int(round(value))
        self.brush_value_label.configure(text=str(self.brush_size))

    def _on_stroke_start(self, event):
        self.last_x, self.last_y = event.x, event.y
        self._draw_dot(event.x, event.y)

    def _on_draw(self, event):
        x, y = event.x, event.y

        if self.last_x is not None and self.last_y is not None:
            # Draw on the visible Tkinter canvas
            self.canvas.create_line(
                self.last_x, self.last_y, x, y,
                width=self.brush_size,
                fill="white",
                capstyle="round",
                smooth=True,
            )
            # Mirror the stroke on the in-memory PIL image
            self.pil_draw.line(
                [self.last_x, self.last_y, x, y],
                fill=255,
                width=self.brush_size,
            )
            # Round the joints so strokes look continuous, not segmented
            radius = self.brush_size / 2
            self.pil_draw.ellipse(
                [x - radius, y - radius, x + radius, y + radius],
                fill=255,
            )

        self.last_x, self.last_y = x, y

    def _draw_dot(self, x, y):
        """Draw a single dot (used on click, before any drag motion)."""
        radius = self.brush_size / 2
        self.canvas.create_oval(
            x - radius, y - radius, x + radius, y + radius,
            fill="white", outline="white",
        )
        self.pil_draw.ellipse(
            [x - radius, y - radius, x + radius, y + radius],
            fill=255,
        )

    def _on_stroke_end(self, event):
        self.last_x, self.last_y = None, None

    # ------------------------------------------------------------------- #
    # Button handlers
    # ------------------------------------------------------------------- #
    def _on_clear_clicked(self):
        self.canvas.delete("all")
        self.pil_image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.pil_draw = ImageDraw.Draw(self.pil_image)
        self._reset_results()
        self._set_status("Status: canvas cleared.")

    def _on_save_clicked(self):
        os.makedirs("assets", exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = os.path.join("assets", f"drawing_{timestamp}.png")
        self.pil_image.save(save_path)
        self._set_status(f"Status: drawing saved to {save_path}")
        messagebox.showinfo("Saved", f"Drawing saved to:\n{save_path}")

    def _on_predict_clicked(self):
        if self.model is None:
            self._try_preload_model()

        if self.model is None:
            messagebox.showerror(
                "Model Not Found",
                "No trained model was found.\n\nPlease run 'python train.py' first "
                f"to generate '{MODEL_PATH}', then restart the app.",
            )
            self._set_status("Status: prediction failed — model not found.")
            return

        image_array = canvas_to_array(self.pil_image)

        if image_array.max() == 0:
            messagebox.showwarning("Empty Canvas", "Please draw a digit before predicting.")
            return

        self._set_status("Status: predicting...")
        self.update_idletasks()

        try:
            result = predict_digit_from_array(image_array, model=self.model)
        except Exception as exc:  # noqa: BLE001 - surfaced to the user via dialog
            messagebox.showerror("Prediction Error", f"An error occurred:\n{exc}")
            self._set_status("Status: prediction failed.")
            return

        self._display_result(result)
        self._set_status("Status: prediction complete.")

    # ------------------------------------------------------------------- #
    # Result display helpers
    # ------------------------------------------------------------------- #
    def _display_result(self, result: dict):
        self.digit_display.configure(text=str(result["digit"]))
        self.confidence_display.configure(text=f"Confidence: {result['confidence']:.2f}%")

        for row, (digit, confidence) in zip(self.top3_rows, result["top3"]):
            row["digit_label"].configure(text=f"Digit {digit}")
            row["progress"].set(confidence / 100.0)
            row["percent_label"].configure(text=f"{confidence:.1f}%")

    def _reset_results(self):
        self.digit_display.configure(text="—")
        self.confidence_display.configure(text="Confidence: --")
        for row in self.top3_rows:
            row["digit_label"].configure(text="Digit -")
            row["progress"].set(0)
            row["percent_label"].configure(text="0.0%")


def main():
    app = DigitRecognizerApp()
    app.mainloop()


if __name__ == "__main__":
    main()