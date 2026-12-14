import sys
import os
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QPushButton, QLabel, QFileDialog,
                             QMessageBox, QSlider, QSizePolicy, QGroupBox)
from PyQt6.QtGui import QPixmap, QPainter, QPen, QColor
from PyQt6.QtCore import Qt, QThread, pyqtSignal

from pipeline_class import run_inference_pipeline


# ==========================================
# 1. BACKGROUND WORKER
# ==========================================
class InferenceWorker(QThread):
    finished_signal = pyqtSignal(list)
    error_signal    = pyqtSignal(str)

    def __init__(self, input_path, model_path, classifier_path, output_path):
        super().__init__()
        self.input_path       = input_path
        self.model_path       = model_path
        self.classifier_path  = classifier_path   # NEW
        self.output_path      = output_path

    def run(self):
        try:
            coords = run_inference_pipeline(
                image_path              = self.input_path,
                model_weights_path      = self.model_path,
                classifier_weights_path = self.classifier_path,  # NEW — None = skip
                output_path             = self.output_path
            )
            self.finished_signal.emit(coords)
        except Exception as e:
            self.error_signal.emit(str(e))


# ==========================================
# 2. MAIN WINDOW
# ==========================================
class HPyloriDetectorApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("H. pylori Detector")
        self.setGeometry(100, 100, 1300, 850)

        self.model_weights      = "./saved_models/h_o.safetensors"
        self.classifier_weights = None   # optional — set when user loads it

        self.current_image_path = None
        self.raw_predictions    = []     # full list from pipeline
        self.base_pixmap        = None
        self.annotated_pixmap   = None
        self.showing_original   = True

        self.init_ui()

    # ------------------------------------------------------------------
    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        # ── Row 1: file buttons ────────────────────────────────────────
        file_layout = QHBoxLayout()

        self.upload_btn = QPushButton("📂 Load Tissue Slide")
        self.upload_btn.setFixedSize(200, 40)
        self.upload_btn.setStyleSheet("font-weight: bold;")
        self.upload_btn.clicked.connect(self.load_image)

        self.load_clf_btn = QPushButton("🧠 Load Classifier (optional)")
        self.load_clf_btn.setFixedSize(220, 40)
        self.load_clf_btn.setStyleSheet("font-weight: bold;")
        self.load_clf_btn.clicked.connect(self.load_classifier_weights)

        self.clf_label = QLabel("No classifier loaded — detector only")
        self.clf_label.setStyleSheet("font-size: 11px; color: #888;")

        file_layout.addWidget(self.upload_btn)
        file_layout.addWidget(self.load_clf_btn)
        file_layout.addWidget(self.clf_label)
        file_layout.addStretch()

        # ── Row 2: action buttons + status ────────────────────────────
        action_layout = QHBoxLayout()

        self.analyze_btn = QPushButton("🔍 Run AI Analysis")
        self.analyze_btn.setFixedSize(200, 40)
        self.analyze_btn.setStyleSheet(
            "background-color: #0078D7; color: white; font-weight: bold;")
        self.analyze_btn.clicked.connect(self.start_inference)
        self.analyze_btn.setEnabled(False)

        self.original_btn = QPushButton("🖼️ Show Original")
        self.original_btn.setFixedSize(180, 40)
        self.original_btn.setStyleSheet("font-weight: bold;")
        self.original_btn.clicked.connect(self.toggle_original_image)
        self.original_btn.setEnabled(False)

        self.status_label = QLabel("Ready.")
        self.status_label.setStyleSheet(
            "font-size: 13px; font-weight: bold; color: #333;")

        action_layout.addWidget(self.analyze_btn)
        action_layout.addWidget(self.original_btn)
        action_layout.addSpacing(20)
        action_layout.addStretch()
        action_layout.addWidget(self.status_label)

        # ── Row 3: sliders ────────────────────────────────────────────
        slider_layout = QHBoxLayout()

        # Detector confidence slider
        det_group = QGroupBox("Detector Confidence Threshold")
        det_group.setStyleSheet("font-size: 11px; font-weight: bold;")
        det_inner = QVBoxLayout(det_group)

        self.det_slider_label = QLabel("60%")
        self.det_slider_label.setStyleSheet("font-size: 11px;")

        self.det_slider = QSlider(Qt.Orientation.Horizontal)
        self.det_slider.setRange(50, 100)
        self.det_slider.setValue(60)
        self.det_slider.setEnabled(False)
        self.det_slider.setTracking(False)   # redraw only on release
        self.det_slider.valueChanged.connect(self.update_annotations)

        det_inner.addWidget(self.det_slider_label)
        det_inner.addWidget(self.det_slider)

        # Classifier confidence slider (greyed out when no classifier loaded)
        clf_group = QGroupBox("Classifier H. pylori Threshold")
        clf_group.setStyleSheet("font-size: 11px; font-weight: bold;")
        clf_inner = QVBoxLayout(clf_group)

        self.clf_slider_label = QLabel("50%")
        self.clf_slider_label.setStyleSheet("font-size: 11px;")

        self.clf_slider = QSlider(Qt.Orientation.Horizontal)
        self.clf_slider.setRange(1, 100)
        self.clf_slider.setValue(50)
        self.clf_slider.setEnabled(False)    # enabled only after clf run
        self.clf_slider.setTracking(False)
        self.clf_slider.valueChanged.connect(self.update_annotations)

        clf_inner.addWidget(self.clf_slider_label)
        clf_inner.addWidget(self.clf_slider)

        slider_layout.addWidget(det_group)
        slider_layout.addWidget(clf_group)

        # ── Image viewer ──────────────────────────────────────────────
        self.image_viewer = QLabel("No Image Selected")
        self.image_viewer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_viewer.setStyleSheet(
            "background-color: #2b2b2b; border: 2px solid #555;")
        self.image_viewer.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.image_viewer.setMinimumSize(1, 1)

        # ── Assemble ──────────────────────────────────────────────────
        main_layout.addLayout(file_layout)
        main_layout.addLayout(action_layout)
        main_layout.addLayout(slider_layout)
        main_layout.addWidget(self.image_viewer, stretch=1)

    # ------------------------------------------------------------------
    def load_image(self):
        file_name, _ = QFileDialog.getOpenFileName(
            self, "Select Tissue Slide", "",
            "Images (*.png *.jpg *.jpeg *.tif *.tiff)"
        )
        if file_name:
            self.current_image_path = file_name
            self.base_pixmap        = QPixmap(self.current_image_path)
            self.display_pixmap(self.base_pixmap)
            self.showing_original   = True
            self.raw_predictions    = []
            self.annotated_pixmap   = None

            self.original_btn.setEnabled(False)
            self.det_slider.setEnabled(False)
            self.clf_slider.setEnabled(False)
            self.analyze_btn.setEnabled(True)
            self.status_label.setText(
                f"Loaded: {os.path.basename(file_name)}")
            self.status_label.setStyleSheet(
                "font-size: 13px; font-weight: bold; color: #333;")

    def load_classifier_weights(self):
        file_name, _ = QFileDialog.getOpenFileName(
            self, "Select Classifier Weights", "",
            "PyTorch weights (*.pth *.pt)"
        )
        if file_name:
            self.classifier_weights = file_name
            short = os.path.basename(file_name)
            self.clf_label.setText(f"✅ Classifier: {short}")
            self.clf_label.setStyleSheet("font-size: 11px; color: #0a0;")

    # ------------------------------------------------------------------
    def start_inference(self):
        if not os.path.exists(self.model_weights):
            QMessageBox.critical(
                self, "Error",
                f"Detector weights not found at:\n{self.model_weights}")
            return

        # Classifier is optional — warn but don't block
        if self.classifier_weights is None:
            reply = QMessageBox.question(
                self, "No Classifier Loaded",
                "No classifier weights loaded.\n"
                "Run in detector-only mode (no H. pylori filtering)?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            if reply == QMessageBox.StandardButton.No:
                return

        self.upload_btn.setEnabled(False)
        self.analyze_btn.setEnabled(False)
        self.load_clf_btn.setEnabled(False)
        self.det_slider.setEnabled(False)
        self.clf_slider.setEnabled(False)
        self.analyze_btn.setText("⏳ Processing...")
        self.status_label.setText("AI is scanning the slide. Please wait...")
        self.status_label.setStyleSheet(
            "font-size: 13px; font-weight: bold; color: #b8860b;")

        self.worker = InferenceWorker(
            input_path      = self.current_image_path,
            model_path      = self.model_weights,
            classifier_path = self.classifier_weights,   # None = skip clf
            output_path     = "./temp_discard.jpg"
        )
        self.worker.finished_signal.connect(self.on_inference_success)
        self.worker.error_signal.connect(self.on_inference_error)
        self.worker.start()

    # ------------------------------------------------------------------
    def on_inference_success(self, coordinates):
        self.raw_predictions = coordinates

        # Re-enable UI
        self.upload_btn.setEnabled(True)
        self.analyze_btn.setEnabled(True)
        self.analyze_btn.setText("🔍 Run AI Analysis")
        self.load_clf_btn.setEnabled(True)
        self.original_btn.setEnabled(True)
        self.original_btn.setText("🖼️ Show Original")
        self.det_slider.setEnabled(True)

        # Only unlock classifier slider if clf was actually used
        # (results will have 'hp_prob' key when classifier ran)
        clf_was_used = coordinates and 'hp_prob' in coordinates[0]
        self.clf_slider.setEnabled(clf_was_used)
        if not clf_was_used:
            self.clf_slider_label.setText("N/A — no classifier used")

        self.update_annotations()

    def on_inference_error(self, error_message):
        QMessageBox.critical(self, "Pipeline Error", error_message)
        self.upload_btn.setEnabled(True)
        self.analyze_btn.setEnabled(True)
        self.load_clf_btn.setEnabled(True)
        self.analyze_btn.setText("🔍 Run AI Analysis")
        self.status_label.setText("❌ Analysis Failed.")
        self.status_label.setStyleSheet(
            "font-size: 13px; font-weight: bold; color: #c00;")
        if self.base_pixmap:
            self.display_pixmap(self.base_pixmap)

    # ------------------------------------------------------------------
    def update_annotations(self):
        """Redraws dots using both detector and classifier thresholds."""
        if not self.raw_predictions or self.base_pixmap is None:
            return

        det_thresh = self.det_slider.value() / 100.0
        clf_thresh = self.clf_slider.value() / 100.0

        self.det_slider_label.setText(f"{int(det_thresh * 100)}%")
        self.clf_slider_label.setText(f"{int(clf_thresh * 100)}%")

        # Filter by detector confidence always;
        # filter by hp_prob only when the key exists (classifier was used)
        clf_was_used = self.raw_predictions and 'hp_prob' in self.raw_predictions[0]

        valid_pts = []
        for item in self.raw_predictions:
            if item['conf'] < det_thresh:
                continue
            if clf_was_used and item['hp_prob'] < clf_thresh:
                continue
            valid_pts.append(item)

        # Draw onto a fresh copy of the base image
        temp_pixmap = self.base_pixmap.copy()
        painter     = QPainter(temp_pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        scale      = max(1, temp_pixmap.width() // 800)
        dot_radius = scale * 2
        green      = QColor(0, 255, 0)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(green)

        for item in valid_pts:
            gx, gy = int(item['coord'][0]), int(item['coord'][1])
            painter.drawEllipse(gx - dot_radius, gy - dot_radius,
                                dot_radius * 2,  dot_radius * 2)

        painter.end()

        self.annotated_pixmap = temp_pixmap
        self.showing_original = False
        self.original_btn.setText("🖼️ Show Original")
        self.display_pixmap(self.annotated_pixmap)

        # Status: show both total detections and post-filter count
        total = len(self.raw_predictions)
        shown = len(valid_pts)
        mode  = "detector + classifier" if clf_was_used else "detector only"
        self.status_label.setText(
            f"✅ {shown} / {total} bacteria shown  ({mode})"
            f"  |  Det ≥ {int(det_thresh*100)}%"
            + (f"  |  H.pylori ≥ {int(clf_thresh*100)}%" if clf_was_used else "")
        )
        self.status_label.setStyleSheet(
            "font-size: 13px; font-weight: bold; color: #0078D7;")

    # ------------------------------------------------------------------
    def display_pixmap(self, pixmap):
        if pixmap is None:
            return
        scaled = pixmap.scaled(
            self.image_viewer.width(),
            self.image_viewer.height(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        self.image_viewer.setPixmap(scaled)

    def toggle_original_image(self):
        if self.base_pixmap is None:
            return
        if self.showing_original:
            if self.annotated_pixmap is not None:
                self.showing_original = False
                self.original_btn.setText("🖼️ Show Original")
                self.display_pixmap(self.annotated_pixmap)
        else:
            self.showing_original = True
            self.original_btn.setText("🖼️ Show Annotated")
            self.display_pixmap(self.base_pixmap)

    def resizeEvent(self, event):
        if self.showing_original or self.annotated_pixmap is None:
            if self.base_pixmap:
                self.display_pixmap(self.base_pixmap)
        else:
            self.display_pixmap(self.annotated_pixmap)
        super().resizeEvent(event)


# ==========================================
# ENTRY POINT
# ==========================================
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = HPyloriDetectorApp()
    window.show()
    sys.exit(app.exec())
