import sys
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QFrame, QLabel, QPushButton,
    QLineEdit, QTextEdit, QVBoxLayout, QHBoxLayout, QGridLayout,
    QListWidget, QListWidgetItem, QSizePolicy
)

BG = "#101010"
PANEL = "#1b1b1b"
PANEL2 = "#242424"
BORDER = "#333333"
TEXT = "#f5f5f5"
MUTED = "#999999"

class PillButton(QPushButton):
    def __init__(self, text):
        super().__init__(text)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setStyleSheet(f"""
            QPushButton {{ color:{TEXT}; background:{PANEL}; border:1px solid {BORDER};
                border-radius:18px; padding:10px 15px; text-align:left; }}
            QPushButton:hover {{ background:{PANEL2}; border-color:#666; }}
        """)

class ElijahAIWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Elijah AI")
        self.resize(1440, 900)
        self.setMinimumSize(980, 650)
        self.setStyleSheet(f"QMainWindow {{ background:{BG}; }} QWidget {{ color:{TEXT}; font-family:'Segoe UI'; }}")
        base = QWidget()
        self.setCentralWidget(base)
        outer = QHBoxLayout(base)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        sidebar = QFrame()
        sidebar.setFixedWidth(255)
        sidebar.setStyleSheet(f"background:#151515; border-right:1px solid {BORDER};")
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(17, 22, 17, 18)
        side.setSpacing(12)

        brand = QLabel("✦  ELIJAH AI")
        brand.setStyleSheet("font-size:19px; font-weight:800; letter-spacing:1px;")
        side.addWidget(brand)
        new_chat = QPushButton("+   New thread")
        new_chat.setCursor(Qt.CursorShape.PointingHandCursor)
        new_chat.setStyleSheet(f"QPushButton {{ background:#eeeeee; color:#111; border:0; border-radius:10px; padding:12px; font-weight:700; }} QPushButton:hover {{ background:#d5d5d5; }}")
        side.addWidget(new_chat)
        for label in ("Discover", "Library", "Spaces"):
            b = QPushButton("⌕   " + label)
            b.setStyleSheet(f"QPushButton {{ text-align:left; padding:10px; background:transparent; border:0; color:#c9c9c9; }} QPushButton:hover {{ background:{PANEL2}; border-radius:8px; }}")
            side.addWidget(b)
        section = QLabel("RECENT")
        section.setStyleSheet(f"color:{MUTED}; font-size:10px; font-weight:800; letter-spacing:1.5px; margin-top:22px;")
        side.addWidget(section)
        recent = QListWidget()
        recent.addItems(["AI development roadmap", "Python and TensorFlow", "Local model setup", "Android application UI"])
        recent.setStyleSheet(f"QListWidget {{ background:transparent; border:0; color:#bdbdbd; }} QListWidget::item {{ padding:10px 7px; border-radius:7px; }} QListWidget::item:hover {{ background:{PANEL2}; }}")
        side.addWidget(recent, 1)
        profile = QLabel("●   Elijah AI Studio\n     UI preview")
        profile.setStyleSheet(f"color:#c7c7c7; border-top:1px solid {BORDER}; padding-top:16px;")
        side.addWidget(profile)
        outer.addWidget(sidebar)

        main = QWidget()
        main_col = QVBoxLayout(main)
        main_col.setContentsMargins(34, 22, 34, 22)
        main_col.setSpacing(0)
        top = QHBoxLayout()
        model = QLabel("Elijah AI  ⌄")
        model.setStyleSheet("font-size:15px; font-weight:700;")
        top.addWidget(model)
        top.addStretch()
        for name in ("Share", "Settings"):
            btn = QPushButton(name)
            btn.setStyleSheet(f"QPushButton {{ color:#ccc; background:transparent; border:1px solid {BORDER}; border-radius:8px; padding:8px 13px; }} QPushButton:hover {{ background:{PANEL2}; }}")
            top.addWidget(btn)
        main_col.addLayout(top)
        main_col.addStretch(2)

        center = QWidget()
        center.setMaximumWidth(850)
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(18)
        title = QLabel("Where should we start?")
        title.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        title.setStyleSheet("font-size:34px; font-weight:700;")
        center_layout.addWidget(title)
        subtitle = QLabel("Ask anything. Explore ideas. Build something meaningful.")
        subtitle.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        subtitle.setStyleSheet(f"font-size:14px; color:{MUTED};")
        center_layout.addWidget(subtitle)

        composer = QFrame()
        composer.setStyleSheet(f"QFrame {{ background:{PANEL}; border:1px solid #414141; border-radius:18px; }}")
        comp = QVBoxLayout(composer)
        comp.setContentsMargins(17, 14, 14, 12)
        self.prompt = QTextEdit()
        self.prompt.setPlaceholderText("Ask a follow-up or start a new search...")
        self.prompt.setFixedHeight(92)
        self.prompt.setStyleSheet(f"QTextEdit {{ background:transparent; border:0; color:{TEXT}; font-size:15px; }}")
        comp.addWidget(self.prompt)
        controls = QHBoxLayout()
        attach = QPushButton("+  Attach")
        attach.setStyleSheet(f"QPushButton {{ color:{MUTED}; background:transparent; border:0; padding:6px; }}")
        controls.addWidget(attach)
        controls.addStretch()
        mode = QLabel("Focus  ⌄")
        mode.setStyleSheet(f"color:{MUTED}; padding:8px;")
        controls.addWidget(mode)
        send = QPushButton("↑")
        send.setFixedSize(38, 38)
        send.setStyleSheet("QPushButton { background:#eeeeee; color:#111; border:0; border-radius:19px; font-size:20px; font-weight:700; } QPushButton:hover { background:#ccc; }")
        controls.addWidget(send)
        comp.addLayout(controls)
        center_layout.addWidget(composer)

        chips = QGridLayout()
        chips.setHorizontalSpacing(9)
        chips.setVerticalSpacing(9)
        suggestions = ["Explain a complex topic", "Help me write code", "Compare options", "Explore an idea"]
        for i, label in enumerate(suggestions):
            chip = PillButton(label)
            chip.clicked.connect(lambda checked=False, value=label: self.prompt.setPlainText(value))
            chips.addWidget(chip, i // 2, i % 2)
        center_layout.addLayout(chips)
        main_col.addWidget(center, 0, Qt.AlignmentFlag.AlignHCenter)
        main_col.addStretch(3)

        footer = QLabel("Elijah AI can make mistakes. Check important information.")
        footer.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        footer.setStyleSheet(f"color:#686868; font-size:10px;")
        main_col.addWidget(footer)
        outer.addWidget(main, 1)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 10))
    window = ElijahAIWindow()
    window.show()
    sys.exit(app.exec())
