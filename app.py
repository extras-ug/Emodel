import sys
from pathlib import Path

from ai_logic import (
    analyze_image,
    classify_image,
    create_image_class_folders,
    generate_local_text,
    load_image_classifier,
    load_local_transformer,
    load_text_corpus,
    predict_iris_species,
    predict_masked_characters,
    search_local_corpus,
    train_image_classifier,
    train_local_transformer,
    train_iris_model,
    validate_image_dataset,
)
from PySide6.QtCore import QObject, QThread, QTimer, Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}


class ChatComposer(QPlainTextEdit):
    send_requested = Signal()

    def keyPressEvent(self, event):
        if (
            event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
            and not event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        ):
            self.send_requested.emit()
            return
        super().keyPressEvent(event)


class ChatMessageBubble(QFrame):
    def __init__(self, role, text):
        super().__init__()
        self.role = role
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(4)
        heading = QLabel("You" if role == "user" else "Elijah")
        heading.setStyleSheet("font-weight: 700; color: #64748b;")
        self.content = QLabel(text)
        self.content.setTextFormat(Qt.TextFormat.PlainText)
        self.content.setWordWrap(True)
        self.content.setMaximumWidth(760)
        self.content.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.content.setMinimumWidth(80)
        layout.addWidget(heading)
        layout.addWidget(self.content)
        if role == "user":
            self.setStyleSheet(
                "QFrame { background: #e7f0ff; border-radius: 14px; }"
            )
        else:
            self.setStyleSheet(
                "QFrame { background: #f1f3f5; border-radius: 14px; }"
            )

    def set_text(self, text):
        self.content.setText(text)


class ImagePreview(QLabel):
    def __init__(self, placeholder):
        super().__init__(placeholder)
        self._source_pixmap = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(250, 220)
        self.setStyleSheet(
            "QLabel { background: #f3f4f6; border: 1px solid #d1d5db; "
            "border-radius: 6px; color: #6b7280; }"
        )

    def set_image(self, pixmap):
        self._source_pixmap = pixmap
        if pixmap is None:
            self.clear()
        else:
            self._update_pixmap()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_pixmap()

    def _update_pixmap(self):
        if self._source_pixmap is not None:
            self.setPixmap(
                self._source_pixmap.scaled(
                    self.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )


class ImageModelTrainingWorker(QObject):
    progress = Signal(str)
    completed = Signal(str, object, object, float)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, dataset_path, model_path):
        super().__init__()
        self.dataset_path = dataset_path
        self.model_path = model_path

    def run(self):
        try:
            model, class_names, validation_accuracy = train_image_classifier(
                self.dataset_path,
                self.model_path,
                progress_callback=self.progress.emit,
            )
            self.completed.emit(
                self.model_path, model, class_names, validation_accuracy
            )
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            self.finished.emit()


class TextModelTrainingWorker(QObject):
    progress = Signal(str)
    completed = Signal(str, object, object, object)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, corpus_folder, model_path, architecture):
        super().__init__()
        self.corpus_folder = corpus_folder
        self.model_path = model_path
        self.architecture = architecture

    def run(self):
        try:
            model, metadata, validation_loss = train_local_transformer(
                self.corpus_folder,
                self.model_path,
                architecture=self.architecture,
                progress_callback=self.progress.emit,
            )
            self.completed.emit(
                self.model_path, model, metadata, validation_loss
            )
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            self.finished.emit()


class ChatResponseWorker(QObject):
    completed = Signal(str)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, model, metadata, prompt):
        super().__init__()
        self.model = model
        self.metadata = metadata
        self.prompt = prompt

    def run(self):
        try:
            reply = generate_local_text(
                self.model,
                self.metadata,
                self.prompt,
                max_new_characters=160,
            )
            self.completed.emit(reply)
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            self.finished.emit()


class LocalSearchWorker(QObject):
    completed = Signal(object)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, model, metadata, corpus_folder, query):
        super().__init__()
        self.model = model
        self.metadata = metadata
        self.corpus_folder = corpus_folder
        self.query = query

    def run(self):
        try:
            results = search_local_corpus(
                self.model,
                self.metadata,
                self.corpus_folder,
                self.query,
            )
            self.completed.emit(results)
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            self.finished.emit()


class StudioWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Elijah AI Studio")
        self.resize(1280, 820)
        self.model = None
        self.class_names = None
        self.model_kind = None
        self.model_scaler = None
        self.text_model = None
        self.text_model_metadata = None
        self.bert_model = None
        self.bert_model_metadata = None
        self.text_corpus_path = None
        self.text_training_thread = None
        self.text_training_worker = None
        self.chat_thread = None
        self.chat_worker = None
        self.pending_chat_bubble = None
        self.search_thread = None
        self.search_worker = None
        self.chat_busy = False
        self.conversations = []
        self.active_conversation_index = -1

        root = QWidget()
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        sidebar = QWidget()
        sidebar.setFixedWidth(245)
        sidebar.setStyleSheet("background: #f7f7f8;")
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(14, 18, 14, 14)
        brand = QLabel("✦  Elijah AI")
        brand.setStyleSheet("font-size: 19px; font-weight: 700; padding: 4px;")
        sidebar_layout.addWidget(brand)
        self.new_chat_button = QPushButton("+  New chat")
        self.new_chat_button.clicked.connect(self._new_chat)
        sidebar_layout.addWidget(self.new_chat_button)
        self.chat_nav_button = QPushButton("Chat")
        self.chat_nav_button.clicked.connect(lambda: self.pages.setCurrentIndex(0))
        sidebar_layout.addWidget(self.chat_nav_button)
        self.tools_nav_button = QPushButton("AI tools")
        self.tools_nav_button.clicked.connect(lambda: self.pages.setCurrentIndex(1))
        sidebar_layout.addWidget(self.tools_nav_button)
        recent_label = QLabel("Recent chats")
        recent_label.setStyleSheet(
            "color: #6b7280; font-size: 11px; font-weight: 700; padding: 10px 4px 2px;"
        )
        sidebar_layout.addWidget(recent_label)
        self.conversation_list = QListWidget()
        self.conversation_list.currentRowChanged.connect(self._select_conversation)
        sidebar_layout.addWidget(self.conversation_list, 1)
        local_label = QLabel("Local mode • No API")
        local_label.setStyleSheet("color: #6b7280; padding: 4px;")
        sidebar_layout.addWidget(local_label)
        layout.addWidget(sidebar)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._create_dashboard(), "🏠 Dashboard")
        self.tabs.addTab(self._create_machine_learning(), "📊 Machine Learning")
        self.tabs.addTab(self._create_vision(), "👁️ Computer Vision")
        self.tabs.addTab(self._create_image_ai(), "🧠 Custom Image AI")
        self.tabs.addTab(self._create_text_ai(), "🧠 Text Transformer")
        self.tabs.addTab(self._create_about(), "ℹ️ About")

        self.pages = QStackedWidget()
        self.pages.addWidget(self._create_chat_page())
        tools_page = QWidget()
        tools_layout = QVBoxLayout(tools_page)
        tools_layout.setContentsMargins(14, 14, 14, 14)
        tools_layout.addWidget(self.tabs)
        self.pages.addWidget(tools_page)
        layout.addWidget(self.pages, 1)
        self.setCentralWidget(root)
        self.setStyleSheet(
            "QMainWindow { background: white; }"
            "QPushButton { padding: 9px 12px; border: 1px solid #e5e7eb; "
            "border-radius: 8px; background: white; text-align: left; }"
            "QPushButton:hover { background: #eef0f2; }"
            "QListWidget { border: 0; background: transparent; }"
            "QListWidget::item { padding: 9px; border-radius: 7px; }"
            "QListWidget::item:selected { background: #e5e7eb; color: #111827; }"
        )
        self.statusBar().showMessage("Ready")
        self._new_chat()

    def _create_chat_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        header = QWidget()
        header.setStyleSheet("border-bottom: 1px solid #e5e7eb;")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(24, 14, 24, 14)
        title = QLabel("Elijah")
        title.setStyleSheet("font-size: 17px; font-weight: 700;")
        self.chat_model_status = QLabel("No local chat model loaded")
        self.chat_model_status.setStyleSheet("color: #6b7280;")
        header_layout.addWidget(title)
        header_layout.addStretch()
        header_layout.addWidget(self.chat_model_status)
        layout.addWidget(header)

        self.chat_scroll_area = QScrollArea()
        self.chat_scroll_area.setWidgetResizable(True)
        self.chat_scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.chat_scroll_area.setStyleSheet("background: white;")
        self.chat_messages_widget = QWidget()
        self.chat_messages_layout = QVBoxLayout(self.chat_messages_widget)
        self.chat_messages_layout.setContentsMargins(30, 26, 30, 26)
        self.chat_messages_layout.setSpacing(16)
        self.chat_welcome = QLabel(
            "What would you like to explore?\n\n"
            "This is a local, experimental character-level Transformer. "
            "Train it on text in AI tools first. Its replies are text continuations, "
            "not ChatGPT-quality answers."
        )
        self.chat_welcome.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.chat_welcome.setWordWrap(True)
        self.chat_welcome.setStyleSheet(
            "font-size: 18px; color: #64748b; padding: 32px;"
        )
        self.chat_messages_layout.addStretch()
        self.chat_messages_layout.addWidget(self.chat_welcome)
        self.chat_messages_layout.addStretch()
        self.chat_scroll_area.setWidget(self.chat_messages_widget)
        layout.addWidget(self.chat_scroll_area, 1)

        composer_frame = QFrame()
        composer_frame.setStyleSheet(
            "QFrame { background: white; border-top: 1px solid #e5e7eb; }"
        )
        composer_layout = QVBoxLayout(composer_frame)
        composer_layout.setContentsMargins(32, 12, 32, 8)
        composer = QHBoxLayout()
        self.chat_input = ChatComposer()
        self.chat_input.setPlaceholderText("Message Elijah…")
        self.chat_input.setFixedHeight(92)
        self.chat_input.setStyleSheet(
            "QPlainTextEdit { background: white; border: 1px solid #d1d5db; "
            "border-radius: 14px; padding: 12px; font-size: 14px; }"
        )
        self.chat_input.send_requested.connect(self._send_chat_message)
        self.send_chat_button = QPushButton("Send")
        self.send_chat_button.setFixedWidth(76)
        self.send_chat_button.setFixedHeight(44)
        self.send_chat_button.clicked.connect(self._send_chat_message)
        composer.addWidget(self.chat_input, 1)
        composer.addWidget(self.send_chat_button, 0, Qt.AlignmentFlag.AlignBottom)
        composer_layout.addLayout(composer)
        notice = QLabel(
            "Local-only experimental model • No API • Train with conversation-style text for chat-like output"
        )
        notice.setAlignment(Qt.AlignmentFlag.AlignCenter)
        notice.setStyleSheet("color: #6b7280; font-size: 11px;")
        composer_layout.addWidget(notice)
        layout.addWidget(composer_frame)
        return page

    def _create_text_ai(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        heading = QLabel("Train local text models")
        heading.setStyleSheet("font-size: 20px; font-weight: 600;")
        layout.addWidget(heading)

        explanation = QLabel(
            "No cloud API is used. This small, character-level educational model "
            "trains from scratch on local .txt, .md, .py, .json, and .csv files "
            "(up to 250,000 characters and 512 training windows per run). "
            "A causal Transformer "
            "uses self-attention to continue text. It is not a pretrained or "
            "ChatGPT-quality assistant; use conversation examples such as "
            "'User: Hi\\nAssistant: Hello' to teach reply formatting.\n\n"
            "The BERT-style option is a separate bidirectional masked-character "
            "encoder. It predicts masked characters and supports experimental local "
            "corpus search, but cannot generate chat. "
            "Neither model is full-scale BERT/LLM pretraining."
        )
        explanation.setWordWrap(True)
        layout.addWidget(explanation)

        corpus_controls = QHBoxLayout()
        choose_corpus_button = QPushButton("Choose local text folder…")
        choose_corpus_button.clicked.connect(self._choose_text_corpus)
        corpus_controls.addWidget(choose_corpus_button)
        self.text_corpus_label = QLabel("No text folder selected.")
        self.text_corpus_label.setWordWrap(True)
        corpus_controls.addWidget(self.text_corpus_label, 1)
        layout.addLayout(corpus_controls)

        self.text_architecture_selector = QComboBox()
        self.text_architecture_selector.addItem(
            "Causal Transformer — text continuation / chat experiment",
            "causal_transformer",
        )
        self.text_architecture_selector.addItem(
            "BERT-style encoder — masked character prediction only",
            "bert_style_mlm",
        )
        layout.addWidget(self.text_architecture_selector)

        self.text_model_train_button = QPushButton("Train from scratch and save…")
        self.text_model_train_button.clicked.connect(self._train_text_model)
        layout.addWidget(
            self.text_model_train_button, alignment=Qt.AlignmentFlag.AlignLeft
        )

        load_text_model_button = QPushButton("Load local text model…")
        load_text_model_button.clicked.connect(self._load_text_model)
        layout.addWidget(load_text_model_button, alignment=Qt.AlignmentFlag.AlignLeft)
        self.text_model_status = QLabel("No local text model loaded.")
        self.text_model_status.setWordWrap(True)
        layout.addWidget(self.text_model_status)

        mask_group = QGroupBox("BERT-style masked-character exercise")
        mask_layout = QVBoxLayout(mask_group)
        self.masked_text_input = QLineEdit()
        self.masked_text_input.setPlaceholderText("Type context with one [MASK] marker")
        self.masked_text_input.setText("The quick brown [MASK] jumps")
        predict_mask_button = QPushButton("Predict masked character")
        predict_mask_button.clicked.connect(self._predict_masked_character)
        self.masked_text_result = QLabel(
            "Train or load the BERT-style model to use this exercise."
        )
        self.masked_text_result.setWordWrap(True)
        mask_layout.addWidget(self.masked_text_input)
        mask_layout.addWidget(predict_mask_button, alignment=Qt.AlignmentFlag.AlignLeft)
        mask_layout.addWidget(self.masked_text_result)
        layout.addWidget(mask_group)

        search_group = QGroupBox("Experimental local semantic search")
        search_layout = QVBoxLayout(search_group)
        search_description = QLabel(
            "Search the selected text corpus using the trained BERT-style encoder. "
            "This tiny from-scratch model is experimental and may return weak matches."
        )
        search_description.setWordWrap(True)
        self.semantic_query_input = QLineEdit()
        self.semantic_query_input.setPlaceholderText("Search your local training corpus")
        self.semantic_search_button = QPushButton("Search local corpus")
        self.semantic_search_button.clicked.connect(self._search_local_text)
        self.semantic_search_result = QLabel("No local search performed.")
        self.semantic_search_result.setWordWrap(True)
        search_layout.addWidget(search_description)
        search_layout.addWidget(self.semantic_query_input)
        search_layout.addWidget(
            self.semantic_search_button, alignment=Qt.AlignmentFlag.AlignLeft
        )
        search_layout.addWidget(self.semantic_search_result)
        layout.addWidget(search_group)
        layout.addStretch()

        self.text_corpus_path = None
        return page

    def _new_chat(self):
        conversation = {"title": "New chat", "messages": []}
        self.conversations.append(conversation)
        item = QListWidgetItem(conversation["title"])
        self.conversation_list.addItem(item)
        self.conversation_list.setCurrentRow(len(self.conversations) - 1)
        self.pages.setCurrentIndex(0)
        self.chat_input.setFocus()

    def _select_conversation(self, row):
        if row < 0 or row >= len(self.conversations):
            return
        self.active_conversation_index = row
        self._render_conversation()

    def _render_conversation(self):
        while self.chat_messages_layout.count():
            item = self.chat_messages_layout.takeAt(0)
            widget = item.widget()
            if widget is not None and widget is not self.chat_welcome:
                widget.deleteLater()

        conversation = self.conversations[self.active_conversation_index]
        if conversation["messages"]:
            self.chat_welcome.hide()
            self.chat_messages_layout.addStretch()
            for role, text in conversation["messages"]:
                self._add_chat_bubble(role, text)
        else:
            self.chat_messages_layout.addStretch()
            self.chat_messages_layout.addWidget(self.chat_welcome)
            self.chat_messages_layout.addStretch()
            self.chat_welcome.show()
        self._scroll_chat_to_bottom()

    def _add_chat_bubble(self, role, text):
        if self.chat_messages_layout.indexOf(self.chat_welcome) >= 0:
            while self.chat_messages_layout.count():
                item = self.chat_messages_layout.takeAt(0)
                widget = item.widget()
                if widget is not None and widget is not self.chat_welcome:
                    widget.deleteLater()
        self.chat_welcome.hide()
        bubble = ChatMessageBubble(role, text)
        alignment = (
            Qt.AlignmentFlag.AlignRight
            if role == "user"
            else Qt.AlignmentFlag.AlignLeft
        )
        if self.chat_messages_layout.count():
            self.chat_messages_layout.insertWidget(
                self.chat_messages_layout.count() - 1,
                bubble,
                0,
                alignment,
            )
        else:
            self.chat_messages_layout.addWidget(bubble, 0, alignment)
            self.chat_messages_layout.addStretch()
        self._scroll_chat_to_bottom()
        return bubble

    def _scroll_chat_to_bottom(self):
        QTimer.singleShot(
            0,
            lambda: self.chat_scroll_area.verticalScrollBar().setValue(
                self.chat_scroll_area.verticalScrollBar().maximum()
            ),
        )

    def _send_chat_message(self):
        if self.chat_busy:
            return
        if any(
            thread is not None and thread.isRunning()
            for thread in (
                self.text_training_thread,
                self.image_ai_training_thread,
                self.search_thread,
            )
        ):
            QMessageBox.information(
                self,
                "Local training in progress",
                "Wait for model training to finish before generating chat text.",
            )
            return
        message = self.chat_input.toPlainText().strip()
        if not message:
            return

        self.chat_input.clear()
        conversation = self.conversations[self.active_conversation_index]
        conversation["messages"].append(("user", message))
        if conversation["title"] == "New chat":
            title = message.replace("\n", " ")[:32]
            conversation["title"] = title or "New chat"
            self.conversation_list.item(self.active_conversation_index).setText(
                conversation["title"]
            )
        self._add_chat_bubble("user", message)

        if self.text_model is None or self.text_model_metadata is None:
            reply = (
                "Train a local Causal Transformer in AI tools first, then try again. "
                "For chat-like continuations, include examples formatted as "
                "'User: ...\\nAssistant: ...' in your training text."
            )
            conversation["messages"].append(("assistant", reply))
            self._add_chat_bubble("assistant", reply)
            return

        if self.text_model_metadata.get("architecture") != "causal_transformer":
            reply = (
                "The loaded model is a BERT-style masked-text encoder, not a chat "
                "generator. Train or load a Causal Transformer for chat."
            )
            conversation["messages"].append(("assistant", reply))
            self._add_chat_bubble("assistant", reply)
            return

        prompt = "".join(
            ("User: " if role == "user" else "Assistant: ") + text + "\n"
            for role, text in conversation["messages"][-8:]
        ) + "Assistant:"
        self.chat_busy = True
        self.send_chat_button.setEnabled(False)
        self.new_chat_button.setEnabled(False)
        self.chat_input.setEnabled(False)
        self.conversation_list.setEnabled(False)
        pending_bubble = self._add_chat_bubble("assistant", "Generating locally…")
        self.pending_chat_bubble = pending_bubble
        self.chat_thread = QThread(self)
        self.chat_worker = ChatResponseWorker(
            self.text_model, self.text_model_metadata, prompt
        )
        self.chat_worker.moveToThread(self.chat_thread)
        self.chat_thread.started.connect(self.chat_worker.run)
        self.chat_worker.completed.connect(self._chat_response_completed)
        self.chat_worker.failed.connect(self._chat_response_failed)
        self.chat_worker.finished.connect(self.chat_thread.quit)
        self.chat_thread.finished.connect(self.chat_worker.deleteLater)
        self.chat_thread.finished.connect(self._chat_thread_finished)
        self.chat_thread.finished.connect(self.chat_thread.deleteLater)
        self.chat_thread.start()

    def _chat_response_completed(self, reply):
        reply = reply.strip() or "(The local model did not generate any text.)"
        self.pending_chat_bubble.set_text(reply)
        self.conversations[self.active_conversation_index]["messages"].append(
            ("assistant", reply)
        )
        self.statusBar().showMessage("Local text generation completed.")

    def _chat_response_failed(self, error):
        reply = f"Local generation failed: {error}"
        self.pending_chat_bubble.set_text(reply)
        self.conversations[self.active_conversation_index]["messages"].append(
            ("assistant", reply)
        )
        self.statusBar().showMessage("Local text generation failed.")

    def _chat_thread_finished(self):
        self.chat_busy = False
        self.send_chat_button.setEnabled(True)
        self.new_chat_button.setEnabled(True)
        self.chat_input.setEnabled(True)
        self.conversation_list.setEnabled(True)
        self.chat_thread = None
        self.chat_worker = None
        self.pending_chat_bubble = None

    def _choose_text_corpus(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose local text corpus")
        if not folder:
            return
        try:
            corpus, files = load_text_corpus(folder)
            self.text_corpus_path = Path(folder)
            self.text_corpus_label.setText(
                f"{len(files)} text/code files, {len(corpus):,} characters "
                "(limit: 250,000 characters / 512 windows)"
            )
            self.text_model_status.setText(f"Corpus folder: {folder}")
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Text corpus not ready", str(exc))

    def _train_text_model(self):
        if any(
            thread is not None and thread.isRunning()
            for thread in (
                self.image_ai_training_thread,
                self.text_training_thread,
                self.chat_thread,
                self.search_thread,
            )
        ):
            QMessageBox.information(
                self,
                "Another AI task is running",
                "Wait for the current model task to finish before training.",
            )
            return
        if self.text_corpus_path is None:
            QMessageBox.information(
                self,
                "Choose training text",
                "Choose a folder containing local text/code files first.",
            )
            return
        try:
            load_text_corpus(self.text_corpus_path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Text corpus not ready", str(exc))
            return

        model_file, _ = QFileDialog.getSaveFileName(
            self,
            "Save local Transformer model",
            str(self.text_corpus_path / "elijah_transformer.keras"),
            "Keras model (*.keras)",
        )
        if not model_file:
            return
        model_path = Path(model_file)
        if model_path.suffix.lower() != ".keras":
            model_path = model_path.with_suffix(".keras")

        architecture = self.text_architecture_selector.currentData()
        self.text_model_train_button.setEnabled(False)
        self.text_model_status.setText("Training the selected model from scratch…")
        self.text_training_thread = QThread(self)
        self.text_training_worker = TextModelTrainingWorker(
            str(self.text_corpus_path), str(model_path), architecture
        )
        self.text_training_worker.moveToThread(self.text_training_thread)
        self.text_training_thread.started.connect(self.text_training_worker.run)
        self.text_training_worker.progress.connect(self.text_model_status.setText)
        self.text_training_worker.completed.connect(
            self._text_model_training_completed
        )
        self.text_training_worker.failed.connect(self._text_model_training_failed)
        self.text_training_worker.finished.connect(self.text_training_thread.quit)
        self.text_training_thread.finished.connect(
            self.text_training_worker.deleteLater
        )
        self.text_training_thread.finished.connect(
            self._text_training_thread_finished
        )
        self.text_training_thread.finished.connect(
            self.text_training_thread.deleteLater
        )
        self.text_training_thread.start()

    def _text_model_training_completed(
        self, model_path, model, metadata, validation_loss
    ):
        architecture = metadata["architecture"]
        if architecture == "causal_transformer":
            self.text_model = model
            self.text_model_metadata = metadata
            self.chat_model_status.setText("Local Causal Transformer loaded")
        else:
            self.bert_model = model
            self.bert_model_metadata = metadata
        loss_text = (
            "n/a" if validation_loss is None else f"{validation_loss:.4f}"
        )
        self.text_model_status.setText(
            f"Training complete ({architecture}). Saved model: {model_path}\n"
            f"Tokenizer metadata: {Path(model_path).with_suffix('.metadata.json')}\n"
            f"Validation loss: {loss_text}"
        )

    def _text_model_training_failed(self, error):
        self.text_model_status.setText("Local text-model training failed.")
        QMessageBox.critical(self, "Text-model training failed", error)

    def _text_training_thread_finished(self):
        self.text_model_train_button.setEnabled(True)
        self.text_training_thread = None
        self.text_training_worker = None

    def _load_text_model(self):
        model_file, _ = QFileDialog.getOpenFileName(
            self, "Load local Transformer model", "", "Keras model (*.keras)"
        )
        if not model_file:
            return
        try:
            model, metadata = load_local_transformer(model_file)
            if metadata["architecture"] == "causal_transformer":
                self.text_model = model
                self.text_model_metadata = metadata
                self.chat_model_status.setText("Local Causal Transformer loaded")
            else:
                self.bert_model = model
                self.bert_model_metadata = metadata
            self.text_model_status.setText(
                f"Loaded {metadata['architecture']}: {model_file}"
            )
        except Exception as exc:
            QMessageBox.critical(self, "Could not load local text model", str(exc))

    def _predict_masked_character(self):
        if self.bert_model is None or self.bert_model_metadata is None:
            QMessageBox.information(
                self,
                "No BERT-style model loaded",
                "Train or load the BERT-style masked-text model first.",
            )
            return
        try:
            predictions = predict_masked_characters(
                self.bert_model,
                self.bert_model_metadata,
                self.masked_text_input.text(),
            )
            self.masked_text_result.setText(
                "Top next-character guesses: "
                + ", ".join(
                    f"{character!r} ({probability:.1%})"
                    for character, probability in predictions
                )
            )
        except Exception as exc:
            QMessageBox.warning(self, "Masked prediction failed", str(exc))

    def _search_local_text(self):
        if any(
            thread is not None and thread.isRunning()
            for thread in (
                self.image_ai_training_thread,
                self.text_training_thread,
                self.chat_thread,
                self.search_thread,
            )
        ):
            QMessageBox.information(
                self,
                "Another AI task is running",
                "Wait for the current model task to finish before searching.",
            )
            return
        if self.bert_model is None or self.bert_model_metadata is None:
            QMessageBox.information(
                self,
                "No BERT-style model loaded",
                "Train or load the BERT-style masked-text model first.",
            )
            return
        if self.text_corpus_path is None:
            QMessageBox.information(
                self,
                "Choose a text corpus",
                "Select the local text folder you want to search.",
            )
            return

        self.semantic_search_result.setText("Searching locally…")
        self.semantic_search_button.setEnabled(False)
        self.search_thread = QThread(self)
        self.search_worker = LocalSearchWorker(
            self.bert_model,
            self.bert_model_metadata,
            str(self.text_corpus_path),
            self.semantic_query_input.text(),
        )
        self.search_worker.moveToThread(self.search_thread)
        self.search_thread.started.connect(self.search_worker.run)
        self.search_worker.completed.connect(self._local_search_completed)
        self.search_worker.failed.connect(self._local_search_failed)
        self.search_worker.finished.connect(self.search_thread.quit)
        self.search_thread.finished.connect(self.search_worker.deleteLater)
        self.search_thread.finished.connect(self._local_search_thread_finished)
        self.search_thread.finished.connect(self.search_thread.deleteLater)
        self.search_thread.start()

    def _local_search_completed(self, results):
        self.semantic_search_result.setText(
            "\n\n".join(
                f"{result['source']} · similarity {result['score']:.2f}\n"
                f"{result['text']}"
                for result in results
            )
            or "No matching text found."
        )

    def _local_search_failed(self, error):
        self.semantic_search_result.setText("Local search failed.")
        QMessageBox.warning(self, "Local semantic search failed", error)

    def _local_search_thread_finished(self):
        self.semantic_search_button.setEnabled(True)
        self.search_thread = None
        self.search_worker = None

    def _create_dashboard(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        heading = QLabel("Welcome to Elijah AI Studio")
        heading.setStyleSheet("font-size: 20px; font-weight: 600;")
        layout.addWidget(heading)

        metrics = QHBoxLayout()
        for label, value in (
            ("Application", "Running"),
            ("Core modules", "3"),
            ("Python", "3.12"),
        ):
            group = QGroupBox(label)
            group_layout = QVBoxLayout(group)
            metric = QLabel(value)
            metric.setStyleSheet("font-size: 20px; font-weight: 600;")
            group_layout.addWidget(metric)
            metrics.addWidget(group)
        layout.addLayout(metrics)

        description = QLabel(
            "This application runs locally on your computer with no cloud API.\n\n"
            "Available modules\n"
            "• Train and test a scikit-learn Random Forest or "
            "TensorFlow neural network.\n"
            "• Train tiny attention-based text models from your own local corpus.\n"
            "• Load images and process them using OpenCV.\n"
            "• View model evaluation results and make predictions.\n\n"
            "The text models are educational experiments, not ChatGPT-level systems."
        )
        description.setWordWrap(True)
        description.setStyleSheet("font-size: 15px;")
        layout.addWidget(description)
        layout.addStretch()
        return page

    def _create_machine_learning(self):
        page = QWidget()
        layout = QVBoxLayout(page)

        heading = QLabel("Machine-learning laboratory")
        heading.setStyleSheet("font-size: 20px; font-weight: 600;")
        layout.addWidget(heading)
        layout.addWidget(
            QLabel(
                "Train a model on the built-in Iris dataset with scikit-learn or TensorFlow."
            )
        )

        self.model_selector = QComboBox()
        self.model_selector.addItem("Random Forest (scikit-learn)", "random_forest")
        self.model_selector.addItem("Neural network (TensorFlow)", "tensorflow")
        layout.addWidget(self.model_selector)

        train_button = QPushButton("Train selected model")
        train_button.clicked.connect(self._train_model)
        layout.addWidget(train_button, alignment=Qt.AlignmentFlag.AlignLeft)
        self.accuracy_label = QLabel("Train a model to see evaluation results.")
        layout.addWidget(self.accuracy_label)

        self.report_table = QTableWidget(0, 5)
        self.report_table.setHorizontalHeaderLabels(
            ["Class", "Precision", "Recall", "F1-score", "Support"]
        )
        self.report_table.horizontalHeader().setStretchLastSection(True)
        self.report_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )
        layout.addWidget(self.report_table)

        prediction_group = QGroupBox("Test your own input")
        prediction_layout = QVBoxLayout(prediction_group)
        fields = QGridLayout()
        self.measurements = []
        defaults = [5.1, 3.5, 1.4, 0.2]
        labels = ["Sepal length", "Sepal width", "Petal length", "Petal width"]
        for index, (label, default) in enumerate(zip(labels, defaults)):
            spin_box = QDoubleSpinBox()
            spin_box.setRange(0.0, 10.0)
            spin_box.setSingleStep(0.1)
            spin_box.setDecimals(1)
            spin_box.setValue(default)
            fields.addWidget(QLabel(label), 0, index)
            fields.addWidget(spin_box, 1, index)
            self.measurements.append(spin_box)
        prediction_layout.addLayout(fields)

        predict_button = QPushButton("Predict flower species")
        predict_button.clicked.connect(self._predict_species)
        self.prediction_label = QLabel("Train a model before making a prediction.")
        prediction_layout.addWidget(predict_button)
        prediction_layout.addWidget(self.prediction_label)
        layout.addWidget(prediction_group)
        layout.addStretch()
        return page

    def _create_vision(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        heading = QLabel("Computer-vision laboratory")
        heading.setStyleSheet("font-size: 20px; font-weight: 600;")
        layout.addWidget(heading)

        load_button = QPushButton("Choose image…")
        load_button.clicked.connect(self._load_image)
        layout.addWidget(load_button, alignment=Qt.AlignmentFlag.AlignLeft)

        previews = QHBoxLayout()
        original_group = QGroupBox("Original image")
        original_layout = QVBoxLayout(original_group)
        self.original_preview = ImagePreview("Choose an image to preview")
        original_layout.addWidget(self.original_preview)
        edges_group = QGroupBox("Canny edge detection")
        edges_layout = QVBoxLayout(edges_group)
        self.edges_preview = ImagePreview("Edge preview will appear here")
        edges_layout.addWidget(self.edges_preview)
        previews.addWidget(original_group)
        previews.addWidget(edges_group)
        layout.addLayout(previews)

        self.image_details = QLabel("No image loaded.")
        self.image_details.setWordWrap(True)
        layout.addWidget(self.image_details)
        layout.addStretch()
        return page

    def _create_image_ai(self):
        page = QWidget()
        layout = QVBoxLayout(page)

        heading = QLabel("Train your own image AI")
        heading.setStyleSheet("font-size: 20px; font-weight: 600;")
        layout.addWidget(heading)
        instructions = QLabel(
            "This trains a small convolutional neural network from scratch. "
            "Create one folder per image category and put labeled images inside, "
            "for example:\n"
            "training_images\\cats\\photo1.jpg\n"
            "training_images\\dogs\\photo1.jpg\n\n"
            "Use at least 10 JPG, JPEG, PNG, BMP, or GIF images per category; "
            "100+ per category is recommended "
            "for useful results. Keep separate, varied images for every category."
        )
        instructions.setWordWrap(True)
        layout.addWidget(instructions)

        dataset_buttons = QHBoxLayout()
        create_folders_button = QPushButton("Create class folders…")
        create_folders_button.clicked.connect(self._create_image_dataset_folders)
        choose_dataset_button = QPushButton("Choose dataset folder…")
        choose_dataset_button.clicked.connect(self._choose_image_dataset)
        dataset_buttons.addWidget(create_folders_button)
        dataset_buttons.addWidget(choose_dataset_button)
        dataset_buttons.addStretch()
        layout.addLayout(dataset_buttons)

        self.image_dataset_label = QLabel("No dataset folder selected.")
        self.image_dataset_label.setWordWrap(True)
        layout.addWidget(self.image_dataset_label)

        self.image_ai_train_button = QPushButton("Train and save custom model…")
        self.image_ai_train_button.clicked.connect(self._train_custom_image_model)
        layout.addWidget(
            self.image_ai_train_button, alignment=Qt.AlignmentFlag.AlignLeft
        )

        model_buttons = QHBoxLayout()
        load_model_button = QPushButton("Load saved model…")
        load_model_button.clicked.connect(self._load_custom_image_model)
        classify_image_button = QPushButton("Classify image…")
        classify_image_button.clicked.connect(self._classify_custom_image)
        model_buttons.addWidget(load_model_button)
        model_buttons.addWidget(classify_image_button)
        model_buttons.addStretch()
        layout.addLayout(model_buttons)

        self.image_ai_status = QLabel(
            "Choose an image dataset, or create empty class folders to get started."
        )
        self.image_ai_status.setWordWrap(True)
        layout.addWidget(self.image_ai_status)
        self.image_ai_prediction = QLabel("No custom model loaded.")
        self.image_ai_prediction.setWordWrap(True)
        self.image_ai_prediction.setStyleSheet("font-size: 16px; font-weight: 600;")
        layout.addWidget(self.image_ai_prediction)
        layout.addStretch()
        self.image_dataset_path = None
        self.custom_image_model = None
        self.custom_image_labels = None
        self.image_ai_training_thread = None
        self.image_ai_training_worker = None
        return page

    def _create_about(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        heading = QLabel("About this application")
        heading.setStyleSheet("font-size: 20px; font-weight: 600;")
        layout.addWidget(heading)
        description = QLabel(
            "<b>Elijah AI Studio — Local AI Edition</b><br><br>"
            "This is a local AI-development starter application.<br><br>"
            "<b>Machine learning:</b> scikit-learn and TensorFlow models train "
            "on the Iris dataset; the custom image AI can train a CNN from "
            "your labeled image folders.<br>"
            "<b>Text models:</b> a small causal Transformer uses self-attention "
            "for text continuation; a separate BERT-style encoder learns to "
            "predict masked characters and provides experimental local search.<br>"
            "<b>Computer vision:</b> OpenCV performs image analysis and edge "
            "detection.<br>"
            "<b>Interface:</b> PySide6 provides the desktop application.<br><br>"
            "The text models are small educational models trained from scratch, "
            "not pretrained general-purpose AI. All text/model processing stays "
            "on this computer. Image models use your own labeled images."
        )
        description.setWordWrap(True)
        description.setStyleSheet("font-size: 15px;")
        layout.addWidget(description)
        layout.addStretch()
        return page

    def _create_image_dataset_folders(self):
        labels_text, accepted = QInputDialog.getText(
            self,
            "Create image classes",
            "Enter at least two class names, separated by commas:",
            QLineEdit.EchoMode.Normal,
        )
        if not accepted:
            return

        folder = QFileDialog.getExistingDirectory(
            self, "Choose where to create the class folders"
        )
        if not folder:
            return

        try:
            dataset_path = create_image_class_folders(folder, labels_text.split(","))
            self._set_image_dataset(dataset_path)
            self.image_ai_status.setText(
                "Folders created. Add labeled images to each class folder, then train."
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid class names", str(exc))
        except OSError as exc:
            QMessageBox.critical(self, "Could not create folders", str(exc))

    def _choose_image_dataset(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose image dataset folder")
        if folder:
            self._set_image_dataset(Path(folder))

    def _set_image_dataset(self, dataset_path):
        self.image_dataset_path = dataset_path
        self.image_dataset_label.setText(f"Dataset folder: {dataset_path}")

    def _train_custom_image_model(self):
        if any(
            thread is not None and thread.isRunning()
            for thread in (
                self.text_training_thread,
                self.chat_thread,
                self.search_thread,
            )
        ):
            QMessageBox.information(
                self,
                "Another AI task is running",
                "Wait for the current text-model task to finish before training.",
            )
            return
        if self.image_dataset_path is None:
            QMessageBox.information(
                self,
                "Choose a dataset",
                "Choose a dataset folder or create class folders first.",
            )
            return

        try:
            class_names = validate_image_dataset(self.image_dataset_path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Dataset not ready", str(exc))
            return

        default_name = "custom_image_classifier.keras"
        model_file, _ = QFileDialog.getSaveFileName(
            self,
            "Save trained image model",
            str(self.image_dataset_path / default_name),
            "Keras model (*.keras)",
        )
        if not model_file:
            return
        model_path = Path(model_file)
        if model_path.suffix.lower() != ".keras":
            model_path = model_path.with_suffix(".keras")

        self.image_ai_train_button.setEnabled(False)
        self.image_ai_status.setText(
            f"Training from scratch with {len(class_names)} classes…"
        )
        self.image_ai_training_thread = QThread(self)
        self.image_ai_training_worker = ImageModelTrainingWorker(
            str(self.image_dataset_path), str(model_path)
        )
        self.image_ai_training_worker.moveToThread(self.image_ai_training_thread)
        self.image_ai_training_thread.started.connect(
            self.image_ai_training_worker.run
        )
        self.image_ai_training_worker.progress.connect(self.image_ai_status.setText)
        self.image_ai_training_worker.completed.connect(
            self._custom_image_training_completed
        )
        self.image_ai_training_worker.failed.connect(
            self._custom_image_training_failed
        )
        self.image_ai_training_worker.finished.connect(
            self.image_ai_training_thread.quit
        )
        self.image_ai_training_thread.finished.connect(
            self.image_ai_training_worker.deleteLater
        )
        self.image_ai_training_thread.finished.connect(
            self._custom_image_training_thread_finished
        )
        self.image_ai_training_thread.finished.connect(
            self.image_ai_training_thread.deleteLater
        )
        self.image_ai_training_thread.start()

    def _custom_image_training_completed(
        self, model_path, model, class_names, validation_accuracy
    ):
        self.custom_image_model = model
        self.custom_image_labels = list(class_names)
        self.image_ai_prediction.setText(
            "Training complete. Model saved to:\n"
            f"{model_path}\n"
            f"Class labels saved to: {Path(model_path).with_suffix('.labels.json')}"
        )
        self.image_ai_status.setText(
            f"Your custom model is ready. Validation accuracy: "
            f"{validation_accuracy:.1%}. Choose an image to classify it."
        )

    def _custom_image_training_failed(self, error):
        self.image_ai_status.setText("Custom image model training failed.")
        QMessageBox.critical(self, "Image model training failed", error)

    def _custom_image_training_thread_finished(self):
        self.image_ai_train_button.setEnabled(True)
        self.image_ai_training_thread = None
        self.image_ai_training_worker = None

    def _load_custom_image_model(self):
        model_file, _ = QFileDialog.getOpenFileName(
            self, "Load saved image model", "", "Keras model (*.keras)"
        )
        if not model_file:
            return

        try:
            self.custom_image_model, class_names = load_image_classifier(model_file)
            self.custom_image_labels = class_names
            self.image_ai_prediction.setText(f"Loaded model: {model_file}")
            self.image_ai_status.setText(
                "Saved model loaded. Choose an image to classify it."
            )
        except Exception as exc:
            QMessageBox.critical(self, "Could not load image model", str(exc))

    def _classify_custom_image(self):
        if self.custom_image_model is None or self.custom_image_labels is None:
            QMessageBox.information(
                self,
                "No image model loaded",
                "Train a custom model or load a saved model first.",
            )
            return

        image_file, _ = QFileDialog.getOpenFileName(
            self,
            "Choose image to classify",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp)",
        )
        if not image_file:
            return

        try:
            class_name, confidence = classify_image(
                self.custom_image_model, image_file, self.custom_image_labels
            )
            self.image_ai_prediction.setText(
                f"Prediction: {class_name} ({confidence:.1%} confidence)\n"
                f"Image: {image_file}"
            )
            self.image_ai_status.setText("Image classification completed.")
        except Exception as exc:
            QMessageBox.critical(self, "Image classification failed", str(exc))

    def closeEvent(self, event):
        active_threads = (
            self.image_ai_training_thread,
            self.text_training_thread,
            self.chat_thread,
            self.search_thread,
        )
        if any(thread is not None and thread.isRunning() for thread in active_threads):
            QMessageBox.information(
                self,
                "AI task in progress",
                "Wait for local training or generation to finish before closing the app.",
            )
            event.ignore()
            return
        event.accept()

    def _train_model(self):
        if any(
            thread is not None and thread.isRunning()
            for thread in (
                self.image_ai_training_thread,
                self.text_training_thread,
                self.chat_thread,
                self.search_thread,
            )
        ):
            QMessageBox.information(
                self,
                "Another AI task is running",
                "Wait for the current model task to finish before training.",
            )
            return
        try:
            model_kind = self.model_selector.currentData()
            result = train_iris_model(model_kind)
            self.model = result["model"]
            self.class_names = result["class_names"]
            self.model_kind = result["model_kind"]
            self.model_scaler = result["scaler"]
            self.accuracy_label.setText(
                f"{self.model_selector.currentText()} — "
                f"test accuracy: {result['accuracy']:.1%}"
            )
            self._show_classification_report(result["report"])
            self.prediction_label.setText("Enter measurements and predict a species.")
            self.statusBar().showMessage(
                f"{self.model_selector.currentText()} training completed."
            )
        except Exception as exc:
            QMessageBox.critical(self, "Training failed", str(exc))
            self.statusBar().showMessage("Training failed.")

    def _show_classification_report(self, report):
        rows = [
            "setosa",
            "versicolor",
            "virginica",
            "accuracy",
            "macro avg",
            "weighted avg",
        ]
        self.report_table.setRowCount(len(rows))
        for row_index, name in enumerate(rows):
            if name == "accuracy":
                row = [
                    name,
                    "",
                    "",
                    f"{report[name]:.3f}",
                    str(
                        sum(
                            report[class_name]["support"]
                            for class_name in self.class_names
                        )
                    ),
                ]
            else:
                values = report[name]
                row = [
                    name,
                    f"{values['precision']:.3f}",
                    f"{values['recall']:.3f}",
                    f"{values['f1-score']:.3f}",
                    str(int(values["support"])),
                ]
            for column_index, value in enumerate(row):
                self.report_table.setItem(
                    row_index, column_index, QTableWidgetItem(value)
                )

    def _predict_species(self):
        if self.model is None or self.class_names is None:
            QMessageBox.information(
                self, "Model not trained", "Train the sample model first."
            )
            return

        values = [field.value() for field in self.measurements]
        self.prediction_label.setText(
            "Predicted species: "
            + predict_iris_species(
                self.model,
                self.model_kind,
                self.model_scaler,
                values,
                self.class_names,
            )
        )

    def _load_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose an image",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp)",
        )
        if not file_path:
            return

        try:
            analysis = analyze_image(file_path)
            image = analysis["image"]
            pixels = analysis["pixels"]
            original_qimage = QImage(
                pixels.data,
                image.width,
                image.height,
                pixels.strides[0],
                QImage.Format.Format_RGB888,
            ).copy()
            self.original_preview.set_image(QPixmap.fromImage(original_qimage))
            self.image_details.setText(
                f"Dimensions: {image.width} × {image.height} pixels\n"
                f"Average pixel intensity: "
                f"{analysis['average_intensity']:.2f} / 255"
            )

            edges = analysis["edges"]
            if edges is None:
                self.edges_preview.set_image(None)
                QMessageBox.warning(
                    self,
                    "OpenCV is missing",
                    "Install OpenCV to enable edge detection: "
                    "pip install opencv-python",
                )
                self.statusBar().showMessage("Image loaded; OpenCV is not installed.")
                return

            edges_qimage = QImage(
                edges.data,
                edges.shape[1],
                edges.shape[0],
                edges.strides[0],
                QImage.Format.Format_Grayscale8,
            ).copy()
            self.edges_preview.set_image(QPixmap.fromImage(edges_qimage))
            self.statusBar().showMessage("Image processing completed.")
        except Exception as exc:
            QMessageBox.critical(self, "Image processing failed", str(exc))
            self.statusBar().showMessage("Image processing failed.")


def main():
    app = QApplication(sys.argv)
    window = StudioWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
