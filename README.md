# Elijah AI Studio — Local AI Edition

A standalone Python 3.12 AI development starter for Windows.

## Included
- ChatGPT-inspired local chat interface with recent conversations.
- Train a small causal Transformer with self-attention from local text/code files, then use it for experimental character-level text continuation.
- Train a separate BERT-style bidirectional masked-character model for masked-character prediction and experimental local corpus search. This is a small educational encoder, not pretrained BERT and not a chat generator.
- Machine learning: train a scikit-learn Random Forest or TensorFlow neural network on the Iris dataset and make predictions.
- Custom image AI: train a TensorFlow convolutional neural network from scratch, save it, load it later, and classify new images.
- Computer vision: upload images, inspect dimensions and pixel intensity, and run OpenCV Canny edge detection.
- PySide6 desktop graphical interface.
- Recent chats are held in memory for the current app session and are not uploaded or persisted.

## Local text models
- No chat, prompt, or training data is sent to a cloud API.
- The text trainer reads `.txt`, `.md`, `.py`, `.json`, and `.csv` files from a selected local folder. Each run uses at most the first 250,000 characters, samples up to 512 training windows, and requires at least 1,024 characters.
- The causal model is a tiny character-level Transformer trained from scratch. It predicts text continuations and will not have ChatGPT-level conversation ability. Conversation-formatted examples (such as `User: Hi\nAssistant: Hello`) are more appropriate than unrelated documents if you want chat-like output.
- The BERT-style option trains a separate masked-character encoder. It can suggest characters for a `[MASK]` marker and produce experimental local similarity-search results from its learned representations. Search quality is limited; this is not full pretrained BERT or a chat generator.
- With 4 GB RAM and 32 MB VRAM, training may be slow. The application limits TensorFlow threading and prevents its text training, image training, and chat-generation jobs from running simultaneously.
- Saved `.keras` models have matching `.metadata.json` tokenizer files; keep both together.

## Code layout
- `app.py` contains the PySide6 interface and UI event handling.
- `ai_logic.py` contains model training, predictions, dataset validation, and image processing. It has no GUI dependencies.

## Train a custom image model
1. In the **Custom Image AI** tab, create class folders or choose a dataset folder.
2. Organize images into one subfolder per category, for example `cats\` and `dogs\`.
3. Add at least 10 supported images (`.jpg`, `.jpeg`, `.png`, `.bmp`, or `.gif`) to each category; 100+ varied images per category is recommended.
4. Choose **Train and save custom model**. Training runs locally from scratch and saves a `.keras` model plus a `.labels.json` file beside it.
5. Use **Classify image** to test a new image, or load the saved model and matching labels later.

## Not required
- Ollama
- API keys
- External AI servers

## Run
1. Extract this ZIP.
2. Double-click `launch.bat`.
3. Wait while Python installs the dependencies and opens the desktop application.

Requires Python 3.12 and an internet connection for the initial package installation.
TensorFlow is a large dependency, so its first installation may take several minutes.
