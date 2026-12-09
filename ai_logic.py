import json
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image


IMAGE_SIZE = (160, 160)
TRAINING_IMAGE_EXTENSIONS = {".bmp", ".gif", ".jpeg", ".jpg", ".png"}
TEXT_EXTENSIONS = {".csv", ".json", ".md", ".py", ".txt"}
TEXT_SEQUENCE_LENGTH = 64
MAX_TRAINING_CHARACTERS = 250_000
MAX_TRAINING_EXAMPLES = 512


def _load_tensorflow():
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import tensorflow as tf

    return tf


def create_image_class_folders(parent_folder, class_names):
    names = [name.strip() for name in class_names if name.strip()]
    if len(names) < 2:
        raise ValueError("Enter at least two class names.")
    if any(
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _-]*", name) for name in names
    ):
        raise ValueError(
            "Use letters, numbers, spaces, underscores, and hyphens only."
        )
    if len({name.casefold() for name in names}) != len(names):
        raise ValueError("Each class name must be unique.")

    parent = Path(parent_folder)
    for name in names:
        (parent / name).mkdir(parents=True, exist_ok=True)
    return parent


def validate_image_dataset(dataset_path):
    dataset = Path(dataset_path)
    if not dataset.is_dir():
        raise ValueError(f"Dataset folder does not exist: {dataset}")

    class_folders = sorted(folder for folder in dataset.iterdir() if folder.is_dir())
    if len(class_folders) < 2:
        raise ValueError(
            "The dataset folder must contain at least two class subfolders."
        )

    insufficient_classes = []
    for folder in class_folders:
        image_count = sum(
            1
            for path in folder.rglob("*")
            if path.is_file() and path.suffix.lower() in TRAINING_IMAGE_EXTENSIONS
        )
        if image_count < 10:
            insufficient_classes.append(f"{folder.name} ({image_count})")
    if insufficient_classes:
        raise ValueError(
            "Add at least 10 supported image files to every class folder. "
            "Too few images in: " + ", ".join(insufficient_classes)
        )
    return [folder.name for folder in class_folders]


def train_iris_model(model_kind):
    from sklearn.datasets import load_iris
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.model_selection import train_test_split

    data = load_iris()
    x_train, x_test, y_train, y_test = train_test_split(
        data.data,
        data.target,
        test_size=0.25,
        random_state=42,
        stratify=data.target,
    )
    scaler = None

    if model_kind == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        model = RandomForestClassifier(n_estimators=150, random_state=42)
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
    elif model_kind == "tensorflow":
        from sklearn.preprocessing import StandardScaler

        tf = _load_tensorflow()

        scaler = StandardScaler()
        x_train_scaled = scaler.fit_transform(x_train)
        x_test_scaled = scaler.transform(x_test)
        tf.keras.utils.set_random_seed(42)
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(x_train.shape[1],)),
                tf.keras.layers.Dense(32, activation="relu"),
                tf.keras.layers.Dense(16, activation="relu"),
                tf.keras.layers.Dense(len(data.target_names), activation="softmax"),
            ]
        )
        model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        model.fit(
            x_train_scaled,
            y_train,
            epochs=40,
            batch_size=16,
            verbose=0,
        )
        predictions = np.argmax(model.predict(x_test_scaled, verbose=0), axis=1)
    else:
        raise ValueError(f"Unsupported model type: {model_kind}")

    report = classification_report(
        y_test,
        predictions,
        target_names=data.target_names,
        output_dict=True,
    )
    return {
        "model": model,
        "class_names": data.target_names,
        "model_kind": model_kind,
        "scaler": scaler,
        "accuracy": accuracy_score(y_test, predictions),
        "report": report,
    }


def predict_iris_species(model, model_kind, scaler, values, class_names):
    if model_kind == "tensorflow":
        if scaler is None:
            raise ValueError("The TensorFlow model is missing its feature scaler.")
        values = scaler.transform([values])
        prediction = int(np.argmax(model.predict(values, verbose=0), axis=1)[0])
    else:
        prediction = int(model.predict([values])[0])
    return str(class_names[prediction])


def train_image_classifier(dataset_path, model_path, progress_callback=None):
    tf = _load_tensorflow()

    dataset_path = str(dataset_path)
    model_path = Path(model_path)
    if progress_callback:
        progress_callback("Loading image data and building the CNN...")

    train_data = tf.keras.utils.image_dataset_from_directory(
        dataset_path,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=IMAGE_SIZE,
        batch_size=32,
    )
    validation_data = tf.keras.utils.image_dataset_from_directory(
        dataset_path,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=IMAGE_SIZE,
        batch_size=32,
    )
    class_names = train_data.class_names
    autotune = tf.data.AUTOTUNE
    train_data = train_data.prefetch(buffer_size=autotune)
    validation_data = validation_data.prefetch(buffer_size=autotune)

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(*IMAGE_SIZE, 3)),
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.Rescaling(1.0 / 255),
            tf.keras.layers.Conv2D(32, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(64, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(128, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(len(class_names), activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    def report_epoch(epoch, logs):
        if progress_callback:
            logs = logs or {}
            accuracy = logs.get("accuracy", 0.0)
            val_accuracy = logs.get("val_accuracy", 0.0)
            progress_callback(
                f"Epoch {epoch + 1}/30 — "
                f"training accuracy {accuracy:.1%}, "
                f"validation accuracy {val_accuracy:.1%}"
            )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.LambdaCallback(on_epoch_end=report_epoch),
    ]
    tf.keras.utils.set_random_seed(42)
    model.fit(
        train_data,
        validation_data=validation_data,
        epochs=30,
        callbacks=callbacks,
        verbose=0,
    )
    _, validation_accuracy = model.evaluate(validation_data, verbose=0)

    model.save(model_path)
    labels_path = model_path.with_suffix(".labels.json")
    with labels_path.open("w", encoding="utf-8") as labels_file:
        json.dump(class_names, labels_file, ensure_ascii=False, indent=2)
    return model, class_names, float(validation_accuracy)


def load_image_classifier(model_path):
    tf = _load_tensorflow()

    model_path = Path(model_path)
    labels_path = model_path.with_suffix(".labels.json")
    if not labels_path.is_file():
        raise FileNotFoundError(
            f"Could not find the matching class-label file: {labels_path}"
        )

    with labels_path.open("r", encoding="utf-8") as labels_file:
        class_names = json.load(labels_file)
    if not isinstance(class_names, list) or not class_names or not all(
        isinstance(name, str) for name in class_names
    ):
        raise ValueError("The class-label file has an invalid format.")

    return tf.keras.models.load_model(model_path), class_names


def classify_image(model, image_path, class_names):
    with Image.open(image_path) as source:
        image = source.convert("RGB").resize(IMAGE_SIZE)
    image_array = np.expand_dims(np.asarray(image, dtype=np.float32), axis=0)
    scores = model.predict(image_array, verbose=0)[0]
    class_index = int(np.argmax(scores))
    if class_index >= len(class_names):
        raise ValueError("The model output does not match the saved class labels.")
    return str(class_names[class_index]), float(scores[class_index])


def analyze_image(image_path):
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    pixels = np.asarray(image)
    try:
        import cv2
    except ImportError:
        edges = None
    else:
        gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 100, 200)

    return {
        "image": image,
        "pixels": pixels,
        "average_intensity": float(pixels.mean()),
        "edges": edges,
    }


def load_text_corpus(folder_path):
    folder = Path(folder_path)
    if not folder.is_dir():
        raise ValueError(f"Text corpus folder does not exist: {folder}")

    files = sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in TEXT_EXTENSIONS
    )
    if not files:
        raise ValueError(
            "The selected folder has no supported .txt, .md, .py, .json, or .csv files."
        )

    parts = []
    character_count = 0
    for path in files:
        remaining = MAX_TRAINING_CHARACTERS - character_count
        if remaining <= 0:
            break
        try:
            with path.open("r", encoding="utf-8") as corpus_file:
                text = corpus_file.read(remaining)
        except UnicodeDecodeError as exc:
            raise ValueError(f"File is not valid UTF-8 text: {path}") from exc
        parts.append(text)
        character_count += len(text)

    corpus = "\n\n".join(parts)[:MAX_TRAINING_CHARACTERS]
    if len(corpus) < 1024:
        raise ValueError(
            "Add at least 1,024 characters of training text. "
            "More varied text is needed for useful results."
        )
    if len(set(corpus)) < 8:
        raise ValueError("The corpus needs at least 8 distinct characters.")
    return corpus, files


def _build_text_transformer(vocabulary_size, sequence_length, causal):
    tf = _load_tensorflow()

    token_ids = tf.keras.Input(
        shape=(sequence_length,), dtype="int32", name="token_ids"
    )
    positions = tf.keras.Input(
        shape=(sequence_length,), dtype="int32", name="positions"
    )
    token_embedding = tf.keras.layers.Embedding(
        vocabulary_size + (0 if causal else 1), 32, name="token_embedding"
    )(token_ids)
    position_embedding = tf.keras.layers.Embedding(
        sequence_length, 32, name="position_embedding"
    )(positions)
    values = tf.keras.layers.Add()([token_embedding, position_embedding])

    normalized = tf.keras.layers.LayerNormalization()(values)
    attention = tf.keras.layers.MultiHeadAttention(
        num_heads=2, key_dim=16, name="self_attention"
    )(
        normalized,
        normalized,
        use_causal_mask=causal,
    )
    values = tf.keras.layers.Add()([values, attention])

    normalized = tf.keras.layers.LayerNormalization()(values)
    feed_forward = tf.keras.layers.Dense(64, activation="gelu")(normalized)
    feed_forward = tf.keras.layers.Dense(32)(feed_forward)
    values = tf.keras.layers.Add()([values, feed_forward])
    encoded_values = tf.keras.layers.LayerNormalization(name="encoder_output")(values)
    outputs = tf.keras.layers.Dense(vocabulary_size, activation="softmax")(
        encoded_values
    )
    return tf.keras.Model(inputs=[token_ids, positions], outputs=outputs)


def train_local_transformer(
    corpus_folder,
    model_path,
    architecture="causal_transformer",
    progress_callback=None,
    epochs=5,
):
    tf = _load_tensorflow()

    corpus, source_files = load_text_corpus(corpus_folder)
    vocabulary = sorted(set(corpus))
    char_to_id = {character: index for index, character in enumerate(vocabulary)}
    encoded = np.fromiter(
        (char_to_id[character] for character in corpus), dtype=np.int32
    )
    sequence_length = TEXT_SEQUENCE_LENGTH
    stride = sequence_length // 2
    causal = architecture == "causal_transformer"
    if not causal and architecture != "bert_style_mlm":
        raise ValueError(f"Unsupported text model architecture: {architecture}")

    sample_width = sequence_length + 1 if causal else sequence_length
    starts = np.arange(0, len(encoded) - sample_width, stride, dtype=np.int32)
    if len(starts) > MAX_TRAINING_EXAMPLES:
        selected = np.linspace(
            0, len(starts) - 1, MAX_TRAINING_EXAMPLES, dtype=np.int32
        )
        starts = starts[selected]
    examples = [encoded[start : start + sample_width] for start in starts]
    if len(examples) < 10:
        raise ValueError("The corpus is too short to create enough training examples.")

    batches = np.asarray(examples, dtype=np.int32)
    sample_weights = None
    if causal:
        inputs = batches[:, :-1]
        targets = batches[:, 1:]
    else:
        targets = batches.copy()
        inputs = batches.copy()
        rng = np.random.default_rng(42)
        masked_positions = rng.random(inputs.shape) < 0.15
        empty_rows = np.flatnonzero(~masked_positions.any(axis=1))
        for row in empty_rows:
            masked_positions[row, rng.integers(sequence_length)] = True

        mask_token_id = len(vocabulary)
        replacement_choices = rng.random(inputs.shape)
        inputs[masked_positions] = mask_token_id
        random_positions = masked_positions & (replacement_choices < 0.1)
        inputs[random_positions] = rng.integers(
            len(vocabulary), size=int(random_positions.sum())
        )
        unchanged_positions = masked_positions & (replacement_choices >= 0.9)
        inputs[unchanged_positions] = targets[unchanged_positions]
        sample_weights = masked_positions.astype(np.float32)

    position_ids = np.tile(np.arange(sequence_length, dtype=np.int32), (len(inputs), 1))
    tf.keras.utils.set_random_seed(42)
    model = _build_text_transformer(
        len(vocabulary), sequence_length, causal=causal
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["sparse_categorical_accuracy"],
    )

    def report_epoch(epoch, logs):
        if progress_callback:
            logs = logs or {}
            accuracy = logs.get("sparse_categorical_accuracy", 0.0)
            progress_callback(
                f"Epoch {epoch + 1}/{epochs} — "
                f"character prediction accuracy {accuracy:.1%}"
            )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=2,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.LambdaCallback(on_epoch_end=report_epoch),
    ]
    fit_options = {}
    if sample_weights is not None:
        fit_options["sample_weight"] = sample_weights
    history = model.fit(
        [inputs, position_ids],
        targets,
        validation_split=0.1,
        batch_size=8,
        epochs=epochs,
        callbacks=callbacks,
        verbose=0,
        **fit_options,
    )

    model_path = Path(model_path)
    model.save(model_path)
    metadata = {
        "architecture": architecture,
        "vocabulary": vocabulary,
        "sequence_length": sequence_length,
        "mask_token_id": len(vocabulary) if not causal else None,
        "training_characters": len(corpus),
        "training_examples": len(inputs),
        "training_files": [path.name for path in source_files],
    }
    metadata_path = model_path.with_suffix(".metadata.json")
    with metadata_path.open("w", encoding="utf-8") as metadata_file:
        json.dump(metadata, metadata_file, ensure_ascii=False, indent=2)
    validation_loss = history.history.get("val_loss", [None])[-1]
    return model, metadata, validation_loss


def load_local_transformer(model_path):
    tf = _load_tensorflow()

    model_path = Path(model_path)
    metadata_path = model_path.with_suffix(".metadata.json")
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Could not find the matching tokenizer metadata: {metadata_path}"
        )
    with metadata_path.open("r", encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)
    if (
        metadata.get("architecture") not in {"causal_transformer", "bert_style_mlm"}
        or not isinstance(metadata.get("vocabulary"), list)
        or not isinstance(metadata.get("sequence_length"), int)
    ):
        raise ValueError("The local language-model metadata is invalid.")
    return tf.keras.models.load_model(model_path), metadata


def generate_local_text(model, metadata, prompt, max_new_characters=160, temperature=0.8):
    if metadata.get("architecture") != "causal_transformer":
        raise ValueError(
            "A BERT-style masked encoder cannot generate chat replies. "
            "Load a causal Transformer model for chat."
        )
    vocabulary = metadata["vocabulary"]
    char_to_id = {character: index for index, character in enumerate(vocabulary)}
    context = [char_to_id[character] for character in prompt if character in char_to_id]
    if not context:
        raise ValueError(
            "The prompt has no characters found in the model's training vocabulary."
        )

    sequence_length = metadata["sequence_length"]
    position_ids = np.arange(sequence_length, dtype=np.int32)[None, :]
    generated = []
    random_generator = np.random.default_rng()

    for _ in range(max_new_characters):
        window = context[-sequence_length:]
        padding_id = char_to_id.get(" ", 0)
        padded = [padding_id] * (sequence_length - len(window)) + window
        probabilities = model(
            [
                np.asarray([padded], dtype=np.int32),
                position_ids,
            ],
            training=False,
        ).numpy()[0, -1]
        if probabilities.shape[0] != len(vocabulary):
            raise ValueError("The model output does not match its saved vocabulary.")
        log_probabilities = np.log(np.maximum(probabilities, 1e-8)) / max(
            temperature, 0.1
        )
        probabilities = np.exp(log_probabilities - np.max(log_probabilities))
        probabilities /= probabilities.sum()
        next_id = int(random_generator.choice(len(vocabulary), p=probabilities))
        context.append(next_id)
        generated.append(vocabulary[next_id])

    return "".join(generated)


def predict_masked_characters(model, metadata, text, limit=5):
    if metadata.get("architecture") != "bert_style_mlm":
        raise ValueError("Load a BERT-style masked-text model first.")
    if text.count("[MASK]") != 1:
        raise ValueError("Include exactly one [MASK] marker in the text.")

    vocabulary = metadata["vocabulary"]
    char_to_id = {character: index for index, character in enumerate(vocabulary)}
    before, after = text.split("[MASK]")
    context = [char_to_id[char] for char in before if char in char_to_id]
    mask_position = len(context)
    context.append(metadata["mask_token_id"])
    context.extend(char_to_id[char] for char in after if char in char_to_id)

    sequence_length = metadata["sequence_length"]
    start = max(0, mask_position - sequence_length // 2)
    window = context[start : start + sequence_length]
    adjusted_mask_position = mask_position - start
    if adjusted_mask_position >= sequence_length:
        adjusted_mask_position = sequence_length - 1
        window[-1] = metadata["mask_token_id"]
    padding_id = char_to_id.get(" ", 0)
    window = [padding_id] * (sequence_length - len(window)) + window
    adjusted_mask_position += sequence_length - len(context[start : start + sequence_length])

    probabilities = model(
        [
            np.asarray([window], dtype=np.int32),
            np.arange(sequence_length, dtype=np.int32)[None, :],
        ],
        training=False,
    ).numpy()[0, adjusted_mask_position]
    if probabilities.shape[0] != len(vocabulary):
        raise ValueError("The model output does not match its saved vocabulary.")
    best_ids = np.argsort(probabilities)[-limit:][::-1]
    return [
        (vocabulary[int(index)], float(probabilities[index])) for index in best_ids
    ]


def search_local_corpus(model, metadata, corpus_folder, query, limit=5):
    if metadata.get("architecture") != "bert_style_mlm":
        raise ValueError(
            "Load a BERT-style masked-text model before searching the corpus."
        )
    if not query.strip():
        raise ValueError("Enter a search query.")

    vocabulary = metadata["vocabulary"]
    char_to_id = {character: index for index, character in enumerate(vocabulary)}
    query_ids = [char_to_id[character] for character in query if character in char_to_id]
    if not query_ids:
        raise ValueError("The query has no characters from the model vocabulary.")

    folder = Path(corpus_folder)
    if not folder.is_dir():
        raise ValueError(f"Corpus folder does not exist: {folder}")
    document_chunks = []
    characters_read = 0
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in TEXT_EXTENSIONS:
            continue
        remaining = MAX_TRAINING_CHARACTERS - characters_read
        if remaining <= 0:
            break
        try:
            with path.open("r", encoding="utf-8") as text_file:
                text = text_file.read(remaining)
        except UnicodeDecodeError as exc:
            raise ValueError(f"File is not valid UTF-8 text: {path}") from exc
        characters_read += len(text)
        for offset in range(0, len(text), TEXT_SEQUENCE_LENGTH // 2):
            snippet = text[offset : offset + TEXT_SEQUENCE_LENGTH].strip()
            if len(snippet) >= 8:
                document_chunks.append((path.name, snippet))

    if not document_chunks:
        raise ValueError("No searchable text was found in the selected folder.")
    if len(document_chunks) > MAX_TRAINING_EXAMPLES:
        chosen = np.linspace(
            0, len(document_chunks) - 1, MAX_TRAINING_EXAMPLES, dtype=np.int32
        )
        document_chunks = [document_chunks[index] for index in chosen]

    sequence_length = metadata["sequence_length"]
    padding_id = char_to_id.get(" ", 0)
    position_ids = np.tile(
        np.arange(sequence_length, dtype=np.int32), (len(document_chunks) + 1, 1)
    )
    token_ids = np.full(
        (len(document_chunks) + 1, sequence_length),
        padding_id,
        dtype=np.int32,
    )
    lengths = []
    all_text = [query] + [snippet for _, snippet in document_chunks]
    for row, text in enumerate(all_text):
        ids = [char_to_id[character] for character in text if character in char_to_id]
        if row == 0 and not ids:
            raise ValueError("The query has no recognized characters.")
        ids = ids[-sequence_length:]
        lengths.append(len(ids))
        token_ids[row, : len(ids)] = ids

    tf = _load_tensorflow()

    encoder = tf.keras.Model(
        inputs=model.inputs,
        outputs=model.get_layer("encoder_output").output,
    )
    vectors = encoder([token_ids, position_ids], training=False).numpy()
    pooled = np.stack(
        [
            vectors[index, :length].mean(axis=0)
            for index, length in enumerate(lengths)
        ]
    )
    norms = np.linalg.norm(pooled, axis=1, keepdims=True)
    pooled = pooled / np.maximum(norms, 1e-8)
    similarities = pooled[1:] @ pooled[0]
    best = np.argsort(similarities)[-limit:][::-1]
    return [
        {
            "source": document_chunks[index][0],
            "text": document_chunks[index][1],
            "score": float(similarities[index]),
        }
        for index in best
    ]
