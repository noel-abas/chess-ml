
"""Technical documentation and ML experiment results."""

import numpy as np
import pandas as pd
import streamlit as st

from models.predict_mate import load_model


def render_overview():

    st.header("Mating Risk Prediction Model")

    a, b, c = st.columns(3)

    a.metric("Algorithm", "Logistic Regression")
    b.metric("Training examples", "10,124")
    c.metric("Raw features", "13")

    a, b, c = st.columns(3)

    a.metric("Positive examples", "860")
    b.metric("Validation AP", "0.385")
    c.metric("Regularization", "0.0001")

    st.subheader("Research Objective")

    st.write("""
    Can supervised machine learning identify moves
    associated with newly introduced opponent forced
    mating opportunities in 2–5 moves without performing
    chess engine search during inference?
    """)

    st.subheader("Classification Target")

    st.table({
        "Label": [0, 1],
        "Definition": [
            "No opponent forced mate found within search budget",
            "Newly introduced opponent forced mate in 2–5"
        ]
    })

    st.subheader("Model Development Pipeline")

    stages = [
        "Data collection",
        "Data transformation",
        "Feature extraction",
        "Label generation",
        "Data preprocessing",
        "Supervised learning",
        "Model inference"
    ]

    for index, stage in enumerate(stages, 1):

        with st.container(border=True):

            st.write(f"**{index}. {stage}**")

    st.subheader("Limitations")

    st.write("""
    - Risk scores are not calibrated probabilities.
    - Flagged moves do not guarantee that a mate exists.
    - Negative labels depend on Stockfish's search budget.
    - The puzzle and historical game distributions differ.
    - The validation dataset contains only nine positives.
    - Independent final testing remains necessary.
    - The current features cannot represent every tactical
      relationship on a chessboard.
    """)


def render_data():

    st.header("Data Collection and Transformation")

    st.subheader("Data Sources")

    st.write("""
    Historical PGN games provide examples of ordinary
    gameplay. Lichess puzzles provide targeted examples
    of mating situations that are comparatively rare in
    ordinary chess games.
    """)

    st.table({
        "Training source": [
            "Historical games",
            "Lichess puzzles",
            "Combined"
        ],
        "Positive examples": [23, 837, 860],
        "Negative examples": [7683, 1581, 9264],
        "Total examples": [7706, 2418, 10124]
    })

    st.subheader("Lichess Puzzle Collection")

    st.table({
        "Mate distance": [
            "Mate in 2",
            "Mate in 3",
            "Mate in 4",
            "Mate in 5"
        ],
        "Available candidates": [
            822998, 200354, 29342, 6295
        ],
        "Sampled candidates": [
            250, 250, 250, 250
        ]
    })

    st.write("""
    Stratified reservoir sampling was used to select
    1,000 candidate puzzles without loading the entire
    database into memory.
    """)

    st.subheader("Puzzle Verification")

    st.table({
        "Outcome": [
            "Accepted",
            "Already forced mate",
            "Mate not confirmed",
            "No safe alternative found",
            "Duplicate"
        ],
        "Count": [837, 92, 66, 4, 1]
    })

    st.subheader("Data Formats")

    st.markdown("""
    **PGN:** Portable Game Notation stores chess games,
    including metadata and move sequences.

    **FEN:** Forsyth–Edwards Notation describes an
    individual chess position.

    **CSV:** Stores extracted features and target labels
    as structured machine learning examples.
    """)

    st.code(
        "1rr3k1/5p2/p2p1P1p/3PpQRP/8/3P4/Pp6/1K6 "
        "b - - 0 39",
        language="text"
    )

    st.subheader("Label Generation")

    st.write("""
    Stockfish evaluates positions before and after a move.

    A positive example requires an opponent forced mate
    in 2–5 after the move, with no opponent forced mate
    detected before the move.

    Alternative legal moves with no opponent forced mate
    found provide negative puzzle examples.
    """)

    st.table({
        "Move": ["hxg5", "Kh8", "Kf8"],
        "Target label": [1, 0, 0],
        "Engine result": [
            "Mate in 5",
            "No mate found",
            "No mate found"
        ]
    })

    st.caption(
        "Example AkQ7y from the generated puzzle dataset."
    )


def render_features():

    st.header("Feature Extraction")

    st.write("""
    Python-chess reconstructs the positions before
    and after a move. Board geometry and legal move
    information are then converted into structured
    features.
    """)

    features = [
        ("Move number", "Current full move number"),
        ("Piece type", "Type of piece moved"),
        ("Is capture", "Whether the move captures a piece"),
        ("Gives check", "Whether the move gives check"),
        ("King rank", "King rank relative to player's side"),
        ("King moved", "Whether the player moved the king"),
        ("Attacked king neighbors before",
         "Adjacent squares attacked before the move"),
        ("Attacked king neighbors after",
         "Adjacent squares attacked after the move"),
        ("Adjacent friendly pieces",
         "Friendly pieces surrounding the king"),
        ("Adjacent empty squares",
         "Empty squares surrounding the king"),
        ("Opponent checking replies",
         "Legal opponent moves that give check"),
        ("Opponent capturing replies",
         "Legal opponent moves that capture"),
        ("Opponent legal replies",
         "Total legal opponent moves")
    ]

    st.table([
        {"Feature": name, "Description": description}
        for name, description in features
    ])

    st.subheader("Standardization")

    st.latex(
        r"x_j' = \frac{x_j-\mu_j}{\sigma_j}"
    )

    st.write("""
    Numerical features are standardized using means
    and standard deviations calculated exclusively
    from the training data.

    The same values are saved and reused during inference.
    """)

    st.subheader("One-hot Encoding")

    st.table({
        "Piece": ["Pawn", "Knight", "King"],
        "Pawn": [1, 0, 0],
        "Knight": [0, 1, 0],
        "King": [0, 0, 1]
    })

    st.caption(
        "Simplified example. The implementation encodes "
        "all piece categories observed during training."
    )


def render_training():

    st.header("Supervised Logistic Regression")

    st.subheader("Linear Combination of Features")

    st.latex(
        r"z = b + \sum_{j=1}^{d}w_jx_j"
    )

    st.write("""
    The model learns coefficients that represent
    relationships between the transformed features
    and the binary classification target.
    """)

    st.subheader("Sigmoid Function")

    st.latex(
        r"\hat{y} = \frac{1}{1+e^{-z}}"
    )

    values = np.linspace(-8, 8, 200)

    sigmoid = pd.DataFrame({
        "Logit": values,
        "Score": 1 / (1 + np.exp(-values))
    })

    st.line_chart(
        sigmoid,
        x="Logit",
        y="Score"
    )

    st.subheader("Weighted Binary Cross-Entropy")

    st.latex(
        r"J(w)=-\sum_i a_i"
        r"[y_i\log(p_i)+(1-y_i)\log(1-p_i)]"
        r"+\frac{\lambda}{2}\|w_{\mathrm{nonbias}}\|_2^2"
    )

    st.write("""
    Incorrect predictions increase the classification
    loss. Class weights adjust the relative contribution
    of positive and negative training examples.
    """)

    st.subheader("Newton's Method")

    st.latex(
        r"w_{\mathrm{new}} = "
        r"w_{\mathrm{old}}-H^{-1}g"
    )

    st.write("""
    The implementation uses NumPy to calculate the
    gradient and Hessian of the objective function.
    A linear system is solved to obtain each update.
    """)

    st.subheader("L2 Regularization")

    st.latex(
        r"\frac{\lambda}{2}\sum_{j=1}^{d}w_j^2"
    )

    st.write("""
    Regularization penalizes large coefficients.
    The bias is excluded from the penalty.

    The selected historical-data experiment used
    a lambda of 0.0001.
    """)

    st.subheader("Class Weighting")

    st.write("""
    Positive examples are severely underrepresented
    in historical games. The selected configuration
    assigns equal total weight to the positive and
    negative classes during training.
    """)

    st.latex(
        r"a_i = "
        r"\begin{cases}"
        r"0.5/N_+ & y_i=1\\"
        r"0.5/N_- & y_i=0"
        r"\end{cases}"
    )

    st.subheader("Decision Threshold")

    st.write("""
    The decision threshold is selected on validation
    data using a maximum alert budget of 5%.

    This budget is a validation constraint, not a
    guaranteed alert rate on newly imported games.
    """)


def render_experiments():

    st.header("Experimental Results")

    st.subheader("Training Data Comparison")

    data = pd.DataFrame({
        "Training source": [
            "Historical",
            "Puzzles",
            "Combined"
        ],
        "Average precision": [
            0.372, 0.018, 0.385
        ]
    })

    st.bar_chart(
        data,
        x="Training source",
        y="Average precision"
    )

    st.table({
        "Training source": [
            "Historical",
            "Puzzles only",
            "Combined"
        ],
        "True positives": [6, 1, 6],
        "False positives": [33, 30, 40],
        "Precision": ["15.38%", "3.23%", "13.04%"],
        "Recall": ["66.67%", "11.11%", "66.67%"],
        "Average precision": [0.372, 0.018, 0.385]
    })

    st.write("""
    Puzzle-only training performed poorly on ordinary
    historical gameplay. Combining both data sources
    achieved the highest validation average precision.

    Distribution shift is a plausible explanation for
    the poor puzzle-only performance.
    """)

    st.subheader("Regularization Experiment")

    regularization = pd.DataFrame({
        "Lambda": [
            0.0001, 0.001, 0.01, 0.1, 1.0, 10.0
        ],
        "Average precision": [
            0.372, 0.368, 0.343,
            0.286, 0.179, 0.171
        ]
    })

    regularization["log10(lambda)"] = np.log10(
        regularization["Lambda"]
    )

    st.line_chart(
        regularization,
        x="log10(lambda)",
        y="Average precision"
    )

    st.dataframe(
        regularization[["Lambda", "Average precision"]],
        hide_index=True
    )

    st.subheader("Class Weighting Experiment")

    weights = pd.DataFrame({
        "Positive class weight (%)": [
            10, 25, 50, 75, 90
        ],
        "Average precision": [
            0.288, 0.290, 0.372, 0.369, 0.356
        ]
    })

    st.line_chart(
        weights,
        x="Positive class weight (%)",
        y="Average precision"
    )

    st.subheader("Combined Model Validation")

    a, b, c = st.columns(3)

    a.metric("Average precision", "0.385")
    b.metric("Recall", "66.67%")
    c.metric("Precision", "13.04%")

    st.table({
        "Actual class": ["Negative", "Positive"],
        "Predicted negative": [905, 3],
        "Predicted positive": [40, 6]
    })

    st.caption("""
    These are training-script validation results,
    not independent test results. Standalone inference
    previously differed by one positive classification;
    a numerical tolerance adjustment was introduced
    but requires complete re-verification.
    """)

    st.subheader("Evaluation Metrics")

    st.latex(
        r"\mathrm{Precision}=\frac{TP}{TP+FP}"
    )

    st.latex(
        r"\mathrm{Recall}=\frac{TP}{TP+FN}"
    )

    st.latex(
        r"F_1=2\frac{\mathrm{Precision}\cdot"
        r"\mathrm{Recall}}"
        r"{\mathrm{Precision}+\mathrm{Recall}}"
    )

    st.write("""
    Average precision summarizes precision-recall
    performance across classification thresholds.

    Accuracy alone is insufficient because mating
    mistakes are rare in ordinary gameplay.
    """)


def render_parameters():

    st.header("Learned Model Parameters")

    model = load_model()

    names = [
        "Bias",
        *model["numeric_features"].tolist(),
        *[
            f"Piece: {piece}"
            for piece in model["piece_categories"]
        ]
    ]

    coefficients = pd.DataFrame({
        "Feature": names,
        "Coefficient": model["coefficients"]
    })

    st.dataframe(
        coefficients,
        hide_index=True,
        use_container_width=True
    )

    st.bar_chart(
        coefficients,
        x="Feature",
        y="Coefficient"
    )

    threshold = float(model["threshold"].item())

    sigmoid_threshold = float(
        1 / (1 + np.exp(-np.clip(threshold, -40, 40)))
    )

    a, b, c = st.columns(3)

    a.metric(
        "Lambda",
        float(model["lambda_reg"])
    )

    b.metric(
        "Positive class weight",
        f"{float(model['positive_weight']):.0%}"
    )

    c.metric(
        "Decision threshold",
        f"{sigmoid_threshold:.4f}"
    )

    st.write("""
    Positive coefficients increase the prediction logit.
    Negative coefficients decrease it, holding other
    transformed features constant.

    Coefficients describe learned associations rather
    than causal relationships.
    """)

    st.subheader("Saved Preprocessing Parameters")

    preprocessing = pd.DataFrame({
        "Feature": model["numeric_features"],
        "Training mean": model["mean"],
        "Training standard deviation": model["scale"]
    })

    st.dataframe(
        preprocessing,
        hide_index=True,
        use_container_width=True
    )


def render_architecture():

    st.header("Backend Architecture")

    st.subheader("Application Pipeline")

    stages = [
        ("PGN Import",
         "Read game archives, identify players, "
         "and remove duplicate games."),

        ("Game Reconstruction",
         "Replay the game using python-chess."),

        ("Feature Extraction",
         "Calculate 13 raw move and board features."),

        ("Model Inference",
         "Standardize, encode, and apply trained "
         "logistic regression coefficients."),

        ("Player Statistics",
         "Aggregate risk scores and alerts."),

        ("User Interface",
         "Display dashboards, game review and "
         "critical moments.")
    ]

    for title, description in stages:

        with st.container(border=True):

            st.write(f"**{title}**")
            st.write(description)

    st.subheader("Python Implementation")

    files = [
        ("labels/extract_mate_puzzles.py",
         "Stratified puzzle sampling"),
        ("labels/generate_mate_dataset.py",
         "Historical game labeling"),
        ("labels/generate_puzzle_dataset.py",
         "Puzzle label generation"),
        ("features/mate_features.py",
         "Shared feature extraction"),
        ("models/train_mate_comparison.py",
         "Logistic regression training and evaluation"),
        ("models/predict_mate.py",
         "Saved model inference"),
        ("website/services/pgn_import.py",
         "PGN archive processing"),
        ("website/services/game_analysis.py",
         "Batch game inference"),
        ("website/services/player_statistics.py",
         "Prediction aggregation"),
        ("website/app.py",
         "Streamlit application entry point")
    ]

    st.table([
        {"File": name, "Responsibility": description}
        for name, description in files
    ])

    st.subheader("Training vs. Inference")

    st.table({
        "Component": [
            "Stockfish",
            "Feature extraction",
            "Model optimization",
            "Saved coefficients",
            "User predictions"
        ],
        "Training": [
            "Yes", "Yes", "Yes", "Generated", "No"
        ],
        "Inference": [
            "No", "Yes", "No", "Loaded", "Yes"
        ]
    })

    st.subheader("Future Development")

    st.markdown("""
    - Improved king safety and tactical features
    - Additional historical training data
    - Independent model evaluation
    - Alternative supervised learning algorithms
    - Offensive mating opportunity prediction
    - Missed fork, pin and skewer classification
    - Personalized chess exercises
    - Chess platform integration
    """)


def render():

    st.title("Model & Methodology")

    st.caption(
        "Understanding the technology behind Chess ML"
    )

    tabs = st.tabs([
        "Overview",
        "Data",
        "Features",
        "Training",
        "Experiments",
        "Parameters",
        "Architecture"
    ])

    functions = [
        render_overview,
        render_data,
        render_features,
        render_training,
        render_experiments,
        render_parameters,
        render_architecture
    ]

    for tab, function in zip(tabs, functions):

        with tab:

            function()
