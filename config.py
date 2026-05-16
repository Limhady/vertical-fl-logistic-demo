"""Configuration for the vertical federated logistic regression demo."""

RANDOM_STATE = 42

NUM_SAMPLES = 1200
NUM_FEATURES = 12
NUM_INFORMATIVE = 8
TEST_SIZE = 0.25

# Party A and Party B hold different feature columns of the same samples.
PARTY_A_FEATURES = 6
PARTY_B_FEATURES = NUM_FEATURES - PARTY_A_FEATURES

EPOCHS = 80
LEARNING_RATE = 0.15
L2_REG = 1e-4
LOG_INTERVAL = 10

RESULT_DIR = "results"
HISTORY_FILE = "results/training_history.csv"
LOSS_FIGURE = "results/loss_curve.png"
