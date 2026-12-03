import matplotlib.pyplot as plt
import numpy as np

NUM_DATA_POINTS = 56
Z_SCORE = 3


def get_rng(training):
    seed = 3 if training else 4
    return np.random.default_rng(seed)


def days_(n):
    return np.arange(n)


def daily_traffic_observations(n, training):
    rng = get_rng(training)
    weekly = np.array([520, 560, 580, 570, 500, 230, 190])
    days = np.arange(n)

    actual = np.resize(weekly, n) + 1.5 * days
    observations = actual + rng.normal(0, 20, days.size)

    if not training:
        observations[5 * 7 + 5] += 350

    return observations


def sample_observations(training):
	return daily_traffic_observations(n=NUM_DATA_POINTS, training=training)


def plot(observations, predictions, upper_bounds, lower_bounds):
    _fig, ax = plt.subplots()
    ax.plot(observations, label='actual')
    ax.plot(predictions, label='predicted')
    ax.plot(upper_bounds, color='red', linestyle='dotted')
    ax.plot(lower_bounds, color='red', linestyle='dotted')
    ax.legend()

    margin = 0.15 * np.ptp(observations)
    ax.set_ylim(min(observations) - margin, max(observations) + margin)

    plt.show()
