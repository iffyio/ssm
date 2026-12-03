
import numpy as np

from data import Z_SCORE, plot, sample_observations


def kalman_filter(observations):
    # Initial state.
    a_1 = np.zeros((8,1))
    P_1 = 1e6 * np.eye(a_1.shape[0])

    Z_t = np.array([1, 0, 1, 0, 0, 0, 0, 0]).reshape(1,-1)
    T_t = np.array([
        [1, 1, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 0],
        [0, 0, -1, -1, -1, -1, -1, -1],
        [0, 0, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 0, 1, 0],
    ])
    R_t = np.array([
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
    ])

    # Hard-coded noise to match the distributions
    H_t = 20.0 ** 2
    Q_t = np.diag([1.0, 0.01, 1.0])


    lower_bounds = []
    predictions = []
    upper_bounds = []
    anomalies = []
    a_t = a_1
    P_t = P_1
    for y_t in observations:
        prediction = Z_t @ a_t

        # prediction error
        v_t = y_t - prediction
        F_t = (Z_t @ P_t @ Z_t.T + H_t).item()

        pred_std = np.sqrt(F_t)
        upper_bound = prediction.item() + Z_SCORE * pred_std
        lower_bound = prediction.item() - Z_SCORE * pred_std
        upper_bounds.append(upper_bound)
        lower_bounds.append(lower_bound)

        is_anomaly = (y_t > upper_bound) or (y_t < lower_bound)

        anomalies.append(is_anomaly)

        if is_anomaly:
            # If anomalous point, then don't update our state.
            a_t_t = a_t
            P_t_t = P_t
        else:
            # update step
            update_gain = (P_t @ Z_t.T) / F_t
            a_t_t = a_t + (update_gain @ v_t)
            P_t_t = P_t - (update_gain @ Z_t @ P_t)

        a_t_plus_one = T_t @ a_t_t
        P_t_plus_one = (T_t @ P_t_t @ T_t.T) +  (R_t @ Q_t @ R_t.T)

        a_t = a_t_plus_one
        P_t = P_t_plus_one

        predictions.append(prediction.item())

    return predictions, upper_bounds, lower_bounds, anomalies



if __name__ == "__main__":
    observations = sample_observations(training=False)
    predictions, upper_bounds, lower_bounds, _ = kalman_filter(observations)
    plot(observations, predictions, upper_bounds, lower_bounds)
