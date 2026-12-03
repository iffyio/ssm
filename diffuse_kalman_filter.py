

import numpy as np
import scipy

from data import Z_SCORE, plot, sample_observations


def neg_log_lik(params, observations):
    safe_params = np.clip(params, -30.0, 30.0)
    observation_variance = np.exp(safe_params[0])
    level_variance = np.exp(safe_params[1])
    trend_variance = np.exp(safe_params[2])
    seasonal_variance = np.exp(safe_params[3])

    Q_t = np.array([
        [level_variance, 0, 0],
        [0, trend_variance, 0],
        [0, 0, seasonal_variance],
    ])
    H_t = observation_variance

    _, nll, _, _ = diffuse_kalman_filter_w_params(observations, Q_t, H_t, training=True)
    return nll


def diffuse_kalman_filter(observations):
    initial_params = np.log([10, 10, 10, 10])

    # compute parameter estimates using training data.
    result = scipy.optimize.minimize(
        neg_log_lik,
        initial_params,
        args=(sample_observations(training=True),),
        bounds=[(-15, 15), (-15, 15), (-15, 15), (-15, 15)],
    )

    params = np.exp(result.x)
    Q_t = np.array([
        [params[1],0, 0],
        [0,params[2], 0],
        [0, 0, params[3]],
    ])
    H_t = params[0]

    # Run the filter with the estimated parameters.
    return diffuse_kalman_filter_w_params(observations, Q_t, H_t)


def diffuse_kalman_filter_w_params(observations, Q_t, H_t, training=False):
    # Initial state.
    a_1 = np.zeros((8,1))

    P_inf_1 = np.eye(a_1.shape[0])
    P_star_1 = np.zeros(P_inf_1.shape)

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


    lower_bounds = []
    predictions = []
    upper_bounds = []
    a_t = a_1
    P_inf_t = P_inf_1
    P_star_t = P_star_1
    nll = 0.0
    for y_t in observations:
        prediction = Z_t @ a_t

        # prediction error
        v_t = y_t - prediction

        F_inf_t = (Z_t @ P_inf_t @ Z_t.T).item()
        F_star_t = (Z_t @ P_star_t @ Z_t.T + H_t).item()

        # update step
        if F_inf_t > 1e-8: # diffuse phase
            nll += 0.5  * np.log(F_inf_t)

            updating_gain = (P_inf_t @ Z_t.T) / F_inf_t

            upper_bounds.append(np.nan)
            lower_bounds.append(np.nan)

            a_t_t = a_t + (updating_gain @ v_t)
            P_inf_t_t = P_inf_t - (P_inf_t @ Z_t.T @ Z_t @ P_inf_t) / F_inf_t
            P_star_t_t = P_star_t - ((P_inf_t @ Z_t.T @ Z_t @ P_star_t + 
                P_star_t @ Z_t.T @ Z_t @ P_inf_t) / F_inf_t) + (
                P_inf_t @ Z_t.T * F_star_t @ Z_t @ P_inf_t) / np.square(F_inf_t)
        else:
            nll += 0.5 * (np.log(F_star_t) + np.square(v_t.item()) / F_star_t)

            pred_std = np.sqrt(F_star_t)
            upper_bound = prediction.item() + Z_SCORE * pred_std
            lower_bound = prediction.item() - Z_SCORE * pred_std
            upper_bounds.append(upper_bound)
            lower_bounds.append(lower_bound)

            is_anomaly = (y_t > upper_bound) or (y_t < lower_bound)

            if not training and is_anomaly:
                a_t_t = a_t
                P_star_t_t = P_star_t
            else:
                updating_gain = (P_star_t @ Z_t.T) / F_star_t
                a_t_t = a_t + (updating_gain @ v_t)
                P_star_t_t = P_star_t - (updating_gain @ Z_t @ P_star_t)

            P_inf_t_t = np.zeros_like(P_inf_t)

        a_t_plus_one = T_t @ a_t_t
        P_inf_t_plus_one = (T_t @ P_inf_t_t @ T_t.T)
        P_star_t_plus_one = (T_t @ P_star_t_t @ T_t.T) +  (R_t @ Q_t @ R_t.T)

        a_t = a_t_plus_one
        P_inf_t = P_inf_t_plus_one
        P_star_t = P_star_t_plus_one

        predictions.append(prediction.item())

    return predictions, nll, upper_bounds, lower_bounds


if __name__ == "__main__":
    observations = sample_observations(training=False)
    predictions, _, upper_bounds, lower_bounds = diffuse_kalman_filter(observations)
    plot(observations, predictions, upper_bounds, lower_bounds)
