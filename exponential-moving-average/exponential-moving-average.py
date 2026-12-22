def exponential_moving_average(values: list, alpha: float) -> list:
    """
    Returns the exponential moving average at every position.
    """
    N = len(values)
    if not values:
        return []

    EMA = [values[0]]

    for t in range(1, N):
        ema_t = alpha * values[t] + (1 - alpha) * EMA[t-1]
        EMA.append(ema_t)

    return EMA