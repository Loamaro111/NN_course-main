"""Этап 3. Кросс-энтропия для многоклассовой классификации."""

import numpy as np


def softmax_cross_entropy(logits, labels):
    """Принимает логиты (B, C) и целые метки (B,) в диапазоне [0, C).

    Возвращает (loss, d_logits). loss — среднее по батчу, d_logits —
    градиент этого среднего по каждому элементу logits, форма (B, C).
    Вычисления должны оставаться устойчивыми для больших логитов.
    """
    batch_size = logits.shape[0]
    rows = np.arange(batch_size)

    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_shifted = np.exp(shifted)
    sum_exp = np.sum(exp_shifted, axis=1, keepdims=True)

    log_probs = shifted - np.log(sum_exp)
    loss = -np.mean(log_probs[rows, labels])

    d_logits = exp_shifted / sum_exp
    d_logits[rows, labels] -= 1
    d_logits /= batch_size

    return loss, d_logits