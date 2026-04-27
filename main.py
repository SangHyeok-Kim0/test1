"""
LS-ND (Least Squares with NLoS Detection / Hard Decision)
==========================================================
Compares:
  - LS      : standard nonlinear least squares using all BSs
  - LS-ND   : nonlinear least squares after removing BSs flagged as NLoS
              by the residual-projection score with a hard threshold.

Inputs (mat file, flat variables):
    BS_positions  (2 x NumBS)
    d_hat         (NumBS x NumUser)
    p             (2 x NumUser)
"""

from itertools import combinations

import numpy as np
import scipy.io as sio
from scipy.optimize import least_squares
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Inline helpers (kept inside this file so it is fully self-contained)
# ---------------------------------------------------------------------------
def is_collinear(points, threshold_deg=1.0):
    """Return True if 3 BS positions (2x3) are nearly collinear."""
    A, B, C = points[:, 0], points[:, 1], points[:, 2]

    def _angle(u, v):
        c = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12)
        c = np.clip(c, -1.0, 1.0)
        return np.degrees(np.arccos(c))

    angles = np.array([_angle(B - A, C - A),
                       _angle(A - B, C - B),
                       _angle(A - C, B - C)])
    col_err = np.minimum(angles, 180.0 - angles)
    best = angles[np.argmin(col_err)]
    return (best < threshold_deg) or (best > 180.0 - threshold_deg)


def least_sq(d_hat, BS_positions, p_init=None):
    """Nonlinear LS position estimate using Levenberg-Marquardt."""
    if p_init is None or len(np.atleast_1d(p_init)) == 0:
        p_init = np.mean(BS_positions, axis=1)
    p_init = np.asarray(p_init, dtype=float).ravel()

    def residuals(p):
        return d_hat.ravel() - np.linalg.norm(BS_positions - p[:, None], axis=0)

    try:
        res = least_squares(residuals, p_init, method='lm')
        return res.x
    except Exception:
        return p_init.copy()


def build_combinations(num_bs, BS_positions):
    """Return non-collinear 3-BS combinations (NumComb x 3)."""
    all_comb = np.array(list(combinations(range(num_bs), 3)))
    keep = [i for i, c in enumerate(all_comb)
            if not is_collinear(BS_positions[:, c], threshold_deg=1.0)]
    return all_comb[keep]


def compute_cda_p_hat(d_hat, BS_positions, p, CombIDX):
    """For each user and each 3-BS combination, run LS -> (NumUser, NumComb, 2)."""
    num_user = d_hat.shape[1]
    num_comb = CombIDX.shape[0]
    out = np.zeros((num_user, num_comb, 2))
    for j in range(num_user):
        p_init = p[:, j] if p is not None else None
        for i in range(num_comb):
            idx = CombIDX[i]
            out[j, i, :] = least_sq(d_hat[idx, j], BS_positions[:, idx], p_init)
    return out


def compute_residual_projection_score(CDA_p_hat, BS_positions, d_hat, CombIDX, num_bs):
    """Compute Res_Proj score for every (BS, user). Shape: (NumBS, NumUser)."""
    num_user = d_hat.shape[1]
    score = np.full((num_bs, num_user), np.nan)
    d_hat_for_sig = np.sqrt(np.abs(d_hat))   # matches MATLAB d_hat_for_sig

    for u in range(num_user):
        PLE = CDA_p_hat[u]                   # (NumComb, 2)
        mean_all = np.mean(PLE, axis=0)
        for bs in range(num_bs):
            in_mask = np.any(CombIDX == bs, axis=1)
            out_mask = ~in_mask
            med_in = np.median(PLE[in_mask], axis=0)
            med_out = np.median(PLE[out_mask], axis=0)
            if np.allclose(med_in, med_out):
                res_vec = np.mean(PLE[in_mask], axis=0) - np.mean(PLE[out_mask], axis=0)
            else:
                res_vec = med_in - med_out
            ref = mean_all - BS_positions[:, bs]
            ref = ref / (np.linalg.norm(ref) + 1e-12)
            score[bs, u] = d_hat_for_sig[bs, u] * np.dot(res_vec, ref)
    return score


def hard_decision_remove(score_user, k_res, num_bs, min_kept=5):
    """Return list of BS indices to REMOVE for one user."""
    threshold = np.percentile(score_user, 50) + k_res * _mad(score_user)
    cos_thr = 0.0
    to_remove = np.where((score_user >= cos_thr) & (score_user >= threshold))[0]
    if len(to_remove) > num_bs - min_kept:
        order = np.argsort(score_user)[::-1]
        to_remove = order[:num_bs - (min_kept + 1)]
    return to_remove


def _mad(x):
    """Median absolute deviation (MATLAB-style)."""
    return np.median(np.abs(x - np.median(x)))


def plot_cdf(errors_dict, title='Positioning Error CDF'):
    plt.figure(figsize=(7, 5))
    for label, err in errors_dict.items():
        e = np.sort(err)
        cdf = np.arange(1, len(e) + 1) / len(e)
        plt.plot(e, cdf, linewidth=2, label=label)
    plt.xlabel('Positioning Error [m]')
    plt.ylabel('CDF')
    plt.title(title)
    plt.grid(True, alpha=0.4)
    plt.legend()
    plt.tight_layout()


def print_stats(name, err):
    print(f'==== {name} ====')
    print(f'  MAE     : {np.mean(err):.4f}')
    print(f'  Median  : {np.median(err):.4f}')
    print(f'  Std     : {np.std(err):.4f}')
    print(f'  p95     : {np.percentile(err, 95):.4f}')
    print(f'  p99     : {np.percentile(err, 99):.4f}')


# ---------------------------------------------------------------------------
# Main routine
# ---------------------------------------------------------------------------
def main():
    # ---------------- Hyperparameters ----------------
    mat_path  = 'DH_FR1.mat'
    k_res     = 0.01
    show_plot = True
    # -------------------------------------------------

    data = sio.loadmat(mat_path, squeeze_me=False)
    BS_positions = np.asarray(data['BS_positions'], dtype=float)
    d_hat        = np.asarray(data['d_hat'],        dtype=float)
    p            = np.asarray(data['p'],            dtype=float)

    num_bs   = BS_positions.shape[1]
    num_user = d_hat.shape[1]
    print(f'Loaded: {num_bs} BS, {num_user} users')

    # --- LS (baseline) ---
    p_hat_ls = np.zeros((2, num_user))
    for u in range(num_user):
        p_hat_ls[:, u] = least_sq(d_hat[:, u], BS_positions, p[:, u])

    # --- LS-ND ---
    print('Building 3-BS combinations and CDA position estimates ...')
    CombIDX = build_combinations(num_bs, BS_positions)
    CDA_p_hat = compute_cda_p_hat(d_hat, BS_positions, p, CombIDX)

    print('Computing residual-projection scores ...')
    score = compute_residual_projection_score(
        CDA_p_hat, BS_positions, d_hat, CombIDX, num_bs)

    print('Running LS-ND ...')
    p_hat_lsnd = np.zeros((2, num_user))
    for u in range(num_user):
        remove = hard_decision_remove(score[:, u], k_res, num_bs)
        keep = np.setdiff1d(np.arange(num_bs), remove)
        p_hat_lsnd[:, u] = least_sq(d_hat[keep, u],
                                    BS_positions[:, keep],
                                    p[:, u])

    err_ls    = np.linalg.norm(p_hat_ls   - p[:, :num_user], axis=0)
    err_ls_nd = np.linalg.norm(p_hat_lsnd - p[:, :num_user], axis=0)

    print_stats('LS',    err_ls)
    print_stats('LS-ND', err_ls_nd)

    if show_plot:
        plot_cdf({'LS': err_ls, 'LS-ND': err_ls_nd},
                 title='LS vs LS-ND')
        plt.show()

    return {'LS': err_ls, 'LS-ND': err_ls_nd,
            'p_hat_LS': p_hat_ls, 'p_hat_LS_ND': p_hat_lsnd}


if __name__ == '__main__':
    main()
