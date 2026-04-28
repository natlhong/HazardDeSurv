import numpy as np
import scipy
from scipy.integrate import trapz
from src.pycox.eval_surv import EvalSurv


def compute_ise(pred, true, t_eval, mean=False):
    pred = np.asarray(pred)
    true = np.asarray(true)
    sq_diff = np.square(pred - true)
    ise = scipy.integrate.simps(sq_diff, t_eval, axis=-1)
    return np.mean(ise) if mean else ise
    
def compute_ihe(pred, true, t_eval, mean=False, delta=0.2):
    pred = np.asarray(pred)
    true = np.asarray(true)
    diff = pred - true
    
    # Huber loss: quadratic for small errors, linear for large
    huber = np.where(
        np.abs(diff) <= delta,
        0.5 * diff**2,  # Quadratic
        delta * (np.abs(diff) - 0.5 * delta)  # Linear
    )
    rise = scipy.integrate.simps(huber, t_eval, axis=-1)
    return np.mean(rise) if mean else rise

def evaluate_pycox(cif_df, t_test, e_test, t_eval):
    
    pycox_eval = EvalSurv(cif_df, t_test, e_test == 1, censor_surv='km')   
    return {
        'Ctd': pycox_eval.concordance_td(),
        'IBS': pycox_eval.integrated_brier_score(t_eval),
        'INBLL': pycox_eval.integrated_nbll(t_eval),
    }
