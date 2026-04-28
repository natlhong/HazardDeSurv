# --------------- packages
import numpy as np
import pandas as pd
import os
import pickle
from src.experiments.utils import *
from src.experiments.metrics import *
from src.models.Model import *

def main():
    
    # --------------- configs
    t_max = 20
    epochs = 500
    earlystopping = 50
    n_subgroups = 2
    batch_size = 256
    use_ipw = False

    set_seed(42)

    # --------------- data (example KFold data provided, as .pickle file from Python 3.11.3)
    data_path = "data/Scenario_B"
    params_path = "experiments/Scenario_B"
    file_name = "params_0"
    with open(os.path.join(data_path, "data_0.pkl"), 'rb') as handle:
        data = pickle.load(handle)

    # dataloaders
    weights = data['ipw_weights'] if use_ipw else None
    train_loader, val_loader, test_loader = prepare_data_loaders(data, weights=weights, t_max=t_max, batch_size=batch_size)

    # test sets for evaluation
    a_test = data['treatment']['a_te']
    x_test = data['data_matrices']['x_te']
    t_test = data['time_to_event']['t_te'] 
    e_test = data['event']['e_te']
    truesurv = data['truesurv']
    truehr = data['truehr'][0]
        
    # --------------- training
    input_dim = x_test.shape[1] 
    hidden_dim = [32, 32]
    hidden_hr = [32, 16]
    hidden_subgroup = [32, 16]
    learning_rate = 1e-4
    t_eval = np.arange(0, t_max + 0.1, 0.1)

    # ----- Initialize the Lightning module
    model = DeSurvSubgroupLightning(
        input_dim=input_dim,
        n_subgroups=n_subgroups,
        hidden_dim=hidden_dim,
        hidden_hr=hidden_hr,
        hidden_subgroup=hidden_subgroup,
        t_eval=t_eval / t_max,
        learning_rate=learning_rate,
        use_ipw=use_ipw
    )

    # ----- Trainer
    trainer = initialise_trainer(params_path, file_name, len(train_loader))
    trainer.fit(model, train_loader, val_loader)

    # --------------- prediction
    trainer.test(model, dataloaders=test_loader, ckpt_path='best')  
    predictions = model.test_predictions
    loglikelihood = model.test_loglikelihood.numpy()
    hazardratios = model.test_hazardratios

    # --------------- evaluation
    cif = predictions[:, 0].reshape(e_test.shape[0], t_eval.size).detach().cpu().numpy()
    cif_df = pd.DataFrame(np.transpose(1 - cif), index=t_eval)
    cif_np = cif_df.T.to_numpy()
    hazardratios_np = hazardratios[1].reshape(e_test.shape[0], t_eval.size).detach().cpu().numpy()

    pycox = evaluate_pycox(cif_df, t_test, e_test, t_eval)

    print(f"Ctd:    {pycox['Ctd']}")
    print(f"IBS:    {pycox['IBS']}")
    print(f"INBLL:  {pycox['INBLL']}")
    print(f"ISE:    {compute_ise(cif_np, truesurv, t_eval, mean=True)}")
    print(f"HR-IHE: {compute_ihe(hazardratios_np, truehr, t_eval, mean=True)}")
    

if __name__ == "__main__":
    main()
    