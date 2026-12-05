CFG = {
    "n_atoms": 9,
    "hidden": 64, 
    "n_layers": 3,
    "n_rbf": 20,
    "cutoff": 5.0,  
    "n_train": 1000,
    "n_val": 200,
    "n_test": 1000,
    "batch_size": 16,
    "lr": 1e-3,
    "epochs": 200,
    "lambda_E": 0.1,  
    "seed": 0,
}

# MD constants (units: kcal/mol, Angstrom, amu, fs)
ACC_CONV = 4.184e-4  # converts (kcal/mol/Ang)/amu  ->  Ang/fs^2
KB = 0.0019872  # kcal/mol/K
MASSES = {1: 1.008, 6: 12.011, 8: 15.999}

