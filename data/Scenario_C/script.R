############################################################
# Libraries, Functions, Seed
############################################################
library(data.table)
library(dplyr)
library(readr)

# --- Functions
# setwd("HazardFactorization")
for (f in list.files("./src/data", "*.R", full.names = T)) source(f)
rm(f)

data_path = "data/Scenario_C"
t_eval = seq(0, 20, 0.1)


############################################################
# N = 20K
############################################################
set.seed(42)

data = gen_covdata_1(N=20000)
data = gen_treatment(data)
beta = define_beta()

surv_data = gen_gompertzweibull_survdata(data = data, beta_weibull = beta, beta_gompertz = beta)

# --- Generate true data
PRACTICE_PATIENT_ID = surv_data %>% pull(PRACTICE_PATIENT_ID)
covlapply = surv_data %>% dplyr::select(-PRACTICE_PATIENT_ID, -EVENT, -TIME) %>% data.matrix() %>% asplit(1)
truedf = gen_true_weibgomp(beta = beta, t_eval = t_eval, cov_lapply = covlapply, PRACTICE_PATIENT_ID = PRACTICE_PATIENT_ID)
truehr = gen_nonmultiplicativehr(t_eval = t_eval, beta = c(beta, 0), cov_lapply = covlapply, PRACTICE_PATIENT_ID = PRACTICE_PATIENT_ID)

# --- Save
write.csv(surv_data, file.path(data_path, "data.csv"), row.names=FALSE)
write.csv(truedf, file.path(data_path, "true.csv"), row.names=FALSE)
write.csv(truehr, file.path(data_path, "truehr.csv"), row.names=FALSE)