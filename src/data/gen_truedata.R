################################################################################
# Libraries
################################################################################
library(dplyr)
library(parallel)

################################################################################
# Simulate true Weibull/Gompertz survival times -----------
################################################################################
gen_true_weibgomp = function(lambda = 0.005, 
                             p = 0.95, 
                             a = 0.005, 
                             b = 0.025, 
                             beta,
                             t_eval,
                             cov_lapply, 
                             PRACTICE_PATIENT_ID) {
  
  surv_fx = function(s, covariates, treatment) {
    
    if (treatment == 0) {
      return( exp(-(a/b) * (exp(b*s) - 1) * exp(c(covariates %*% beta))))
    } else {
      return( exp(-lambda*s^(p) * exp(c(covariates %*% beta))))
    }

  }
  
  n = length(cov_lapply[[1]])
  
  true_df = cov_lapply %>%
    parallel::mclapply(function(covariates) sapply(t_eval, surv_fx, unname(covariates[1:n-1]), unname(covariates[n]))) %>%
    do.call(what = "rbind") %>%
    as.data.frame() %>% 
    mutate(PRACTICE_PATIENT_ID = PRACTICE_PATIENT_ID) %>% 
    relocate(PRACTICE_PATIENT_ID, .before = V1) %>% 
    mutate(V1 = 1)
  
}

################################################################################
# Simulate true Linear HTE survival times -----------
################################################################################
gen_true_linearHTE = function(lambda = 0.005,
                              p = 1.05,
                              alpha = 0.05,
                              gamma = -0.1,
                              r = 1,
                              beta,
                              t_eval,
                              cov_lapply,
                              PRACTICE_PATIENT_ID) {
  
  surv_fx = function(s, covariates, treatment, genmark, resistance, age) {
    
    if (treatment == 0 | genmark == 1) {
      return( exp(-lambda*s^(p) * exp(c(covariates %*% c(beta, 0)))))
    } else {
      return( exp(-lambda*s^(p) * exp(c(covariates %*% c(beta, -1)))))
    }}
  
  true_df = cov_lapply %>%
    parallel::mclapply(function(covariates) {
      return(sapply(t_eval, surv_fx,
                    unname(covariates),
                    unname(covariates["treatment"]),
                    unname(covariates["latent_genmark"]),
                    unname(covariates["latent_resistance"]),
                    unname(covariates["age"])))
    }) %>%
    do.call(what = "rbind") %>%
    as.data.frame() %>%
    mutate(PRACTICE_PATIENT_ID = PRACTICE_PATIENT_ID) %>%
    relocate(PRACTICE_PATIENT_ID, .before = V1) %>%
    mutate(V1 = 1)
  
}

################################################################################
# Simulate true HTE survival times -----------
################################################################################
gen_true_HTE = function(lambda = 0.005,
                        p = 1.05,
                        alpha = 0.05,
                        gamma = -0.1,
                        r = 1,
                        beta,
                        t_eval,
                        cov_lapply,
                        PRACTICE_PATIENT_ID) {

  surv_fx = function(s, covariates, treatment, genmark, resistance, age) {

    if (treatment == 0 | genmark == 1) {
      return( exp(-lambda*s^(p) * exp(c(covariates %*% c(beta, 0)))))
    } else {
      linpred = as.numeric(covariates %*% c(beta, 0))
      gamma_term = pgamma(q = -gamma * s, shape = p, lower.tail = TRUE) * gamma(p)
      factor = lambda * p * exp(linpred) / ((-gamma)^p)
      return(exp(-factor * gamma_term))
  }}

  true_df = cov_lapply %>%
    parallel::mclapply(function(covariates) {
      return(sapply(t_eval, surv_fx,
                    unname(covariates),
                    unname(covariates["treatment"]),
                    unname(covariates["latent_genmark"]),
                    unname(covariates["latent_resistance"]),
                    unname(covariates["age"])))
    }) %>%
    do.call(what = "rbind") %>%
    as.data.frame() %>%
    mutate(PRACTICE_PATIENT_ID = PRACTICE_PATIENT_ID) %>%
    relocate(PRACTICE_PATIENT_ID, .before = V1) %>%
    mutate(V1 = 1)

}
