################################################################################
# Libraries
################################################################################
library(dplyr)
library(parallel)

################################################################################
# Simulate non-multiplicative hazard ratios -----------
################################################################################
gen_nonmultiplicativehr = function(lambda = 0.005, 
                                   p = 0.95, 
                                   a = 0.005, 
                                   b = 0.025, 
                                   beta,
                                   t_eval,
                                   cov_lapply, 
                                   PRACTICE_PATIENT_ID) {
  
  hr_fx = function(s, covariates) {
    weib_hr = lambda * p * s^(p - 1)
    gomp_hr = a * exp(b * s)
    return(weib_hr / gomp_hr)
  }
  
  true_hr = cov_lapply %>%
    parallel::mclapply(function(covariates) sapply(t_eval, hr_fx, covariates)) %>%
    do.call(what = "rbind") %>%
    as.data.frame() %>% 
    mutate(PRACTICE_PATIENT_ID = PRACTICE_PATIENT_ID) %>% 
    relocate(PRACTICE_PATIENT_ID, .before = V1) 
  true_hr[,"V1"] = true_hr[,"V2"] 
  
  return(true_hr)
}

################################################################################
# Simulate time-invariant HTE hazard ratios -----------
################################################################################
gen_linearhtehr = function(t_eval,
                           beta,
                           alpha,
                           gamma,
                           cov_lapply,
                           PRACTICE_PATIENT_ID) {
  
  hr_fx = function(s, covariates, treatment, genmark, resistance, age) {
    
    if (genmark == 1) {
      return(1)
    } else {
      return(exp(-1))
    }
    
  }
  
  true_hr = cov_lapply %>%
    parallel::mclapply(function(covariates) {
      return(sapply(t_eval, hr_fx,
                    unname(covariates),
                    unname(covariates["treatment"]),
                    unname(covariates["latent_genmark"]),
                    unname(covariates["latent_resistance"]),
                    unname(covariates["age"])))
    }) %>%
    do.call(what = "rbind") %>%
    as.data.frame() %>%
    mutate(PRACTICE_PATIENT_ID = PRACTICE_PATIENT_ID) %>%
    relocate(PRACTICE_PATIENT_ID, .before = V1)
  
  return(true_hr)
}

################################################################################
# Simulate HTE hazard ratios -----------
################################################################################
gen_htehr = function(t_eval,
                     beta,
                     alpha,
                     gamma,
                     cov_lapply,
                     PRACTICE_PATIENT_ID) {

  hr_fx = function(s, covariates, treatment, genmark, resistance, age) {

    if (genmark == 1) {
      return(1)
    } else {
      return(exp(gamma * s))
    }

  }

  true_hr = cov_lapply %>%
    parallel::mclapply(function(covariates) {
      return(sapply(t_eval, hr_fx,
                    unname(covariates),
                    unname(covariates["treatment"]),
                    unname(covariates["latent_genmark"]),
                    unname(covariates["latent_resistance"]),
                    unname(covariates["age"])))
    }) %>%
    do.call(what = "rbind") %>%
    as.data.frame() %>%
    mutate(PRACTICE_PATIENT_ID = PRACTICE_PATIENT_ID) %>%
    relocate(PRACTICE_PATIENT_ID, .before = V1)

  return(true_hr)
}
