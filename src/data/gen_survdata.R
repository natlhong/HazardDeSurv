################################################################################
# Libraries
################################################################################
library(dplyr)
library(data.table)
library(parallel)
library(stats)

################################################################################
# Bisection Method
################################################################################
inverse_sampler = function(u, parameters, survival_fx, lower = 1e-10, maxt = 20) {
  
  stopifnot(is.function(survival_fx))
  
  # Root-finding target function
  f = function(t) survival_fx(t, parameters) - u
  
  # Check if root exists in interval
  f_lower = f(lower); f_upper = f(maxt)
  if (is.na(f_lower) || is.na(f_upper) || f_lower * f_upper > 0) {
    return(maxt)
  }
  
  # Root exists, run uniroot
  result = uniroot(f, lower = lower, upper = maxt, tol = lower)$root
  return(result)
}

################################################################################
# Simulate full time-to-event
################################################################################
gen_tte = function(data,
                   event_times,
                   censor_rate, 
                   max_follow,
                   PRACTICE_PATIENT_ID = NULL){
  
  # - Censoring times
  N = nrow(data)
  if (is.null(PRACTICE_PATIENT_ID)) PRACTICE_PATIENT_ID = 1:N
  
  set.seed(42)
  C = pmin(max_follow, stats::rexp(n = N, rate = censor_rate))
  
  # - Time-to-event cohort data
  time_event = pmin(event_times, C)
  data = data.frame(EVENT = as.numeric(event_times < C),
                    TIME = time_event,
                    data) %>% 
    mutate(PRACTICE_PATIENT_ID = PRACTICE_PATIENT_ID) %>% 
    relocate(PRACTICE_PATIENT_ID, .before = EVENT) %>% 
    data.table()
  return(data)
}

################################################################################
# Simulate standard Weibull PH survival -----------
################################################################################
gen_weibull = function(lambda = 0.005,
                       p = 1.05,
                       censor_rate = 0.05,
                       max_follow = 20,
                       U = NULL,
                       PRACTICE_PATIENT_ID = NULL,
                       data, 
                       beta){
  
  # --- Survival times
  data.matrix = as.matrix(data)
  N = nrow(data.matrix)
  
  if (is.null(U)) {
    set.seed(42)
    U = runif(n = N)
  }
  time_event = (- log(U) / (lambda * exp(data.matrix %*% beta)))^(1 / p)
  data = gen_tte(data, time_event, censor_rate, max_follow, PRACTICE_PATIENT_ID)
  
  return(data)
}

################################################################################
# Simulate standard Gompertz PH survival -----------
################################################################################
gen_gompertz = function(a = 0.005, 
                        b = 0.025,
                        censor_rate = 0.05,
                        max_follow = 20,
                        U = NULL,
                        PRACTICE_PATIENT_ID = NULL,
                        data, 
                        beta){
  
  # --- Survival times
  data.matrix = as.matrix(data)
  N = nrow(data.matrix)
  
  if (is.null(U)) {
    set.seed(42)
    U = runif(n = N)
  }
  time_event = (1/b) * log (1 - (b * log(U)) / (a * exp(data.matrix %*% beta)) )
  data = gen_tte(data, time_event, censor_rate, max_follow, PRACTICE_PATIENT_ID)
  
  return(data)
}

################################################################################
# Simulate Weibull PH survival with g(t) = log(α · t^r) -----------
################################################################################
gen_weibull_log = function(lambda = 0.005,
                           p = 1.05,
                           alpha = 0.05,
                           r = 1,
                           censor_rate = 0.05,
                           max_follow = 20,
                           U = NULL,
                           PRACTICE_PATIENT_ID = NULL,
                           data, 
                           beta){
  
  # --- Transformed lambda and p
  lambda_ = alpha * p * lambda / (p + r)
  p_ = p + r
  
  # --- Survival times
  data.matrix = as.matrix(data)
  N = nrow(data.matrix)
  
  if (is.null(U)) {
    set.seed(42)
    U = runif(n = N)
  }
  time_event = (- log(U) / (lambda_ * exp(data.matrix %*% beta)))^(1 / p_)
  data = gen_tte(data, time_event, censor_rate, max_follow, PRACTICE_PATIENT_ID)
  
  return(data)
}

################################################################################
# Simulate Weibull PH survival with g(t) = t^r -----------
################################################################################
gen_weibull_pow = function(lambda = 0.005,
                           p = 1.05,
                           gamma = -0.025,
                           censor_rate = 0.05,
                           max_follow = 20,
                           U = NULL,
                           PRACTICE_PATIENT_ID = NULL,
                           data, 
                           beta) {
  
  # --- Survival times
  data.matrix = as.matrix(data)
  N = nrow(data.matrix)
  parameters = list("lambda" = lambda,
                    "p" = p,
                    "gamma" = gamma,
                    "beta" = beta,
                    "data" = data)

  power_survival_fx = function(t, parameters) {
    
    lambda = parameters[['lambda']]
    p = parameters[['p']]
    gamma = parameters[['gamma']]
    beta = parameters[['beta']]
    data = parameters[['data']]
    
    linear_predictor = exp(as.matrix(data) %*% beta)
    lower_incomplete_gamma = gamma(p) * pgamma(q = -gamma * t, shape = p)
    survival = exp(-lambda * p * linear_predictor / (-gamma)^p * lower_incomplete_gamma)
    return(survival)
  }
  
  if (is.null(U)) {
    set.seed(42)
    U = runif(n = N)
  }
  
  time_event = unlist(mclapply(
    X = seq_len(N),
    FUN = function(i) {
      row_params = list(
        lambda = lambda,
        p = p,
        gamma = gamma,
        beta = beta,
        data = data[i, , drop = FALSE]
      )
      inverse_sampler(U[i], row_params, power_survival_fx, 1e-10, max_follow)
    },
    mc.cores = detectCores() - 1
  ))

  data = gen_tte(data, time_event, censor_rate, max_follow, PRACTICE_PATIENT_ID)
  return(data)
}

################################################################################
# Simulate Gompertz for treatment = 0 and Weibull for treatment = 1
################################################################################
gen_gompertzweibull_survdata = function(lambda = 0.005,
                                        p = 0.95,
                                        a = 0.005, 
                                        b = 0.025, 
                                        censor_rate = 0.05,
                                        max_follow = 20,
                                        U = NULL,
                                        PRACTICE_PATIENT_ID = NULL,
                                        data, 
                                        beta_weibull,
                                        beta_gompertz){
  
  # ----- Initialise
  set.seed(42)
  N = nrow(data)
  PRACTICE_PATIENT_ID = 1:N
  U = runif(N)
  
  # ----- Separate control and treated groups
  treated_mask = data[["treatment"]] == 1
  control_mask = !treated_mask
  
  data_base = data %>% filter(treatment == 0) %>% dplyr::select(-treatment)
  data_treated = data %>% filter(treatment == 1) %>% dplyr::select(-treatment)
  
  # ----- Control group
  data_control = gen_gompertz(a,
                              b,
                              censor_rate,
                              max_follow,
                              U[control_mask],
                              PRACTICE_PATIENT_ID[control_mask],
                              data_base, 
                              beta_gompertz) %>% 
    mutate(treatment = 0) 
  
  # ----- Treated group
  data_treated = gen_weibull(lambda,
                             p,
                             censor_rate,
                             max_follow,
                             U[treated_mask],
                             PRACTICE_PATIENT_ID[treated_mask],
                             data_treated, 
                             beta_weibull) %>% 
    mutate(treatment = 1) 
  
  # ----- Full data
  data = rbind(data_control, data_treated) %>% 
    arrange(PRACTICE_PATIENT_ID)
  
  return(data)
}

################################################################################
# Simulate HTE linear
################################################################################
gen_linear_HTE_survdata = function(lambda = 0.005,
                                   p = 1.05,
                                   alpha = 0.05,
                                   gamma = -0.1,
                                   r = 1,
                                   censor_rate = 0.05,
                                   max_follow = 20,
                                   U = NULL,
                                   PRACTICE_PATIENT_ID = NULL,
                                   data,
                                   beta) {
  
  # ----- Initialise
  set.seed(42)
  N = nrow(data)
  PRACTICE_PATIENT_ID = 1:N
  U = runif(N)
  
  # ----- Separate control and treated groups
  data = data %>% mutate(PRACTICE_PATIENT_ID = PRACTICE_PATIENT_ID)
  
  data_base = data %>% filter(treatment == 0) %>% dplyr::select(-treatment)
  data_treated = data %>% filter(treatment == 1)
  
  data_treated_genmark = data_treated %>% filter(latent_genmark == 1)
  data_treated_else = data_treated %>% filter(latent_genmark == 0)
  
  control_mask = PRACTICE_PATIENT_ID %in% pull(data_base, PRACTICE_PATIENT_ID)
  genmark_mask = PRACTICE_PATIENT_ID %in% pull(data_treated_genmark, PRACTICE_PATIENT_ID)
  else_mask = PRACTICE_PATIENT_ID %in% pull(data_treated_else, PRACTICE_PATIENT_ID)
  
  data_base = data_base %>% dplyr::select(-PRACTICE_PATIENT_ID)
  data_treated_genmark = data_treated_genmark %>% dplyr::select(-PRACTICE_PATIENT_ID)
  data_treated_else = data_treated_else %>% dplyr::select(-PRACTICE_PATIENT_ID)
  
  # ----- Control Group
  data_control = gen_weibull(lambda,
                             p,
                             censor_rate,
                             max_follow,
                             U[control_mask],
                             PRACTICE_PATIENT_ID[control_mask],
                             data_base,
                             beta) %>%
    mutate(treatment = 0)
  
  # ----- Treated Group: Genetic Marker
  data_treated_genmark = gen_weibull(lambda,
                                     p,
                                     censor_rate,
                                     max_follow,
                                     U[genmark_mask],
                                     PRACTICE_PATIENT_ID[genmark_mask],
                                     data_treated_genmark,
                                     c(beta, 0))
  
  # ----- Treated Group: Else
  data_treated_else = gen_weibull(lambda,
                                  p,
                                  censor_rate,
                                  max_follow,
                                  U[else_mask],
                                  PRACTICE_PATIENT_ID[else_mask],
                                  data_treated_else,
                                  c(beta, -1))
  
  # ----- Full data
  data = rbind(data_control, data_treated_genmark, data_treated_else) %>%
    arrange(PRACTICE_PATIENT_ID)
  
  return(data)
}

################################################################################
# Simulate HTE non-linear
################################################################################
gen_HTE_survdata = function(lambda = 0.005,
                            p = 1.05,
                            alpha = 0.05,
                            gamma = -0.1,
                            r = 1,
                            censor_rate = 0.05,
                            max_follow = 20,
                            U = NULL,
                            PRACTICE_PATIENT_ID = NULL,
                            data,
                            beta) {

  # ----- Initialise
  set.seed(42)
  N = nrow(data)
  PRACTICE_PATIENT_ID = 1:N
  U = runif(N)

  # ----- Separate control and treated groups
  data = data %>% mutate(PRACTICE_PATIENT_ID = PRACTICE_PATIENT_ID)

  data_base = data %>% filter(treatment == 0) %>% dplyr::select(-treatment)
  data_treated = data %>% filter(treatment == 1)

  data_treated_genmark = data_treated %>% filter(latent_genmark == 1)
  data_treated_else = data_treated %>% filter(latent_genmark == 0)

  control_mask = PRACTICE_PATIENT_ID %in% pull(data_base, PRACTICE_PATIENT_ID)
  genmark_mask = PRACTICE_PATIENT_ID %in% pull(data_treated_genmark, PRACTICE_PATIENT_ID)
  else_mask = PRACTICE_PATIENT_ID %in% pull(data_treated_else, PRACTICE_PATIENT_ID)

  data_base = data_base %>% dplyr::select(-PRACTICE_PATIENT_ID)
  data_treated_genmark = data_treated_genmark %>% dplyr::select(-PRACTICE_PATIENT_ID)
  data_treated_else = data_treated_else %>% dplyr::select(-PRACTICE_PATIENT_ID)

  # ----- Control Group
  data_control = gen_weibull(lambda,
                             p,
                             censor_rate,
                             max_follow,
                             U[control_mask],
                             PRACTICE_PATIENT_ID[control_mask],
                             data_base,
                             beta) %>%
    mutate(treatment = 0)

  # ----- Treated Group: Genetic Marker
  data_treated_genmark = gen_weibull(lambda,
                                     p,
                                     censor_rate,
                                     max_follow,
                                     U[genmark_mask],
                                     PRACTICE_PATIENT_ID[genmark_mask],
                                     data_treated_genmark,
                                     c(beta, 0))

  # ----- Treated Group: Else
  data_treated_else = gen_weibull_pow(lambda,
                                      p,
                                      gamma,
                                      censor_rate,
                                      max_follow,
                                      U[else_mask],
                                      PRACTICE_PATIENT_ID[else_mask],
                                      data_treated_else,
                                      c(beta, 0))

  # ----- Full data
  data = rbind(data_control, data_treated_genmark, data_treated_else) %>%
    arrange(PRACTICE_PATIENT_ID)

  return(data)
}
