################################################################################
# Libraries
################################################################################
library(truncnorm)
library(dplyr)
library(fastDummies)

################################################################################
# Functions
################################################################################
# Generate smoking status -----------
generate_smokingstatus = function(latent) {
  
  p_current = max(0, 0.3 - 0.25 * latent) 
  p_never = max(0, 0.45 + 0.3 * latent)   
  p_ex = max(0, 1 - (p_current + p_never))      
  
  # Normalise probabilities to sum to 1
  total = p_current + p_ex + p_never
  probabilities = c(current = p_current / total, 
                    ex = p_ex / total, 
                    never = p_never / total)
  
  # Randomly sample based on probabilities
  sampled_status = sample(names(probabilities), 1, prob = probabilities)
  return(sampled_status)
}

# Create data -----------
gen_covdata_1 = function(N = 20000) {
  
  ########################################
  # Step 1: Generate latent health variable
  # ----- Latent health state
  latent_health = rnorm(N, mean=0, sd=0.4)
  
  # --- Genetic Marker
  latent_genmark = rbinom(N, 1, 0.4)

  
  ########################################
  # Step 2: Generate variables
  # ----- Fully observed data
  # --- First age at diagnosis
  age = sapply(latent_health, function(x) round(rtruncnorm(1, mean = 50 - 10 * x, sd = 5, a = 20, b = 80), 2)) 
  
  # --- Sex
  sex = sample(size = N, replace = TRUE, x = c("male", "female"), prob = c(0.5, 0.5))
  
  # --- Smoking status
  smoker = sapply(latent_health, generate_smokingstatus)
  
  # --- Prior condition
  prior_condition = sapply(latent_health, function(x) rbinom(1, 1, prob = 1/(1+exp(x+1))))
  
  # ----- Continuous
  v1 = sapply(latent_health, function(x) round(rtruncnorm(1, mean = 30 - 10 * x, sd = 5, a = 15, b = 60), 2))
  v2 = sapply(latent_health, function(x) rnorm(1, mean = 130 - 20 * x, sd = 5))
  v3 = sapply(latent_health, function(x) rnorm(1, mean = 5.5 - x, sd = 1))
  v4 = mapply(function(x, y) rnorm(1, mean = 120 + 5 * x - 0.8 * y, sd = 5), latent_health, age)
  v5 = sapply(latent_health, function(x) rnorm(1, mean = 3 - x, sd = 1))

  ########################################
  # Step 3: Data table with one-hot encoding
  data = data.frame(latent_health = latent_health,
                    latent_genmark = latent_genmark,
                    latent_resistance = latent_resistance,
                    age = age,
                    sex = sex,
                    smoker = smoker,
                    prior_condition = prior_condition,
                    v1 = v1,
                    v2 = v2,
                    v3 = v3,
                    v4 = v4,
                    v5 = v5) %>%
    dummy_cols(select_columns = c("sex", "smoker"), remove_selected_columns = TRUE) %>%
    dplyr::select(-sex_male, -smoker_never) %>% 
    relocate(sex_female, smoker_current, smoker_ex, .after = age) 
  
  return(data)
}


gen_covdata_2 = function(N = 20000) {
  
  ########################################
  # Step 1: Generate latent health variable
  latent_health = rnorm(N, mean=0, sd=0.4)
  latent_genmark = rbinom(N, 1, 0.4)
  
  ########################################
  # Step 2: Generate variables influenced by genetic marker
  age = sapply(latent_health, function(x) round(rtruncnorm(1, mean = 50 - 10 * x, sd = 5, a = 20, b = 80), 2)) 
  sex = sample(size = N, replace = TRUE, x = c("male", "female"), prob = c(0.5, 0.5))
  smoker = sapply(latent_health, generate_smokingstatus)
  prior_condition = sapply(latent_health, function(x) rbinom(1, 1, prob = 1/(1+exp(x+1))))
  
  v1 = mapply(function(health, genmark) {
    round(rtruncnorm(1, 
                     mean = 30 - 5 * health + 10 * genmark, 
                     sd = 3,                                 
                     a = 15, b = 60), 2)
  }, latent_health, latent_genmark)
  
  v2 = mapply(function(health, genmark) {
    rnorm(1, 
          mean = 130 - 8 * health + 18 * genmark, 
          sd = 4)                                  
  }, latent_health, latent_genmark)
  
  v3 = mapply(function(health, genmark) {
    rnorm(1, 
          mean = 5.5 - 0.5 * health + 1.5 * genmark, 
          sd = 0.7)                                  
  }, latent_health, latent_genmark)
  
  # Keep v4 and v5 independent of genmark
  v4 = mapply(function(x, y) rnorm(1, mean = 120 + 5 * x - 0.8 * y, sd = 5), 
              latent_health, age)
  v5 = sapply(latent_health, function(x) rnorm(1, mean = 3 - x, sd = 1))
  
  ########################################
  # Step 3: Data table
  data = data.frame(
    latent_health = latent_health,
    latent_genmark = latent_genmark,  
    latent_resistance = latent_resistance,
    age = age,
    sex = sex,
    smoker = smoker,
    prior_condition = prior_condition,
    v1 = v1,
    v2 = v2,
    v3 = v3,
    v4 = v4,
    v5 = v5) %>%
    dummy_cols(select_columns = c("sex", "smoker"), remove_selected_columns = TRUE) %>%
    dplyr::select(-sex_male, -smoker_never) %>% 
    relocate(sex_female, smoker_current, smoker_ex, .after = age) 
  
  return(data)
}


gen_covdata_3 = function(N = 20000, genmark_prop = 0.25) {
  
  ########################################
  # Step 1: Generate latent variables
  latent_health = rnorm(N, mean = 0, sd = 0.4)
  latent_genmark = rbinom(N, 1, genmark_prop)
  latent_resistance = rnorm(N, mean = 0, sd = 0.25)
  
  ########################################
  # Step 2: Generate basic variables
  age = sapply(latent_health, function(x) round(rtruncnorm(1, mean = 50 - 10 * x, sd = 5, a = 20, b = 80), 2)) 
  sex = sample(size = N, replace = TRUE, x = c("male", "female"), prob = c(0.5, 0.5))
  smoker = sapply(latent_health, generate_smokingstatus)
  prior_condition = sapply(latent_health, function(x) rbinom(1, 1, prob = 1/(1+exp(x+1))))
  
  ########################################
  # Step 3: Proxies for genetic marker (v1, v2, v3)
  # Moderately correlated with latent_genmark
  v1 = mapply(function(health, genmark) {
    round(rtruncnorm(1, 
                     mean = 30 - 5 * health + 10 * genmark,
                     sd = 3,
                     a = 15, b = 60), 2)
  }, latent_health, latent_genmark)
  
  v2 = mapply(function(health, genmark) {
    rnorm(1, 
          mean = 130 - 8 * health + 18 * genmark,
          sd = 4)
  }, latent_health, latent_genmark)
  
  v3 = mapply(function(health, genmark) {
    rnorm(1, 
          mean = 5.5 - 0.5 * health + 1.5 * genmark,
          sd = 0.7)
  }, latent_health, latent_genmark)
  
  ########################################
  # Step 4: Proxies for resistance (v6, v7, v8)
  # Moderately correlated with latent_resistance
  v6 = mapply(function(health, resistance) {
    rnorm(1,
          mean = 50 - 5 * health + 15 * resistance,  # Positive association with resistance
          sd = 4)
  }, latent_health, latent_resistance)
  
  v7 = mapply(function(health, resistance) {
    round(rtruncnorm(1,
                     mean = 25 - 3 * health + 12 * resistance,
                     sd = 3,
                     a = 10, b = 50), 2)
  }, latent_health, latent_resistance)
  
  v8 = mapply(function(health, resistance) {
    rnorm(1,
          mean = 8 - 0.5 * health + 2.5 * resistance,
          sd = 0.8)
  }, latent_health, latent_resistance)
  
  ########################################
  # Step 5: Additional features related to age interaction (v9, v10)
  # These capture non-linear age effects that might help predict young age treatment response
  v9 = mapply(function(health, age_val) {
    # Interaction between health and being young
    young_indicator = ifelse(age_val < 50, 1, 0)
    rnorm(1,
          mean = 40 - 8 * health + 10 * young_indicator,
          sd = 4)
  }, latent_health, age)
  
  v10 = mapply(function(health, age_val, resistance) {
    # Complex interaction: more informative for young patients with low resistance
    young_low_resistance = ifelse(age_val < 50 & resistance <= 0.2, 1, 0)
    rnorm(1,
          mean = 15 - 4 * health + 8 * young_low_resistance,
          sd = 2.5)
  }, latent_health, age, latent_resistance)
  
  ########################################
  # Step 6: Keep v4 and v5 as general health indicators
  v4 = mapply(function(x, y) rnorm(1, mean = 120 + 5 * x - 0.8 * y, sd = 5), 
              latent_health, age)
  v5 = sapply(latent_health, function(x) rnorm(1, mean = 3 - x, sd = 1))
  
  ########################################
  # Step 7: Data table
  data = data.frame(
    latent_health = latent_health,
    latent_genmark = latent_genmark,  
    latent_resistance = latent_resistance,
    age = age,
    sex = sex,
    smoker = smoker,
    prior_condition = prior_condition,
    v1 = v1,
    v2 = v2,
    v3 = v3,
    v4 = v4,
    v5 = v5,
    v6 = v6,
    v7 = v7,
    v8 = v8,
    v9 = v9,
    v10 = v10
  ) %>%
    dummy_cols(select_columns = c("sex", "smoker"), remove_selected_columns = TRUE) %>%
    dplyr::select(-sex_male, -smoker_never) %>% 
    relocate(sex_female, smoker_current, smoker_ex, .after = age) 
  
  return(data)
}